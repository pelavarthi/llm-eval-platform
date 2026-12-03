"""Scorers: grade a run's outputs against the expected answers.

Three ways to score a case, strictest first:

- ``exact_match``: the answer, after normalizing case and whitespace, is
  identical to the expected answer. 1.0 or 0.0, nothing in between.
- ``word_overlap``: how many of the expected words show up in the output,
  as precision, recall, and F1. Forgiving of extra words and word order.
- a ``Judge``: a pluggable judge that reads the prompt, the expected answer
  and the output and returns a 0..1 score with a one-line reason.
  ``FakeJudge`` scores by simple rules so tests stay deterministic; a real
  LLM judge plugs into the same interface later.

A case the model failed on (no output) scores 0 on the automatic scorers
and gets no judge score, so errors count as failures instead of vanishing
from the averages.
"""

import json
import re
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Protocol

_WORDS = re.compile(r"\w+")


def _normalize(text):
    """Lowercase, collapse whitespace, strip — so " Paris " matches "paris"."""
    return " ".join(text.split()).casefold()


def _words(text):
    return _WORDS.findall(text.lower())


def exact_match(output, expected):
    """1.0 when the output equals the expected answer after normalizing."""
    if output is None:
        return 0.0
    return 1.0 if _normalize(output) == _normalize(expected) else 0.0


def word_overlap(output, expected):
    """Precision, recall, and F1 over the words in the expected answer.

    Precision is the share of the output's words that are in the expected
    answer; recall is the share of the expected answer's words that appear
    in the output. F1 is their harmonic mean.
    """
    if output is None:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}
    expected_words = set(_words(expected))
    output_words = _words(output)
    if not expected_words or not output_words:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}
    hits = sum(1 for w in output_words if w in expected_words)
    precision = hits / len(output_words)
    recall = len(expected_words & set(output_words)) / len(expected_words)
    f1 = 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)
    return {"precision": precision, "recall": recall, "f1": f1}


@dataclass(frozen=True)
class JudgeVerdict:
    """One judge's call on one case: a score from 0 to 1 and why."""

    score: float
    reason: str


class Judge(Protocol):
    """The one method every judge must provide."""

    @property
    def name(self) -> str:
        """A short label for the judge, recorded in score reports."""
        ...

    def judge(self, prompt: str, expected: str, output: str | None) -> JudgeVerdict:
        """Score one output against its expected answer."""
        ...


class FakeJudge:
    """A judge that scores by fixed rules, so tests stay deterministic.

    Exact match scores 1.0, an output that contains the whole expected
    answer scores 0.8, anything else gets its word-overlap F1, and a
    missing output gets no verdict at all.
    """

    def __init__(self, name="fake-judge"):
        self._name = name
        self.calls = []

    @property
    def name(self):
        return self._name

    def judge(self, prompt, expected, output):
        self.calls.append((prompt, expected, output))
        if output is None:
            return None
        if exact_match(output, expected) == 1.0:
            return JudgeVerdict(score=1.0, reason="exact match")
        if set(_words(expected)) <= set(_words(output)):
            return JudgeVerdict(score=0.8, reason="output contains the expected answer")
        f1 = word_overlap(output, expected)["f1"]
        return JudgeVerdict(score=f1, reason=f"partial overlap (f1={f1:.2f})")


@dataclass
class CaseScore:
    """How one case scored, across every scorer that ran."""

    case_id: str
    scores: dict = field(default_factory=dict)
    judge_score: float | None = None
    judge_reason: str | None = None


@dataclass
class ScoreReport:
    """Everything one scoring pass over a run produced."""

    model: str
    dataset: str
    scored_at: str
    judge: str | None
    cases: list = field(default_factory=list)

    @property
    def means(self):
        """Mean of each metric, over the cases that have it.

        Automatic scorers cover every case (errors score 0); the judge
        mean covers only cases the judge actually scored.
        """
        totals = {}
        counts = {}
        for case in self.cases:
            for name, value in case.scores.items():
                totals[name] = totals.get(name, 0.0) + value
                counts[name] = counts.get(name, 0) + 1
            if case.judge_score is not None:
                totals["judge"] = totals.get("judge", 0.0) + case.judge_score
                counts["judge"] = counts.get("judge", 0) + 1
        return {name: totals[name] / counts[name] for name in totals}

    def to_dict(self):
        return {
            "model": self.model,
            "dataset": self.dataset,
            "scored_at": self.scored_at,
            "judge": self.judge,
            "cases": [asdict(c) for c in self.cases],
            "means": self.means,
        }

    @classmethod
    def from_dict(cls, data):
        cases = [CaseScore(**c) for c in data["cases"]]
        return cls(model=data["model"], dataset=data["dataset"],
                   scored_at=data["scored_at"], judge=data.get("judge"),
                   cases=cases)

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path):
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def score_run(run_result, judge=None):
    """Score every case in a run: exact match, word overlap, and the judge.

    ``judge`` is optional; without one, the report has no judge scores.
    """
    scored_at = datetime.now(timezone.utc).isoformat()
    cases = []
    for result in run_result.results:
        overlap = word_overlap(result.output, result.expected)
        scores = {
            "exact_match": exact_match(result.output, result.expected),
            "overlap_precision": overlap["precision"],
            "overlap_recall": overlap["recall"],
            "overlap_f1": overlap["f1"],
        }
        case_score = CaseScore(case_id=result.case_id, scores=scores)
        if judge is not None:
            verdict = judge.judge(result.prompt, result.expected, result.output)
            if verdict is not None:
                case_score.judge_score = verdict.score
                case_score.judge_reason = verdict.reason
        cases.append(case_score)
    return ScoreReport(model=run_result.model, dataset=run_result.dataset,
                       scored_at=scored_at,
                       judge=judge.name if judge is not None else None,
                       cases=cases)
