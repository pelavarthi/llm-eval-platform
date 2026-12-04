"""Prompt regression tests: did a prompt change make the answers worse?

Run the same dataset through the same model twice — once with the old
prompt version, once with the new — score both runs, and compare the
means. The gate fails if any metric drops by more than its tolerance.
The default tolerance is 0: no metric may drop at all.

    report = run_regression(model, dataset, old_prompt, new_prompt)
    report.passed        # False if any metric dropped
    report.failures      # ["exact_match"] — the metrics that dropped
    report.deltas        # one MetricDelta per metric, old vs new
    report.cases         # per-case diffs, flagging the cases that got worse
"""

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from .prompts import PromptedModel
from .runner import run_dataset
from .scorers import score_run


@dataclass(frozen=True)
class MetricDelta:
    """How one metric moved between the old and the new prompt."""

    name: str
    old: float
    new: float
    delta: float
    tolerance: float
    passed: bool


@dataclass(frozen=True)
class CaseDiff:
    """How one case's scores moved between the old and the new prompt."""

    case_id: str
    deltas: dict = field(default_factory=dict)
    regressed: bool = False


@dataclass
class RegressionReport:
    """Everything one prompt comparison produced."""

    model: str
    dataset: str
    old_prompt: str
    new_prompt: str
    checked_at: str
    deltas: list = field(default_factory=list)
    cases: list = field(default_factory=list)

    @property
    def passed(self):
        """True when no metric dropped beyond its tolerance."""
        return all(d.passed for d in self.deltas)

    @property
    def failures(self):
        """The metrics that dropped beyond their tolerance."""
        return [d.name for d in self.deltas if not d.passed]

    @property
    def regressed_cases(self):
        """The cases that got worse on at least one metric."""
        return [c for c in self.cases if c.regressed]

    @property
    def old_means(self):
        return {d.name: d.old for d in self.deltas}

    @property
    def new_means(self):
        return {d.name: d.new for d in self.deltas}

    def to_dict(self):
        return {
            "model": self.model,
            "dataset": self.dataset,
            "old_prompt": self.old_prompt,
            "new_prompt": self.new_prompt,
            "checked_at": self.checked_at,
            "old_means": self.old_means,
            "new_means": self.new_means,
            "deltas": [asdict(d) for d in self.deltas],
            "cases": [asdict(c) for c in self.cases],
            "passed": self.passed,
            "failures": self.failures,
        }

    @classmethod
    def from_dict(cls, data):
        deltas = [MetricDelta(**d) for d in data["deltas"]]
        cases = [CaseDiff(**c) for c in data["cases"]]
        return cls(model=data["model"], dataset=data["dataset"],
                   old_prompt=data["old_prompt"], new_prompt=data["new_prompt"],
                   checked_at=data["checked_at"], deltas=deltas, cases=cases)

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path):
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def run_regression(model, dataset, old_prompt, new_prompt, judge=None,
                   tolerances=None):
    """Run ``dataset`` under both prompt versions and compare the scores.

    ``tolerances`` maps metric names to how far a metric may drop and
    still pass (default 0.0 — no drop allowed). A tolerance for a metric
    the scorers never produce raises ValueError, so a typo fails loudly
    instead of silently disabling the gate.
    """
    old_report = score_run(
        run_dataset(PromptedModel(model, old_prompt), dataset), judge=judge)
    new_report = score_run(
        run_dataset(PromptedModel(model, new_prompt), dataset), judge=judge)
    report = compare_reports(old_report, new_report, old_prompt, new_prompt,
                             tolerances=tolerances)
    # The run reports carry the wrapped model name ("fake+qa-v2"); record
    # the base model instead — the prompt versions have their own fields.
    report.model = model.name
    return report


def compare_reports(old_report, new_report, old_prompt, new_prompt,
                    tolerances=None):
    """Compare two score reports over the same dataset and model.

    Only metrics present in both reports are compared. ``old_prompt`` and
    ``new_prompt`` are labels (usually ``PromptVersion.label``).
    """
    tolerances = dict(tolerances or {})
    unknown = sorted(set(tolerances) - set(old_report.means)
                     - set(new_report.means))
    if unknown:
        raise ValueError(f"unknown metric(s) in tolerances: "
                         f"{', '.join(unknown)}")

    checked_at = datetime.now(timezone.utc).isoformat()
    deltas = []
    for name in sorted(set(old_report.means) & set(new_report.means)):
        old = old_report.means[name]
        new = new_report.means[name]
        tolerance = tolerances.get(name, 0.0)
        deltas.append(MetricDelta(name=name, old=old, new=new,
                                  delta=new - old, tolerance=tolerance,
                                  passed=new - old >= -tolerance))

    old_by_case = {c.case_id: c for c in old_report.cases}
    new_by_case = {c.case_id: c for c in new_report.cases}
    cases = []
    for case_id in old_by_case:
        if case_id not in new_by_case:
            continue
        old_scores = old_by_case[case_id].scores
        new_scores = new_by_case[case_id].scores
        case_deltas = {}
        regressed = False
        for name in sorted(set(old_scores) & set(new_scores)):
            delta = new_scores[name] - old_scores[name]
            case_deltas[name] = delta
            if delta < -tolerances.get(name, 0.0):
                regressed = True
        old_judge = old_by_case[case_id].judge_score
        new_judge = new_by_case[case_id].judge_score
        if old_judge is not None and new_judge is not None:
            delta = new_judge - old_judge
            case_deltas["judge"] = delta
            if delta < -tolerances.get("judge", 0.0):
                regressed = True
        cases.append(CaseDiff(case_id=case_id, deltas=case_deltas,
                              regressed=regressed))

    return RegressionReport(
        model=new_report.model, dataset=new_report.dataset,
        old_prompt=old_prompt.label if hasattr(old_prompt, "label")
        else str(old_prompt),
        new_prompt=new_prompt.label if hasattr(new_prompt, "label")
        else str(new_prompt),
        checked_at=checked_at, deltas=deltas, cases=cases)
