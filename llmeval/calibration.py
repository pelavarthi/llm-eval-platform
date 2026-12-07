"""Judge calibration: how much should you trust the judge?

A judge is only useful if it agrees with a human. ``calibrate`` takes a
scored report (Day 3) and a file of human labels — one 0..1 score per
case, from a person reading the same outputs — and measures the
agreement: raw agreement, Cohen's kappa (agreement beyond chance),
mean absolute error, and a confusion table. It also sweeps the
decision threshold to find the one where the judge agrees with humans
most, so a judge that scores generously can be reined in by raising
the bar instead of being thrown out.

Labels are JSONL, one per line:

    {"case_id": "capitals-1", "label": 1.0, "note": "right city, wrong country"}
    {"case_id": "capitals-2", "label": 0.0}

``label`` is 0..1; 1 means the human thought the answer was right.
"""

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path


@dataclass(frozen=True)
class HumanLabel:
    """One person's verdict on one case: 1 means the answer was right."""

    case_id: str
    label: float
    note: str = ""


def load_labels(path):
    """Load human labels from a JSONL file, one ``HumanLabel`` per line.

    A label outside 0..1, a missing field, or a repeated case id fails
    loudly — a mislabeled file would make the calibration meaningless.
    """
    path = Path(path)
    labels = {}
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            data = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{number}: not valid JSON: {exc}") from exc
        if not isinstance(data, dict):
            raise ValueError(f"{path}:{number}: label must be a JSON object")
        case_id = data.get("case_id")
        label = data.get("label")
        if not case_id or not isinstance(case_id, str):
            raise ValueError(f"{path}:{number}: label needs a case_id")
        if not isinstance(label, (int, float)) or isinstance(label, bool):
            raise ValueError(f"{path}:{number}: label must be a number")
        if not 0.0 <= label <= 1.0:
            raise ValueError(f"{path}:{number}: label must be between 0 and 1")
        if case_id in labels:
            raise ValueError(f"{path}:{number}: duplicate label for {case_id}")
        labels[case_id] = HumanLabel(case_id=case_id, label=float(label),
                                     note=data.get("note", ""))
    return labels


def _binarize(score, threshold):
    return 1 if score >= threshold else 0


def _confusion(pairs, threshold):
    """Count true/false positives and negatives at one threshold."""
    counts = {"tp": 0, "fp": 0, "tn": 0, "fn": 0}
    for judge_score, human_label in pairs:
        predicted = _binarize(judge_score, threshold)
        actual = _binarize(human_label, threshold)
        if predicted == 1 and actual == 1:
            counts["tp"] += 1
        elif predicted == 1 and actual == 0:
            counts["fp"] += 1
        elif predicted == 0 and actual == 0:
            counts["tn"] += 1
        else:
            counts["fn"] += 1
    return counts


def _kappa(counts):
    """Cohen's kappa: agreement corrected for chance agreement.

    1.0 is perfect agreement, 0 is no better than chance, negative
    means the judge disagrees with humans more often than chance.
    """
    total = sum(counts.values())
    if total == 0:
        return 0.0
    observed = (counts["tp"] + counts["tn"]) / total
    chance = (((counts["tp"] + counts["fp"]) * (counts["tp"] + counts["fn"])
               + (counts["tn"] + counts["fn"]) * (counts["tn"] + counts["fp"]))
              / (total * total))
    if chance == 1.0:
        return 1.0 if observed == 1.0 else 0.0
    return (observed - chance) / (1 - chance)


@dataclass
class CaseAgreement:
    """One case, judged and human-labeled side by side."""

    case_id: str
    judge_score: float
    human_label: float
    agree: bool


@dataclass
class CalibrationReport:
    """Everything one calibration pass over a scored report produced."""

    judge: str
    dataset: str
    calibrated_at: str
    threshold: float
    agreement: float
    kappa: float
    mean_abs_error: float
    confusion: dict = field(default_factory=dict)
    best_threshold: float = 0.5
    best_agreement: float = 0.0
    cases: list = field(default_factory=list)

    def to_dict(self):
        return {
            "judge": self.judge,
            "dataset": self.dataset,
            "calibrated_at": self.calibrated_at,
            "threshold": self.threshold,
            "agreement": self.agreement,
            "kappa": self.kappa,
            "mean_abs_error": self.mean_abs_error,
            "confusion": self.confusion,
            "best_threshold": self.best_threshold,
            "best_agreement": self.best_agreement,
            "cases": [asdict(c) for c in self.cases],
        }

    @classmethod
    def from_dict(cls, data):
        cases = [CaseAgreement(**c) for c in data["cases"]]
        return cls(judge=data["judge"], dataset=data["dataset"],
                   calibrated_at=data["calibrated_at"],
                   threshold=data["threshold"], agreement=data["agreement"],
                   kappa=data["kappa"], mean_abs_error=data["mean_abs_error"],
                   confusion=data["confusion"],
                   best_threshold=data.get("best_threshold", 0.5),
                   best_agreement=data.get("best_agreement", 0.0),
                   cases=cases)

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path):
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def _agreement_at(pairs, threshold):
    counts = _confusion(pairs, threshold)
    total = sum(counts.values())
    return (counts["tp"] + counts["tn"]) / total if total else 0.0


def best_threshold(pairs):
    """The threshold where the judge agrees with humans most.

    Sweeps 0.05 to 0.95 in steps of 0.05; on a tie the threshold
    closest to 0.5 wins, so the answer stays near the default.
    """
    best = (0.5, _agreement_at(pairs, 0.5))
    for step in range(1, 20):
        threshold = step / 20
        agreement = _agreement_at(pairs, threshold)
        if agreement > best[1] or (agreement == best[1]
                                   and abs(threshold - 0.5) < abs(best[0] - 0.5)):
            best = (threshold, agreement)
    return best


def calibrate(report, labels, threshold=0.5):
    """Compare a scored report's judge scores against human labels.

    Only cases that have both a judge score and a label count — a case
    the judge skipped (a model error) can't be calibrated. Raises
    ``ValueError`` when there is nothing to compare.
    """
    labels = dict(labels)
    pairs = []
    cases = []
    for case in report.cases:
        if case.judge_score is None or case.case_id not in labels:
            continue
        human = labels[case.case_id].label
        agree = (_binarize(case.judge_score, threshold)
                 == _binarize(human, threshold))
        pairs.append((case.judge_score, human))
        cases.append(CaseAgreement(case_id=case.case_id,
                                   judge_score=case.judge_score,
                                   human_label=human, agree=agree))
    if not pairs:
        raise ValueError("no cases have both a judge score and a human label")
    confusion = _confusion(pairs, threshold)
    total = len(pairs)
    agreement = (confusion["tp"] + confusion["tn"]) / total
    mean_abs_error = sum(abs(j - h) for j, h in pairs) / total
    best, best_agreement = best_threshold(pairs)
    return CalibrationReport(
        judge=report.judge or "unknown",
        dataset=report.dataset,
        calibrated_at=datetime.now(timezone.utc).isoformat(),
        threshold=threshold,
        agreement=agreement,
        kappa=_kappa(confusion),
        mean_abs_error=mean_abs_error,
        confusion=confusion,
        best_threshold=best,
        best_agreement=best_agreement,
        cases=cases,
    )
