"""Runner: execute a dataset against a model and record what happened.

One run produces a ``RunResult``: every case's output, how long each call
took, and any errors, saved as JSON so scorers and reports (Days 3 and 5)
can read it back without re-running the model.
"""

import json
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path


@dataclass
class CaseResult:
    """What the model did on one case."""

    case_id: str
    prompt: str
    expected: str
    output: str | None
    latency_seconds: float
    error: str | None = None


@dataclass
class RunResult:
    """Everything one run of a dataset produced."""

    model: str
    dataset: str
    started_at: str
    results: list = field(default_factory=list)

    @property
    def total_seconds(self):
        return sum(r.latency_seconds for r in self.results)

    @property
    def error_count(self):
        return sum(1 for r in self.results if r.error is not None)

    def to_dict(self):
        return {
            "model": self.model,
            "dataset": self.dataset,
            "started_at": self.started_at,
            "results": [asdict(r) for r in self.results],
        }

    @classmethod
    def from_dict(cls, data):
        results = [CaseResult(**r) for r in data["results"]]
        return cls(model=data["model"], dataset=data["dataset"],
                   started_at=data["started_at"], results=results)

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path):
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def run_dataset(model, dataset):
    """Run every case in ``dataset`` through ``model``, timing each call.

    A case that raises is recorded with its error and the run continues,
    so one bad prompt never loses the rest of the results.
    """
    started_at = datetime.now(timezone.utc).isoformat()
    results = []
    for case in dataset.cases:
        start = time.perf_counter()
        try:
            output = model.complete(case.prompt)
            error = None
        except Exception as exc:  # noqa: BLE001 - record, don't crash the run
            output = None
            error = f"{type(exc).__name__}: {exc}"
        results.append(CaseResult(
            case_id=case.id,
            prompt=case.prompt,
            expected=case.expected,
            output=output,
            latency_seconds=time.perf_counter() - start,
            error=error,
        ))
    return RunResult(model=model.name, dataset=dataset.name,
                     started_at=started_at, results=results)
