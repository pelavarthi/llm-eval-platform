"""Cost + latency: what a run actually spent, and whether it was too much.

Two things every eval run should report alongside its scores:

- **Cost.** A ``Pricing`` is a per-1k-token price for input and output.
  Tokens are estimated from word count (~4 tokens per 3 words) because
  the runner records prompts and outputs, not token counts — good
  enough to compare models and to catch a runaway bill, not an invoice.
- **Latency.** Mean, p50, p95, and max per-case latency, from the
  timings the runner already records.

A ``Budget`` caps a run: a maximum total cost, a maximum total time,
or both. ``check`` raises ``BudgetExceeded`` when a summary is over
either cap, so a CI job can stop before the bill grows.
"""

import json
import math
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path


def estimate_tokens(text):
    """Rough token count: about 4 tokens per 3 words."""
    if not text:
        return 0
    return math.ceil(len(text.split()) * 4 / 3)


@dataclass(frozen=True)
class Pricing:
    """Dollars per 1k input tokens and per 1k output tokens."""

    name: str
    input_per_1k: float
    output_per_1k: float

    def cost(self, input_tokens, output_tokens):
        return (input_tokens / 1000 * self.input_per_1k
                + output_tokens / 1000 * self.output_per_1k)


def _percentile(sorted_values, pct):
    """Linear-interpolated percentile over an already-sorted list."""
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return sorted_values[0]
    rank = pct / 100 * (len(sorted_values) - 1)
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return sorted_values[int(rank)]
    weight = rank - low
    return sorted_values[low] * (1 - weight) + sorted_values[high] * weight


@dataclass
class CaseCost:
    """What one case cost, in tokens, dollars, and seconds."""

    case_id: str
    input_tokens: int
    output_tokens: int
    cost: float
    latency_seconds: float


@dataclass
class CostSummary:
    """Cost and latency for a whole run."""

    model: str
    dataset: str
    pricing: str
    summarized_at: str
    cases: list = field(default_factory=list)

    @property
    def total_cost(self):
        return sum(c.cost for c in self.cases)

    @property
    def total_seconds(self):
        return sum(c.latency_seconds for c in self.cases)

    @property
    def cost_per_case(self):
        return self.total_cost / len(self.cases) if self.cases else 0.0

    @property
    def mean_latency(self):
        return self.total_seconds / len(self.cases) if self.cases else 0.0

    @property
    def p50_latency(self):
        return _percentile(sorted(c.latency_seconds for c in self.cases), 50)

    @property
    def p95_latency(self):
        return _percentile(sorted(c.latency_seconds for c in self.cases), 95)

    @property
    def max_latency(self):
        return max((c.latency_seconds for c in self.cases), default=0.0)

    def to_dict(self):
        return {
            "model": self.model,
            "dataset": self.dataset,
            "pricing": self.pricing,
            "summarized_at": self.summarized_at,
            "cases": [asdict(c) for c in self.cases],
            "total_cost": self.total_cost,
            "total_seconds": self.total_seconds,
            "cost_per_case": self.cost_per_case,
            "mean_latency": self.mean_latency,
            "p50_latency": self.p50_latency,
            "p95_latency": self.p95_latency,
            "max_latency": self.max_latency,
        }

    @classmethod
    def from_dict(cls, data):
        cases = [CaseCost(**c) for c in data["cases"]]
        return cls(model=data["model"], dataset=data["dataset"],
                   pricing=data["pricing"],
                   summarized_at=data["summarized_at"], cases=cases)

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path):
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def summarize_cost(run_result, pricing):
    """Price one run: token estimates from prompts and outputs, latency
    from the runner's timings. A case with no output costs input only.
    """
    cases = []
    for result in run_result.results:
        input_tokens = estimate_tokens(result.prompt)
        output_tokens = estimate_tokens(result.output)
        cases.append(CaseCost(
            case_id=result.case_id,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cost=pricing.cost(input_tokens, output_tokens),
            latency_seconds=result.latency_seconds,
        ))
    return CostSummary(model=run_result.model, dataset=run_result.dataset,
                       pricing=pricing.name,
                       summarized_at=datetime.now(timezone.utc).isoformat(),
                       cases=cases)


class BudgetExceeded(Exception):
    """A cost summary went over a budget cap."""


@dataclass
class Budget:
    """Caps for one run. A cap of ``None`` means no limit on that side."""

    max_cost: float | None = None
    max_seconds: float | None = None

    def check(self, summary):
        """Raise ``BudgetExceeded`` when the summary is over either cap."""
        over = []
        if self.max_cost is not None and summary.total_cost > self.max_cost:
            over.append(f"cost ${summary.total_cost:.4f} "
                        f"over ${self.max_cost:.4f} budget")
        if self.max_seconds is not None and summary.total_seconds > self.max_seconds:
            over.append(f"time {summary.total_seconds:.2f}s "
                        f"over {self.max_seconds:.2f}s budget")
        if over:
            raise BudgetExceeded("; ".join(over))
        return True

    def remaining(self, summary):
        """What is left of each cap after this run (None where uncapped)."""
        return {
            "cost": (None if self.max_cost is None
                     else self.max_cost - summary.total_cost),
            "seconds": (None if self.max_seconds is None
                        else self.max_seconds - summary.total_seconds),
        }
