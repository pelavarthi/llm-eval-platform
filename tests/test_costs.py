"""Tests for cost + latency: token estimates, pricing, latency
percentiles, budget caps, and the cost command."""

import json
import subprocess
import sys

import pytest

from llmeval import (Budget, BudgetExceeded, CostSummary, FakeModel,
                     Pricing, estimate_tokens, load_dataset, run_dataset,
                     summarize_cost)

_DATASET = (
    '{"id": "a", "prompt": "What is 2+2?", "expected": "4"}\n'
    '{"id": "b", "prompt": "What is 3+3?", "expected": "6"}\n'
    '{"id": "c", "prompt": "If x + 5 = 12, what is x?", "expected": "7"}\n'
)

_ANSWERS = {"What is 2+2?": "4", "What is 3+3?": "6",
            "If x + 5 = 12, what is x?": "9"}

_PRICING = Pricing("test-model", input_per_1k=0.005, output_per_1k=0.015)


def _run(tmp_path):
    path = tmp_path / "data.jsonl"
    path.write_text(_DATASET, encoding="utf-8")
    return run_dataset(FakeModel(_ANSWERS, name="model-a"),
                       load_dataset(path))


def test_estimate_tokens_uses_words():
    assert estimate_tokens("") == 0
    assert estimate_tokens("hello") == 2  # ceil(1 * 4/3)
    assert estimate_tokens("What is 2+2?") == 4  # ceil(3 * 4/3)
    assert estimate_tokens("one two three four five six") == 8


def test_summarize_cost_prices_prompt_and_output(tmp_path):
    summary = summarize_cost(_run(tmp_path), _PRICING)
    assert summary.model == "model-a"
    assert summary.pricing == "test-model"
    # "What is 2+2?" is 3 words -> 4 tokens in; "4" is 1 word -> 2 out.
    case_a = summary.cases[0]
    assert case_a.input_tokens == 4
    assert case_a.output_tokens == 2
    assert case_a.cost == pytest.approx(4 / 1000 * 0.005 + 2 / 1000 * 0.015)
    # "If x + 5 = 12, what is x?" is 9 words -> 12 tokens in.
    assert summary.cases[2].input_tokens == 12
    assert summary.total_cost == pytest.approx(sum(c.cost for c in summary.cases))
    assert summary.cost_per_case == pytest.approx(summary.total_cost / 3)


def test_summarize_cost_error_case_costs_input_only(tmp_path):
    path = tmp_path / "data.jsonl"
    path.write_text(_DATASET, encoding="utf-8")
    dataset = load_dataset(path)

    class _Failing:
        name = "failing"

        def complete(self, prompt):
            raise RuntimeError("boom")

    summary = summarize_cost(run_dataset(_Failing(), dataset), _PRICING)
    assert all(c.output_tokens == 0 for c in summary.cases)
    assert all(c.cost > 0 for c in summary.cases)  # input still cost money


def test_latency_stats_from_known_timings():
    from llmeval import CaseResult, RunResult
    results = [CaseResult(case_id=str(i), prompt="p", expected="e",
                          output="o", latency_seconds=seconds)
               for i, seconds in enumerate([0.1, 0.2, 0.3, 0.4])]
    run = RunResult(model="m", dataset="d", started_at="t", results=results)
    summary = summarize_cost(run, _PRICING)
    assert summary.total_seconds == pytest.approx(1.0)
    assert summary.mean_latency == pytest.approx(0.25)
    assert summary.p50_latency == pytest.approx(0.25)
    assert summary.p95_latency == pytest.approx(0.385)
    assert summary.max_latency == pytest.approx(0.4)


def test_budget_passes_under_caps_and_reports_remaining(tmp_path):
    summary = summarize_cost(_run(tmp_path), _PRICING)
    budget = Budget(max_cost=1.0, max_seconds=60.0)
    assert budget.check(summary) is True
    remaining = budget.remaining(summary)
    assert remaining["cost"] == pytest.approx(1.0 - summary.total_cost)
    assert remaining["seconds"] == pytest.approx(60.0 - summary.total_seconds)


def test_budget_raises_over_either_cap(tmp_path):
    summary = summarize_cost(_run(tmp_path), _PRICING)
    with pytest.raises(BudgetExceeded, match="cost"):
        Budget(max_cost=summary.total_cost / 2).check(summary)
    with pytest.raises(BudgetExceeded, match="time"):
        Budget(max_seconds=summary.total_seconds / 2).check(summary)
    assert Budget().check(summary) is True  # no caps, no failure
    assert Budget().remaining(summary) == {"cost": None, "seconds": None}


def test_cost_summary_save_and_load_round_trip(tmp_path):
    summary = summarize_cost(_run(tmp_path), _PRICING)
    path = tmp_path / "runs" / "costs.json"
    summary.save(path)
    loaded = CostSummary.load(path)
    assert loaded == summary
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["total_cost"] == pytest.approx(summary.total_cost)
    assert data["p95_latency"] == pytest.approx(summary.p95_latency)


def test_cli_cost_writes_summary_and_enforces_budget(tmp_path):
    run = _run(tmp_path)
    run_path = tmp_path / "run.json"
    run.save(run_path)
    out = tmp_path / "costs.json"
    proc = subprocess.run(
        [sys.executable, "-m", "llmeval", "cost", str(run_path),
         "--price-in", "0.005", "--price-out", "0.015",
         "--out", str(out)],
        capture_output=True, text=True, cwd=".")
    assert proc.returncode == 0, proc.stderr
    assert "total cost $" in proc.stdout
    assert "p95" in proc.stdout
    assert CostSummary.load(out).total_cost > 0
    proc = subprocess.run(
        [sys.executable, "-m", "llmeval", "cost", str(run_path),
         "--price-in", "0.005", "--price-out", "0.015",
         "--budget", "0.00001", "--out", str(out)],
        capture_output=True, text=True, cwd=".")
    assert proc.returncode == 1
    assert "OVER BUDGET" in proc.stdout
