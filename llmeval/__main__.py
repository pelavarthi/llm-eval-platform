"""Command line: run a dataset, or compare two prompt versions on one.

Run a dataset through the fake model and save the results:

    python -m llmeval datasets/math.jsonl --out runs/math.json
    python -m llmeval datasets/math.jsonl --answers answers.json --out runs/math.json
    python -m llmeval datasets/math.jsonl --out runs/math.json --score-out runs/scores.json

``--answers`` is a JSON object mapping prompts to answers; without it the
fake model answers "I don't know" to everything. ``--score-out`` also
scores the run (exact match, word overlap, fake judge) and saves the report.

Compare two prompt versions over the same dataset:

    python -m llmeval regress datasets/math.jsonl \\
        --old prompts/qa-v1.json --new prompts/qa-v2.json \\
        --answers answers.json --out runs/regression.json

The gate passes when no metric drops; ``--tolerance metric=value`` allows
a named metric to drop by that much. The command exits 1 when the gate
fails, so it works as a check in CI. ``--answers`` maps the exact text the
model sees — the case prompt after the version's template is applied —
to answers, so each version gets its own entries.

Compare two or more scored runs side by side:

    python -m llmeval compare runs/a-scores.json runs/b-scores.json \\
        --labels model-a model-b --dataset datasets/math.jsonl \\
        --out runs/comparison.json --md runs/comparison.md \\
        --html runs/comparison.html

``--labels`` names each report in the tables; without it, the model name
is used. ``--dataset`` adds the per-tag breakdowns. ``--md`` and
``--html`` write the same comparison as a Markdown or HTML report.

Calibrate a judge against human labels:

    python -m llmeval calibrate runs/scores.json --labels labels.jsonl \\
        --out runs/calibration.json

``labels.jsonl`` is one ``{"case_id": ..., "label": 0..1}`` per line.
Prints agreement, Cohen's kappa, mean absolute error, and the threshold
where the judge agrees with humans most.

Price a run and check it against a budget:

    python -m llmeval cost runs/math.json --price-in 0.005 \\
        --price-out 0.015 --budget 1.00 --out runs/costs.json

Prices are dollars per 1k tokens; tokens are estimated from word count.
The command exits 1 when the run is over budget, so it works as a
check in CI.
"""

import argparse
import json
import sys
from pathlib import Path

from .calibration import calibrate, load_labels
from .compare import compare_reports, to_html, to_markdown
from .costs import Budget, BudgetExceeded, Pricing, summarize_cost
from .dataset import load_dataset
from .model import FakeModel
from .prompts import load_prompt
from .regression import run_regression
from .runner import RunResult, run_dataset
from .scorers import FakeJudge, ScoreReport, score_run


def _load_answers(path):
    if not path:
        return {}
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _run_command(args):
    result = run_dataset(FakeModel(_load_answers(args.answers)),
                         load_dataset(args.dataset))
    result.save(args.out)
    print(f"ran {len(result.results)} cases in {result.total_seconds:.2f}s "
          f"({result.error_count} errors) -> {args.out}")
    if args.score_out:
        report = score_run(result, judge=FakeJudge())
        report.save(args.score_out)
        means = ", ".join(f"{name}={value:.2f}"
                          for name, value in report.means.items())
        print(f"scored {len(report.cases)} cases ({means}) -> {args.score_out}")
    return 0


def _parse_tolerances(values):
    tolerances = {}
    for value in values or []:
        try:
            name, amount = value.split("=", 1)
            tolerances[name] = float(amount)
        except ValueError:
            raise SystemExit(f"--tolerance expects metric=value, got '{value}'")
    return tolerances


def _regress_command(args):
    old = load_prompt(args.old)
    new = load_prompt(args.new)
    judge = FakeJudge() if args.judge else None
    report = run_regression(FakeModel(_load_answers(args.answers)),
                            load_dataset(args.dataset),
                            old, new, judge=judge,
                            tolerances=_parse_tolerances(args.tolerance))
    report.save(args.out)
    print(f"{old.label} vs {new.label} on {report.dataset} "
          f"({len(report.cases)} cases)")
    for delta in report.deltas:
        sign = "+" if delta.delta >= 0 else ""
        print(f"  {delta.name}: {delta.old:.2f} -> {delta.new:.2f} "
              f"({sign}{delta.delta:.2f})")
    if report.regressed_cases:
        print("  cases that got worse: "
              + ", ".join(c.case_id for c in report.regressed_cases))
    print(f"{'PASS' if report.passed else 'FAIL'}: "
          f"{'no metric dropped' if report.passed else 'dropped: ' + ', '.join(report.failures)}"
          f" -> {args.out}")
    return 0 if report.passed else 1


def _compare_command(args):
    reports = [ScoreReport.load(path) for path in args.reports]
    dataset = load_dataset(args.dataset) if args.dataset else None
    report = compare_reports(reports, labels=args.labels, dataset=dataset)
    report.save(args.out)
    print(f"compared {len(reports)} runs on {report.dataset} "
          f"({', '.join(report.labels)}) -> {args.out}")
    for name in sorted(report.best):
        print(f"  best {name}: {report.best[name]} "
              f"({report.means[report.best[name]][name]:.2f})")
    if args.md:
        Path(args.md).write_text(to_markdown(report), encoding="utf-8")
        print(f"markdown report -> {args.md}")
    if args.html:
        Path(args.html).write_text(to_html(report), encoding="utf-8")
        print(f"html report -> {args.html}")
    return 0


def _calibrate_command(args):
    report = ScoreReport.load(args.report)
    labels = load_labels(args.labels)
    result = calibrate(report, labels, threshold=args.threshold)
    result.save(args.out)
    print(f"calibrated {report.judge} on {report.dataset} "
          f"({len(result.cases)} labeled cases)")
    print(f"  agreement {result.agreement:.2f}  kappa {result.kappa:.2f}  "
          f"mean abs error {result.mean_abs_error:.2f}")
    print(f"  confusion tp={result.confusion['tp']} fp={result.confusion['fp']} "
          f"tn={result.confusion['tn']} fn={result.confusion['fn']}")
    if result.best_threshold != args.threshold:
        print(f"  best threshold {result.best_threshold:.2f} "
              f"(agreement {result.best_agreement:.2f}, "
              f"vs {result.agreement:.2f} at {args.threshold:.2f})")
    print(f"calibration -> {args.out}")
    return 0


def _cost_command(args):
    run = RunResult.load(args.run)
    pricing = Pricing("cli", input_per_1k=args.price_in,
                      output_per_1k=args.price_out)
    summary = summarize_cost(run, pricing)
    if args.out:
        summary.save(args.out)
    print(f"costed {len(summary.cases)} cases on {summary.model} "
          f"({summary.dataset})")
    print(f"  total cost ${summary.total_cost:.4f} "
          f"(${summary.cost_per_case:.4f} per case)")
    print(f"  latency mean {summary.mean_latency:.3f}s  "
          f"p50 {summary.p50_latency:.3f}s  p95 {summary.p95_latency:.3f}s  "
          f"max {summary.max_latency:.3f}s")
    budget = Budget(max_cost=args.budget, max_seconds=args.max_seconds)
    try:
        budget.check(summary)
    except BudgetExceeded as exc:
        print(f"OVER BUDGET: {exc}")
        return 1
    if args.out:
        print(f"cost summary -> {args.out}")
    return 0


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "calibrate":
        parser = argparse.ArgumentParser(
            prog="llmeval calibrate",
            description="Calibrate a judge against human labels.")
        parser.add_argument("report", help="score report JSON file")
        parser.add_argument("--labels", required=True,
                            help="JSONL file of {case_id, label} rows")
        parser.add_argument("--threshold", type=float, default=0.5,
                            help="score at or above this counts as right")
        parser.add_argument("--out", required=True,
                            help="where to write the calibration JSON")
        return _calibrate_command(parser.parse_args(argv[1:]))
    if argv and argv[0] == "cost":
        parser = argparse.ArgumentParser(
            prog="llmeval cost",
            description="Price a run and check it against a budget.")
        parser.add_argument("run", help="run result JSON file")
        parser.add_argument("--price-in", type=float, required=True,
                            help="dollars per 1k input tokens")
        parser.add_argument("--price-out", type=float, required=True,
                            help="dollars per 1k output tokens")
        parser.add_argument("--budget", type=float,
                            help="max total cost in dollars (exits 1 if over)")
        parser.add_argument("--max-seconds", type=float,
                            help="max total time in seconds (exits 1 if over)")
        parser.add_argument("--out", help="also write the cost summary here")
        return _cost_command(parser.parse_args(argv[1:]))
    if argv and argv[0] == "compare":
        parser = argparse.ArgumentParser(
            prog="llmeval compare",
            description="Compare two or more scored runs side by side.")
        parser.add_argument("reports", nargs="+",
                            help="score report JSON files to compare")
        parser.add_argument("--labels", nargs="+",
                            help="name for each report, in order")
        parser.add_argument("--dataset",
                            help="JSONL dataset file, for per-tag breakdowns")
        parser.add_argument("--out", required=True,
                            help="where to write the comparison JSON")
        parser.add_argument("--md", help="also write the Markdown report here")
        parser.add_argument("--html", help="also write the HTML report here")
        return _compare_command(parser.parse_args(argv[1:]))
    if argv and argv[0] == "regress":
        parser = argparse.ArgumentParser(
            prog="llmeval regress",
            description="Compare two prompt versions over the same dataset.")
        parser.add_argument("dataset", help="path to a JSONL dataset file")
        parser.add_argument("--old", required=True,
                            help="JSON file for the old prompt version")
        parser.add_argument("--new", required=True,
                            help="JSON file for the new prompt version")
        parser.add_argument("--answers",
                            help="JSON file mapping prompts to answers")
        parser.add_argument("--judge", action="store_true",
                            help="also score with the fake judge")
        parser.add_argument("--tolerance", action="append", default=[],
                            help="allow a metric to drop this much, "
                                 "as metric=value (repeatable)")
        parser.add_argument("--out", required=True,
                            help="where to write the regression report JSON")
        return _regress_command(parser.parse_args(argv[1:]))

    parser = argparse.ArgumentParser(prog="llmeval",
                                     description="Run a golden dataset through a model.")
    parser.add_argument("dataset", help="path to a JSONL dataset file")
    parser.add_argument("--answers", help="JSON file mapping prompts to answers")
    parser.add_argument("--out", required=True, help="where to write the run JSON")
    parser.add_argument("--score-out", help="also score the run and write the report here")
    return _run_command(parser.parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
