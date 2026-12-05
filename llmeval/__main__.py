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
"""

import argparse
import json
import sys
from pathlib import Path

from .compare import compare_reports, to_html, to_markdown
from .dataset import load_dataset
from .model import FakeModel
from .prompts import load_prompt
from .regression import run_regression
from .runner import run_dataset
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


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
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
