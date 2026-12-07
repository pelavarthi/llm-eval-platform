#!/usr/bin/env python3
"""End-to-end demo: run the whole eval platform on the golden datasets
and check the guarantees, not just show them.

    python3 demo.py               # writes runs/demo/
    python3 demo.py --out runs/x  # write the outputs somewhere else

The demo runs a good model and a sloppy model over the general
knowledge set, scores both, checks the v2 prompt against v1, compares
the two runs, calibrates the judge against human labels, and prices
the good run — then checks seven things and exits 1 if any of them
fails, so it doubles as a smoke test.
"""

import argparse
import json
from pathlib import Path

from llmeval import (Budget, BudgetExceeded, FakeJudge, FakeModel,
                     Pricing, calibrate, compare_reports, load_dataset,
                     load_labels, load_prompt, run_dataset,
                     run_regression, score_run, summarize_cost,
                     to_html, to_markdown)

ROOT = Path(__file__).resolve().parent
DATASET = ROOT / "datasets" / "general-knowledge.jsonl"
ANSWERS = ROOT / "demo" / "answers.json"
SLOPPY_ANSWERS = ROOT / "demo" / "sloppy-answers.json"
LABELS = ROOT / "demo" / "labels.jsonl"
OLD_PROMPT = ROOT / "prompts" / "qa-v1.json"
NEW_PROMPT = ROOT / "prompts" / "qa-v2.json"
PRICING = Pricing("demo", input_per_1k=0.005, output_per_1k=0.015)
BUDGET = Budget(max_cost=1.00, max_seconds=60.0)


def _load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="demo.py",
        description="Run the full eval pipeline on the golden datasets "
                    "and check the guarantees.")
    parser.add_argument("--out", default=str(ROOT / "runs" / "demo"),
                        help="where to write the demo outputs")
    parser.add_argument("--answers", default=str(ANSWERS),
                        help="JSON answers for the good model "
                             "(a bad file here makes the checks fail)")
    parser.add_argument("--sloppy-answers", default=str(SLOPPY_ANSWERS),
                        help="JSON answers for the sloppy model")
    args = parser.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    dataset = load_dataset(DATASET)
    answers = _load_json(args.answers)

    good = run_dataset(FakeModel(answers, name="demo-good"), dataset)
    good.save(out / "run.json")
    sloppy = run_dataset(
        FakeModel(_load_json(args.sloppy_answers), name="demo-sloppy"),
        dataset)
    sloppy.save(out / "run-sloppy.json")
    print(f"ran {len(dataset.cases)} cases with two models "
          f"({good.error_count} errors)")

    good_scores = score_run(good, judge=FakeJudge())
    good_scores.save(out / "scores.json")
    sloppy_scores = score_run(sloppy, judge=FakeJudge())
    sloppy_scores.save(out / "scores-sloppy.json")
    print(f"scored both runs: good exact match "
          f"{good_scores.means['exact_match']:.2f}, sloppy "
          f"{sloppy_scores.means['exact_match']:.2f}")

    regression = run_regression(FakeModel(answers, name="demo-good"),
                                dataset, load_prompt(OLD_PROMPT),
                                load_prompt(NEW_PROMPT), judge=FakeJudge())
    regression.save(out / "regression.json")
    print(f"prompt v2 vs v1: "
          f"{'PASS' if regression.passed else 'FAIL'} "
          f"({', '.join(f'{d.name} {d.delta:+.2f}' for d in regression.deltas)})")

    comparison = compare_reports([good_scores, sloppy_scores],
                                 labels=["demo-good", "demo-sloppy"],
                                 dataset=dataset)
    comparison.save(out / "comparison.json")
    (out / "comparison.md").write_text(to_markdown(comparison),
                                       encoding="utf-8")
    (out / "comparison.html").write_text(to_html(comparison),
                                         encoding="utf-8")
    print("compared the runs: best exact match is "
          f"{comparison.best['exact_match']}")

    calibration = calibrate(good_scores, load_labels(LABELS))
    calibration.save(out / "calibration.json")
    print(f"judge calibration: agreement {calibration.agreement:.2f}, "
          f"kappa {calibration.kappa:.2f}")

    costs = summarize_cost(good, PRICING)
    costs.save(out / "costs.json")
    print(f"good run cost ${costs.total_cost:.4f} "
          f"in {costs.total_seconds:.2f}s")

    checks = []

    def check(name, passed, detail=""):
        checks.append(passed)
        mark = "ok  " if passed else "FAIL"
        print(f"  [{mark}] {name}" + (f" — {detail}" if detail else ""))

    check("good run had no errors", good.error_count == 0,
          f"{good.error_count} errors")
    scored = [value for report in (good_scores, sloppy_scores)
              for case in report.cases for value in case.scores.values()]
    scored += [case.judge_score for report in (good_scores, sloppy_scores)
               for case in report.cases if case.judge_score is not None]
    check("every score is between 0 and 1",
          all(0.0 <= value <= 1.0 for value in scored),
          f"{len(scored)} scores")
    check("good model scores well",
          good_scores.means["exact_match"] >= 0.5,
          f"exact match {good_scores.means['exact_match']:.2f}")
    check("prompt v2 did not regress v1", regression.passed,
          ("dropped: " + ", ".join(regression.failures)
           if regression.failures else "no metric dropped"))
    check("judge agrees with humans", calibration.agreement >= 0.8,
          f"agreement {calibration.agreement:.2f}, "
          f"kappa {calibration.kappa:.2f}")
    try:
        BUDGET.check(costs)
        check("run stayed under budget", True,
              f"${costs.total_cost:.4f} in {costs.total_seconds:.2f}s")
    except BudgetExceeded as exc:
        check("run stayed under budget", False, str(exc))
    metric_names = set()
    for label_means in comparison.means.values():
        metric_names.update(label_means)
    check("comparison names a best run for every metric",
          set(comparison.best) == metric_names,
          f"{len(comparison.best)} metrics")

    failed = checks.count(False)
    if failed:
        print(f"demo FAILED: {failed} of {len(checks)} checks failed")
        return 1
    print(f"demo passed: all {len(checks)} checks passed -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
