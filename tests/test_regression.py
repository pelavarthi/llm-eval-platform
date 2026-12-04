"""Tests for prompt regression: versioned prompts and the pass/fail gate."""

import json
import subprocess
import sys

import pytest

from llmeval import (FakeJudge, FakeModel, PromptVersion, PromptedModel,
                     RegressionReport, load_dataset, load_prompt,
                     run_regression)
from llmeval.regression import compare_reports
from llmeval.scorers import score_run
from llmeval.runner import run_dataset

V1 = PromptVersion("qa", "v1", "{prompt}")
V2 = PromptVersion("qa", "v2", "Answer briefly: {prompt}")


def _dataset(tmp_path):
    path = tmp_path / "data.jsonl"
    path.write_text(
        '{"id": "a", "prompt": "What is 2+2?", "expected": "4"}\n'
        '{"id": "b", "prompt": "Capital of France?", "expected": "Paris"}\n'
        '{"id": "c", "prompt": "Name a primary color.", "expected": "red"}\n',
        encoding="utf-8")
    return load_dataset(path)


def _model(v1_answers, v2_answers):
    # FakeModel sees the wrapped prompt, so answers are keyed on it.
    answers = {V1.format(p): a for p, a in v1_answers.items()}
    answers.update({V2.format(p): a for p, a in v2_answers.items()})
    return FakeModel(answers)


def test_prompt_version_requires_placeholder():
    with pytest.raises(ValueError, match="must contain"):
        PromptVersion("qa", "v1", "no placeholder here")


def test_prompt_version_format_and_label():
    assert V2.format("What is 2+2?") == "Answer briefly: What is 2+2?"
    assert V2.label == "qa v2"
    assert V2.to_dict() == {"name": "qa", "version": "v2",
                            "template": "Answer briefly: {prompt}"}


def test_load_prompt_round_trip_and_bad_file(tmp_path):
    path = tmp_path / "p.json"
    path.write_text(json.dumps(V2.to_dict()), encoding="utf-8")
    assert load_prompt(path) == V2
    bad = tmp_path / "bad.json"
    bad.write_text('{"name": "qa"}', encoding="utf-8")
    with pytest.raises(ValueError, match="must be an object"):
        load_prompt(bad)


def test_prompted_model_wraps_prompt_and_names_itself():
    inner = FakeModel({"Answer briefly: hi": "hello"})
    wrapped = PromptedModel(inner, V2)
    assert wrapped.name == "fake+qa-v2"
    assert wrapped.complete("hi") == "hello"
    assert wrapped.calls == ["Answer briefly: hi"]
    assert inner.calls == ["Answer briefly: hi"]


def test_better_prompt_passes_with_positive_deltas(tmp_path):
    model = _model(
        {"What is 2+2?": "I don't know", "Capital of France?": "I don't know",
         "Name a primary color.": "I don't know"},
        {"What is 2+2?": "4", "Capital of France?": "Paris",
         "Name a primary color.": "red"})
    report = run_regression(model, _dataset(tmp_path), V1, V2)
    assert report.passed
    assert report.failures == []
    assert report.model == "fake"
    assert report.old_prompt == "qa v1"
    assert report.new_prompt == "qa v2"
    assert report.old_means["exact_match"] == 0.0
    assert report.new_means["exact_match"] == 1.0
    delta = next(d for d in report.deltas if d.name == "exact_match")
    assert delta.delta == 1.0
    assert report.regressed_cases == []


def test_worse_prompt_fails_and_names_the_metric_and_cases(tmp_path):
    model = _model(
        {"What is 2+2?": "4", "Capital of France?": "Paris",
         "Name a primary color.": "red"},
        {"What is 2+2?": "5", "Capital of France?": "Paris",
         "Name a primary color.": "blue"})
    report = run_regression(model, _dataset(tmp_path), V1, V2)
    assert not report.passed
    assert "exact_match" in report.failures
    assert [c.case_id for c in report.regressed_cases] == ["a", "c"]
    assert report.cases[1].regressed is False  # "b" unchanged
    assert report.cases[0].deltas["exact_match"] == -1.0


def test_tolerance_allows_a_small_drop(tmp_path):
    model = _model(
        {"What is 2+2?": "4", "Capital of France?": "Paris",
         "Name a primary color.": "red"},
        # "4!" still overlaps perfectly, so only exact_match drops.
        {"What is 2+2?": "4!", "Capital of France?": "Paris",
         "Name a primary color.": "red"})
    # One of three cases flips: exact_match drops by 1/3.
    strict = run_regression(model, _dataset(tmp_path), V1, V2)
    assert not strict.passed
    loose = run_regression(model, _dataset(tmp_path), V1, V2,
                           tolerances={"exact_match": 0.34})
    assert loose.passed
    # The mean is within tolerance, but the case itself still got worse.
    assert [c.case_id for c in loose.regressed_cases] == ["a"]


def test_tolerance_for_unknown_metric_raises(tmp_path):
    with pytest.raises(ValueError, match="unknown metric"):
        run_regression(FakeModel(), _dataset(tmp_path), V1, V2,
                       tolerances={"not_a_metric": 0.1})


def test_judge_metric_is_compared_when_a_judge_runs(tmp_path):
    model = _model(
        {"What is 2+2?": "4", "Capital of France?": "Paris",
         "Name a primary color.": "red"},
        {"What is 2+2?": "four", "Capital of France?": "Paris",
         "Name a primary color.": "red"})
    report = run_regression(model, _dataset(tmp_path), V1, V2,
                            judge=FakeJudge())
    assert "judge" in report.new_means
    # "four" vs "4" has no word overlap, so the judge drops from 1.0.
    assert report.new_means["judge"] < report.old_means["judge"]
    assert not report.passed


def test_compare_reports_from_saved_score_reports(tmp_path):
    dataset = _dataset(tmp_path)
    old = score_run(run_dataset(FakeModel({"What is 2+2?": "4"}), dataset))
    new = score_run(run_dataset(FakeModel({"What is 2+2?": "4",
                                           "Capital of France?": "Paris"}),
                                  dataset))
    report = compare_reports(old, new, "old", "new")
    assert report.passed
    assert report.old_prompt == "old"
    assert report.new_means["exact_match"] == 2 / 3


def test_regression_report_save_and_load_round_trip(tmp_path):
    model = _model({"What is 2+2?": "4"}, {"What is 2+2?": "4"})
    report = run_regression(model, _dataset(tmp_path), V1, V2)
    path = tmp_path / "regression.json"
    report.save(path)
    loaded = RegressionReport.load(path)
    assert loaded == report
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["passed"] is True
    assert data["failures"] == []
    assert data["old_means"]["exact_match"] == 1 / 3


def _cli(tmp_path, old_answers, new_answers, extra=None):
    dataset = tmp_path / "data.jsonl"
    dataset.write_text(
        '{"id": "a", "prompt": "What is 2+2?", "expected": "4"}\n'
        '{"id": "b", "prompt": "Capital of France?", "expected": "Paris"}\n',
        encoding="utf-8")
    old_path = tmp_path / "old.json"
    old_path.write_text(json.dumps(V1.to_dict()), encoding="utf-8")
    new_path = tmp_path / "new.json"
    new_path.write_text(json.dumps(V2.to_dict()), encoding="utf-8")
    answers = tmp_path / "answers.json"
    # --answers maps the exact text the model sees, so old answers are
    # keyed on the v1 wrapping and new answers on the v2 wrapping.
    wrapped = {V1.format(p): a for p, a in old_answers.items()}
    wrapped.update({V2.format(p): a for p, a in new_answers.items()})
    answers.write_text(json.dumps(wrapped), encoding="utf-8")
    out = tmp_path / "regression.json"
    proc = subprocess.run(
        [sys.executable, "-m", "llmeval", "regress", str(dataset),
         "--old", str(old_path), "--new", str(new_path),
         "--answers", str(answers), "--out", str(out)] + (extra or []),
        capture_output=True, text=True, cwd=".")
    return proc, out


def test_cli_regress_passes_and_exits_zero(tmp_path):
    proc, out = _cli(tmp_path,
                     {"What is 2+2?": "I don't know",
                      "Capital of France?": "I don't know"},
                     {"What is 2+2?": "4", "Capital of France?": "Paris"})
    assert proc.returncode == 0, proc.stderr
    assert "PASS" in proc.stdout
    assert "exact_match: 0.00 -> 1.00" in proc.stdout
    assert RegressionReport.load(out).passed


def test_cli_regress_fails_and_exits_one(tmp_path):
    proc, out = _cli(tmp_path,
                     {"What is 2+2?": "4", "Capital of France?": "Paris"},
                     {"What is 2+2?": "5", "Capital of France?": "London"})
    assert proc.returncode == 1, proc.stdout
    assert "FAIL" in proc.stdout
    assert "dropped: exact_match" in proc.stdout
    assert not RegressionReport.load(out).passed


def test_cli_regress_tolerance_turns_a_fail_into_a_pass(tmp_path):
    proc, out = _cli(tmp_path,
                     {"What is 2+2?": "4", "Capital of France?": "Paris"},
                     {"What is 2+2?": "4!", "Capital of France?": "Paris"},
                     extra=["--tolerance", "exact_match=0.6"])
    assert proc.returncode == 0, proc.stdout
    assert "PASS" in proc.stdout
