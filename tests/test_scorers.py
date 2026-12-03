"""Tests for the scorers: exact match, word overlap, fake judge, reports."""

import json
import subprocess
import sys

from llmeval import (FakeJudge, FakeModel, RunResult, ScoreReport,
                     exact_match, load_dataset, run_dataset, score_run,
                     word_overlap)
from llmeval.runner import CaseResult


def _run(tmp_path, answers=None, error_on=None):
    path = tmp_path / "data.jsonl"
    path.write_text(
        '{"id": "a", "prompt": "What is 2+2?", "expected": "4"}\n'
        '{"id": "b", "prompt": "Capital of France?", "expected": "Paris"}\n'
        '{"id": "c", "prompt": "Name a primary color.", "expected": "red"}\n',
        encoding="utf-8")
    if error_on:
        class Flaky:
            name = "flaky"

            def complete(self, prompt):
                if prompt == error_on:
                    raise RuntimeError("boom")
                return (answers or {}).get(prompt, "I don't know")

        return run_dataset(Flaky(), load_dataset(path))
    return run_dataset(FakeModel(answers), load_dataset(path))


def test_exact_match_ignores_case_and_whitespace():
    assert exact_match("Paris", "Paris") == 1.0
    assert exact_match("  paris  ", "Paris") == 1.0
    assert exact_match("the  capital\nis Paris", "The capital is Paris") == 1.0
    assert exact_match("London", "Paris") == 0.0
    assert exact_match(None, "Paris") == 0.0


def test_word_overlap_perfect_and_partial():
    perfect = word_overlap("Paris is the capital", "Paris is the capital")
    assert perfect == {"precision": 1.0, "recall": 1.0, "f1": 1.0}
    partial = word_overlap("the capital is Paris, France", "Paris")
    assert partial["recall"] == 1.0
    assert partial["precision"] == 1 / 5
    assert 0 < partial["f1"] < 1
    assert word_overlap("London", "Paris") == {"precision": 0.0, "recall": 0.0, "f1": 0.0}
    assert word_overlap(None, "Paris") == {"precision": 0.0, "recall": 0.0, "f1": 0.0}
    assert word_overlap("", "Paris") == {"precision": 0.0, "recall": 0.0, "f1": 0.0}


def test_fake_judge_exact_and_contains():
    judge = FakeJudge()
    assert judge.judge("q", "Paris", "Paris").score == 1.0
    verdict = judge.judge("q", "Paris", "The capital is Paris")
    assert verdict.score == 0.8
    assert "contains" in verdict.reason
    assert judge.judge("q", "Paris", None) is None
    assert judge.name == "fake-judge"


def test_fake_judge_partial_overlap_scores_f1():
    judge = FakeJudge()
    verdict = judge.judge("q", "red blue", "red green")
    assert verdict.score == word_overlap("red green", "red blue")["f1"]
    assert "partial overlap" in verdict.reason


def test_score_run_per_case_scores_and_means(tmp_path):
    result = _run(tmp_path, {"What is 2+2?": "4", "Capital of France?": "Paris"})
    report = score_run(result, judge=FakeJudge())
    assert report.model == "fake"
    assert report.dataset == "data"
    assert report.judge == "fake-judge"
    assert [c.case_id for c in report.cases] == ["a", "b", "c"]
    assert report.cases[0].scores["exact_match"] == 1.0
    assert report.cases[0].judge_score == 1.0
    assert report.cases[2].scores["exact_match"] == 0.0
    assert report.cases[2].judge_score == 0.0  # "I don't know" vs "red"
    assert report.means["exact_match"] == 2 / 3
    assert report.means["judge"] == (1.0 + 1.0 + 0.0) / 3


def test_score_run_without_judge_has_no_judge_scores(tmp_path):
    report = score_run(_run(tmp_path))
    assert report.judge is None
    assert all(c.judge_score is None for c in report.cases)
    assert "judge" not in report.means
    assert report.means["exact_match"] == 0.0


def test_failed_case_scores_zero_and_has_no_judge_score(tmp_path):
    result = _run(tmp_path, {"What is 2+2?": "4"},
                  error_on="Capital of France?")
    report = score_run(result, judge=FakeJudge())
    failed = report.cases[1]
    assert failed.scores["exact_match"] == 0.0
    assert failed.scores["overlap_f1"] == 0.0
    assert failed.judge_score is None
    # Judge mean covers only the two cases it scored.
    assert report.means["judge"] == (1.0 + 0.0) / 2
    assert report.means["exact_match"] == 1 / 3


def test_score_report_save_and_load_round_trip(tmp_path):
    report = score_run(_run(tmp_path, {"What is 2+2?": "4"}), judge=FakeJudge())
    path = tmp_path / "scores" / "scores.json"
    report.save(path)
    loaded = ScoreReport.load(path)
    assert loaded == report
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["judge"] == "fake-judge"
    assert data["means"]["exact_match"] == 1 / 3
    assert data["cases"][0]["judge_reason"] == "exact match"


def test_score_run_from_saved_run_json(tmp_path):
    result = _run(tmp_path, {"What is 2+2?": "4"})
    run_path = tmp_path / "run.json"
    result.save(run_path)
    report = score_run(RunResult.load(run_path))
    assert len(report.cases) == 3
    assert report.cases[0].scores["exact_match"] == 1.0


def test_cli_score_out_writes_report(tmp_path):
    answers = tmp_path / "answers.json"
    answers.write_text(json.dumps({"What is 2+2?": "4"}), encoding="utf-8")
    dataset = tmp_path / "data.jsonl"
    dataset.write_text('{"id": "a", "prompt": "What is 2+2?", "expected": "4"}\n',
                       encoding="utf-8")
    out = tmp_path / "run.json"
    scores = tmp_path / "scores.json"
    proc = subprocess.run(
        [sys.executable, "-m", "llmeval", str(dataset),
         "--answers", str(answers), "--out", str(out),
         "--score-out", str(scores)],
        capture_output=True, text=True, cwd=".")
    assert proc.returncode == 0, proc.stderr
    assert "scored 1 cases" in proc.stdout
    assert "exact_match=1.00" in proc.stdout
    report = ScoreReport.load(scores)
    assert report.cases[0].judge_score == 1.0
