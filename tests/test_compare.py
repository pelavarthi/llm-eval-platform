"""Tests for comparison + reports: side-by-side means, best per metric,
per-tag breakdowns, Markdown/HTML rendering, and the compare command."""

import json
import subprocess
import sys

import pytest

from llmeval import (ComparisonReport, FakeJudge, FakeModel, compare_reports,
                     load_dataset, run_dataset, score_run, to_html,
                     to_markdown)

_DATASET = (
    '{"id": "a", "prompt": "What is 2+2?", "expected": "4", '
    '"tags": ["arithmetic"]}\n'
    '{"id": "b", "prompt": "What is 3+3?", "expected": "6", '
    '"tags": ["arithmetic"]}\n'
    '{"id": "c", "prompt": "If x + 5 = 12, what is x?", "expected": "7", '
    '"tags": ["algebra"]}\n'
)

# Model A is right on arithmetic, wrong on algebra; model B is the reverse.
_ANSWERS_A = {"What is 2+2?": "4", "What is 3+3?": "6",
              "If x + 5 = 12, what is x?": "9"}
_ANSWERS_B = {"What is 2+2?": "5", "What is 3+3?": "7",
              "If x + 5 = 12, what is x?": "7"}


def _reports(tmp_path, judge=False):
    path = tmp_path / "data.jsonl"
    path.write_text(_DATASET, encoding="utf-8")
    dataset = load_dataset(path)
    judge_obj = FakeJudge() if judge else None
    a = score_run(run_dataset(FakeModel(_ANSWERS_A, name="model-a"), dataset),
                  judge=judge_obj)
    b = score_run(run_dataset(FakeModel(_ANSWERS_B, name="model-b"), dataset),
                  judge=judge_obj)
    return dataset, a, b


def test_compare_means_and_best(tmp_path):
    _, a, b = _reports(tmp_path)
    comparison = compare_reports([a, b])
    assert comparison.dataset == "data"
    assert comparison.labels == ["model-a", "model-b"]
    assert comparison.means["model-a"]["exact_match"] == 2 / 3
    assert comparison.means["model-b"]["exact_match"] == 1 / 3
    assert comparison.best["exact_match"] == "model-a"
    assert comparison.case_counts == {"model-a": 3, "model-b": 3}


def test_compare_with_labels(tmp_path):
    _, a, b = _reports(tmp_path)
    comparison = compare_reports([a, b], labels=["A", "B"])
    assert comparison.labels == ["A", "B"]
    assert comparison.best["exact_match"] == "A"


def test_compare_per_tag_breakdown(tmp_path):
    dataset, a, b = _reports(tmp_path)
    comparison = compare_reports([a, b], dataset=dataset)
    assert set(comparison.tags) == {"arithmetic", "algebra"}
    # Model A wins arithmetic 2/2, model B wins algebra 1/1.
    assert comparison.tags["arithmetic"]["model-a"]["exact_match"] == 1.0
    assert comparison.tags["arithmetic"]["model-b"]["exact_match"] == 0.0
    assert comparison.tags["algebra"]["model-a"]["exact_match"] == 0.0
    assert comparison.tags["algebra"]["model-b"]["exact_match"] == 1.0


def test_compare_without_dataset_has_no_tags(tmp_path):
    _, a, b = _reports(tmp_path)
    assert compare_reports([a, b]).tags == {}


def test_compare_with_judge_includes_judge_means(tmp_path):
    dataset, a, b = _reports(tmp_path, judge=True)
    comparison = compare_reports([a, b], dataset=dataset)
    assert comparison.means["model-a"]["judge"] == 2 / 3
    assert comparison.tags["algebra"]["model-b"]["judge"] == 1.0


def test_compare_rejects_one_report(tmp_path):
    _, a, _ = _reports(tmp_path)
    with pytest.raises(ValueError, match="at least two"):
        compare_reports([a])


def test_compare_rejects_different_datasets(tmp_path):
    _, a, b = _reports(tmp_path)
    other = tmp_path / "other.jsonl"
    other.write_text('{"id": "a", "prompt": "Q?", "expected": "A"}\n',
                     encoding="utf-8")
    c = score_run(run_dataset(FakeModel(name="model-c"),
                              load_dataset(other)))
    with pytest.raises(ValueError, match="different datasets"):
        compare_reports([a, c])


def test_compare_rejects_duplicate_labels(tmp_path):
    _, a, b = _reports(tmp_path)
    with pytest.raises(ValueError, match="unique"):
        compare_reports([a, b], labels=["same", "same"])


def test_compare_rejects_wrong_label_count(tmp_path):
    _, a, b = _reports(tmp_path)
    with pytest.raises(ValueError, match="labels for"):
        compare_reports([a, b], labels=["only-one"])


def test_comparison_save_and_load_round_trip(tmp_path):
    dataset, a, b = _reports(tmp_path)
    comparison = compare_reports([a, b], dataset=dataset)
    path = tmp_path / "runs" / "comparison.json"
    comparison.save(path)
    loaded = ComparisonReport.load(path)
    assert loaded == comparison
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["best"]["exact_match"] == "model-a"
    assert data["tags"]["algebra"]["model-b"]["exact_match"] == 1.0


def test_markdown_marks_best_and_lists_tags(tmp_path):
    dataset, a, b = _reports(tmp_path)
    text = to_markdown(compare_reports([a, b], dataset=dataset))
    assert "# Comparison — data" in text
    assert "| metric | model-a | model-b |" in text
    assert "0.67 ★" in text  # model-a exact_match, best
    assert "## Tag: algebra" in text
    assert "## Tag: arithmetic" in text


def test_html_has_tables_and_escapes_labels(tmp_path):
    dataset, a, b = _reports(tmp_path)
    comparison = compare_reports([a, b], labels=["A <b>", "B"], dataset=dataset)
    text = to_html(comparison)
    assert "<table>" in text
    assert "A &lt;b&gt;" in text
    assert "<b>" not in text
    assert "Tag: algebra" in text
    assert "0.67 ★" in text


def test_cli_compare_writes_json_md_and_html(tmp_path):
    dataset = tmp_path / "data.jsonl"
    dataset.write_text(_DATASET, encoding="utf-8")
    scores = []
    for name, answers in (("a", _ANSWERS_A), ("b", _ANSWERS_B)):
        answers_path = tmp_path / f"answers-{name}.json"
        answers_path.write_text(json.dumps(answers), encoding="utf-8")
        run_path = tmp_path / f"run-{name}.json"
        score_path = tmp_path / f"scores-{name}.json"
        proc = subprocess.run(
            [sys.executable, "-m", "llmeval", str(dataset),
             "--answers", str(answers_path), "--out", str(run_path),
             "--score-out", str(score_path)],
            capture_output=True, text=True, cwd=".")
        assert proc.returncode == 0, proc.stderr
        scores.append(score_path)
    out = tmp_path / "comparison.json"
    md = tmp_path / "comparison.md"
    html_path = tmp_path / "comparison.html"
    proc = subprocess.run(
        [sys.executable, "-m", "llmeval", "compare",
         str(scores[0]), str(scores[1]),
         "--labels", "model-a", "model-b",
         "--dataset", str(dataset),
         "--out", str(out), "--md", str(md), "--html", str(html_path)],
        capture_output=True, text=True, cwd=".")
    assert proc.returncode == 0, proc.stderr
    assert "compared 2 runs on data" in proc.stdout
    assert "best exact_match: model-a" in proc.stdout
    comparison = ComparisonReport.load(out)
    assert comparison.tags["arithmetic"]["model-a"]["exact_match"] == 1.0
    assert "## Tag: algebra" in md.read_text(encoding="utf-8")
    assert "<table>" in html_path.read_text(encoding="utf-8")
