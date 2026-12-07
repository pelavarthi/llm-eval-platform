"""Tests for judge calibration: agreement, kappa, MAE, confusion,
threshold sweep, label loading, and the calibrate command."""

import json
import subprocess
import sys

import pytest

from llmeval import (CalibrationReport, FakeJudge, FakeModel, calibrate,
                     load_dataset, load_labels, run_dataset, score_run)

_DATASET = (
    '{"id": "a", "prompt": "What is 2+2?", "expected": "4", '
    '"tags": ["arithmetic"]}\n'
    '{"id": "b", "prompt": "What is 3+3?", "expected": "6", '
    '"tags": ["arithmetic"]}\n'
    '{"id": "c", "prompt": "If x + 5 = 12, what is x?", "expected": "7", '
    '"tags": ["algebra"]}\n'
)

_ANSWERS = {"What is 2+2?": "4", "What is 3+3?": "6",
            "If x + 5 = 12, what is x?": "9"}


def _report(tmp_path):
    path = tmp_path / "data.jsonl"
    path.write_text(_DATASET, encoding="utf-8")
    dataset = load_dataset(path)
    return score_run(run_dataset(FakeModel(_ANSWERS, name="model-a"), dataset),
                     judge=FakeJudge())


def _labels_file(tmp_path, rows):
    path = tmp_path / "labels.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n",
                    encoding="utf-8")
    return path


class _FixedJudge:
    """A judge that returns a preset score per case id, via the prompt."""

    def __init__(self, scores):
        self._scores = scores

    @property
    def name(self):
        return "fixed-judge"

    def judge(self, prompt, expected, output):
        from llmeval import JudgeVerdict
        return JudgeVerdict(score=self._scores[prompt], reason="fixed")


def _report_with_scores(tmp_path, scores):
    path = tmp_path / "data.jsonl"
    path.write_text(_DATASET, encoding="utf-8")
    dataset = load_dataset(path)
    return score_run(run_dataset(FakeModel(_ANSWERS, name="model-a"), dataset),
                     judge=_FixedJudge(scores))


def test_calibrate_perfect_agreement(tmp_path):
    report = _report(tmp_path)
    labels = load_labels(_labels_file(tmp_path, [
        {"case_id": "a", "label": 1.0},
        {"case_id": "b", "label": 1.0},
        {"case_id": "c", "label": 0.0},
    ]))
    result = calibrate(report, labels)
    # Judge: a=1.0, b=1.0, c=f1("9" vs "7")=0.0 — matches the humans exactly.
    assert result.agreement == 1.0
    assert result.kappa == 1.0
    assert result.mean_abs_error == 0.0
    assert result.confusion == {"tp": 2, "fp": 0, "tn": 1, "fn": 0}
    assert result.best_threshold == 0.5
    assert result.best_agreement == 1.0
    assert [c.case_id for c in result.cases] == ["a", "b", "c"]
    assert all(c.agree for c in result.cases)


def test_calibrate_partial_agreement_and_kappa(tmp_path):
    report = _report(tmp_path)
    labels = load_labels(_labels_file(tmp_path, [
        {"case_id": "a", "label": 1.0},
        {"case_id": "b", "label": 0.0},  # human disagrees with the judge here
        {"case_id": "c", "label": 0.0},
    ]))
    result = calibrate(report, labels)
    assert result.agreement == pytest.approx(2 / 3)
    assert result.confusion == {"tp": 1, "fp": 1, "tn": 1, "fn": 0}
    # Observed 2/3, chance 4/9 -> kappa (2/3 - 4/9) / (1 - 4/9) = 0.4.
    assert result.kappa == pytest.approx(0.4)
    assert result.mean_abs_error == pytest.approx(1 / 3)
    assert result.cases[1].agree is False


def test_calibrate_best_threshold_beats_default(tmp_path):
    # Judge scores 0.4 (human: right), 0.8 (human: right), 0.9 (human: wrong).
    # At 0.5 the judge is right on 1 of 3; at 0.4 it is right on 2 of 3,
    # and 0.4 wins the tie as the threshold closest to 0.5.
    report = _report_with_scores(tmp_path, {
        "What is 2+2?": 0.4, "What is 3+3?": 0.8,
        "If x + 5 = 12, what is x?": 0.9})
    labels = load_labels(_labels_file(tmp_path, [
        {"case_id": "a", "label": 1.0},
        {"case_id": "b", "label": 1.0},
        {"case_id": "c", "label": 0.0},
    ]))
    result = calibrate(report, labels)
    assert result.agreement == pytest.approx(1 / 3)
    assert result.best_threshold == pytest.approx(0.4)
    assert result.best_agreement == pytest.approx(2 / 3)


def test_calibrate_skips_cases_without_judge_or_label(tmp_path):
    report = _report(tmp_path)
    labels = load_labels(_labels_file(tmp_path, [
        {"case_id": "a", "label": 1.0},
        {"case_id": "missing", "label": 0.0},
    ]))
    result = calibrate(report, labels)
    assert len(result.cases) == 1
    assert result.cases[0].case_id == "a"


def test_calibrate_raises_with_nothing_to_compare(tmp_path):
    report = _report(tmp_path)
    with pytest.raises(ValueError, match="no cases"):
        calibrate(report, {})
    unscored = score_run(run_dataset(FakeModel(_ANSWERS),
                                     load_dataset(tmp_path / "data.jsonl")))
    labels = load_labels(_labels_file(tmp_path, [
        {"case_id": "a", "label": 1.0}]))
    with pytest.raises(ValueError, match="no cases"):
        calibrate(unscored, labels)


def test_load_labels_rejects_bad_rows(tmp_path):
    path = tmp_path / "labels.jsonl"
    path.write_text('{"case_id": "a", "label": 1.5}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="between 0 and 1"):
        load_labels(path)
    path.write_text('{"case_id": "a", "label": 1.0}\n'
                    '{"case_id": "a", "label": 0.0}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        load_labels(path)
    path.write_text('{"label": 1.0}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="case_id"):
        load_labels(path)
    path.write_text('not json\n', encoding="utf-8")
    with pytest.raises(ValueError, match="not valid JSON"):
        load_labels(path)


def test_calibration_save_and_load_round_trip(tmp_path):
    report = _report(tmp_path)
    labels = load_labels(_labels_file(tmp_path, [
        {"case_id": "a", "label": 1.0},
        {"case_id": "b", "label": 1.0},
        {"case_id": "c", "label": 0.0},
    ]))
    result = calibrate(report, labels)
    path = tmp_path / "runs" / "calibration.json"
    result.save(path)
    loaded = CalibrationReport.load(path)
    assert loaded == result
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["agreement"] == 1.0
    assert data["kappa"] == 1.0


def test_cli_calibrate_writes_report(tmp_path):
    report = _report(tmp_path)
    scores_path = tmp_path / "scores.json"
    report.save(scores_path)
    labels_path = _labels_file(tmp_path, [
        {"case_id": "a", "label": 1.0},
        {"case_id": "b", "label": 1.0},
        {"case_id": "c", "label": 0.0},
    ])
    out = tmp_path / "calibration.json"
    proc = subprocess.run(
        [sys.executable, "-m", "llmeval", "calibrate", str(scores_path),
         "--labels", str(labels_path), "--out", str(out)],
        capture_output=True, text=True, cwd=".")
    assert proc.returncode == 0, proc.stderr
    assert "agreement 1.00" in proc.stdout
    assert "kappa 1.00" in proc.stdout
    loaded = CalibrationReport.load(out)
    assert loaded.agreement == 1.0
