"""Tests for the end-to-end demo: it passes on the real fixtures, and
it fails loudly when the model behind it is bad."""

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

_OUTPUTS = ["run.json", "run-sloppy.json", "scores.json",
            "scores-sloppy.json", "regression.json", "comparison.json",
            "comparison.md", "comparison.html", "calibration.json",
            "costs.json"]


def _run_demo(tmp_path, *extra):
    out = tmp_path / "demo-out"
    result = subprocess.run(
        [sys.executable, str(ROOT / "demo.py"), "--out", str(out), *extra],
        cwd=ROOT, capture_output=True, text=True)
    return result, out


def test_demo_passes_and_writes_every_output(tmp_path):
    result, out = _run_demo(tmp_path)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "all 7 checks passed" in result.stdout
    for name in _OUTPUTS:
        assert (out / name).exists(), f"missing {name}"
    comparison = json.loads((out / "comparison.json").read_text())
    assert comparison["labels"] == ["demo-good", "demo-sloppy"]
    assert comparison["best"]["exact_match"] == "demo-good"
    regression = json.loads((out / "regression.json").read_text())
    assert regression["passed"] is True
    calibration = json.loads((out / "calibration.json").read_text())
    assert calibration["agreement"] == 1.0
    costs = json.loads((out / "costs.json").read_text())
    assert costs["total_cost"] < 1.00


def test_demo_fails_when_the_model_is_bad(tmp_path):
    bad = tmp_path / "bad-answers.json"
    answers = json.loads((ROOT / "demo" / "answers.json").read_text())
    bad.write_text(json.dumps({key: "wrong" for key in answers}))
    result, out = _run_demo(tmp_path, "--answers", str(bad))
    assert result.returncode == 1
    assert "FAILED" in result.stdout
    assert "good model scores well" in result.stdout
    assert "judge agrees with humans" in result.stdout
