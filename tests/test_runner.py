"""Tests for the runner: model interface, timing, errors, JSON results."""

import json
import subprocess
import sys

import pytest

from llmeval import FakeModel, RunResult, load_dataset, run_dataset
from llmeval.runner import CaseResult


def _dataset(tmp_path, name="data.jsonl"):
    path = tmp_path / name
    path.write_text(
        '{"id": "a", "prompt": "What is 2+2?", "expected": "4"}\n'
        '{"id": "b", "prompt": "Capital of France?", "expected": "Paris"}\n',
        encoding="utf-8")
    return load_dataset(path)


def test_fake_model_answers_from_table():
    model = FakeModel({"What is 2+2?": "4"})
    assert model.complete("What is 2+2?") == "4"
    assert model.complete("anything else") == "I don't know"
    assert model.calls == ["What is 2+2?", "anything else"]


def test_fake_model_name_and_default():
    assert FakeModel().name == "fake"
    assert FakeModel(default="nope").complete("q") == "nope"
    assert FakeModel(name="echo").name == "echo"


def test_run_records_outputs_in_order(tmp_path):
    model = FakeModel({"What is 2+2?": "4", "Capital of France?": "Paris"})
    result = run_dataset(model, _dataset(tmp_path))
    assert result.model == "fake"
    assert result.dataset == "data"
    assert [r.case_id for r in result.results] == ["a", "b"]
    assert [r.output for r in result.results] == ["4", "Paris"]
    assert [r.expected for r in result.results] == ["4", "Paris"]
    assert result.error_count == 0


def test_run_times_each_case(tmp_path):
    result = run_dataset(FakeModel(), _dataset(tmp_path))
    assert all(r.latency_seconds >= 0 for r in result.results)
    assert result.total_seconds >= sum(r.latency_seconds for r in result.results)


def test_run_continues_after_a_failing_case(tmp_path):
    class Flaky:
        name = "flaky"

        def complete(self, prompt):
            if "France" in prompt:
                raise RuntimeError("boom")
            return "4"

    result = run_dataset(Flaky(), _dataset(tmp_path))
    assert result.results[0].output == "4"
    assert result.results[0].error is None
    assert result.results[1].output is None
    assert result.results[1].error == "RuntimeError: boom"
    assert result.error_count == 1


def test_save_and_load_round_trip(tmp_path):
    result = run_dataset(FakeModel({"What is 2+2?": "4"}), _dataset(tmp_path))
    path = tmp_path / "runs" / "run.json"
    result.save(path)
    loaded = RunResult.load(path)
    assert loaded == result
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["model"] == "fake"
    assert data["results"][0]["case_id"] == "a"


def test_from_dict_rebuilds_case_results():
    result = RunResult.from_dict({
        "model": "fake", "dataset": "data", "started_at": "2026-12-02T00:00:00+00:00",
        "results": [{"case_id": "a", "prompt": "p", "expected": "e",
                     "output": "o", "latency_seconds": 0.01, "error": None}],
    })
    assert isinstance(result.results[0], CaseResult)
    assert result.results[0].output == "o"


def test_shipped_dataset_runs_end_to_end(tmp_path):
    result = run_dataset(FakeModel(), load_dataset("datasets/math.jsonl"))
    assert len(result.results) == 6
    assert all(r.output == "I don't know" for r in result.results)


def test_cli_writes_run_json(tmp_path):
    out = tmp_path / "run.json"
    proc = subprocess.run(
        [sys.executable, "-m", "llmeval", "datasets/math.jsonl",
         "--out", str(out)],
        capture_output=True, text=True, cwd=".")
    assert proc.returncode == 0, proc.stderr
    assert "ran 6 cases" in proc.stdout
    assert RunResult.load(out).dataset == "math"


def test_cli_uses_answers_file(tmp_path):
    answers = tmp_path / "answers.json"
    answers.write_text(json.dumps({"What is 2+2?": "4"}), encoding="utf-8")
    dataset = tmp_path / "data.jsonl"
    dataset.write_text('{"id": "a", "prompt": "What is 2+2?", "expected": "4"}\n',
                       encoding="utf-8")
    out = tmp_path / "run.json"
    proc = subprocess.run(
        [sys.executable, "-m", "llmeval", str(dataset),
         "--answers", str(answers), "--out", str(out)],
        capture_output=True, text=True, cwd=".")
    assert proc.returncode == 0, proc.stderr
    assert RunResult.load(out).results[0].output == "4"
