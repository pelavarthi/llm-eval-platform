"""Tests for the golden dataset loader and its validation rules."""

import pytest

from llmeval import Case, DatasetError, load_dataset


def _write(tmp_path, text, name="data.jsonl"):
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return path


def test_loads_valid_dataset(tmp_path):
    path = _write(tmp_path, (
        '{"id": "a", "prompt": "What is 2+2?", "expected": "4", "tags": ["math"]}\n'
        '{"prompt": "Capital of France?", "expected": "Paris"}\n'
    ))
    dataset = load_dataset(path)
    assert dataset.name == "data"
    assert len(dataset) == 2
    assert dataset.cases[0] == Case(id="a", prompt="What is 2+2?",
                                    expected="4", tags=("math",))
    assert dataset.cases[1].id == "line-2"


def test_blank_lines_are_skipped(tmp_path):
    path = _write(tmp_path, '\n{"prompt": "p", "expected": "e"}\n\n')
    assert len(load_dataset(path)) == 1


def test_missing_prompt_is_rejected(tmp_path):
    path = _write(tmp_path, '{"expected": "Paris"}\n')
    with pytest.raises(DatasetError, match="prompt"):
        load_dataset(path)


def test_empty_expected_is_rejected(tmp_path):
    path = _write(tmp_path, '{"prompt": "p", "expected": "   "}\n')
    with pytest.raises(DatasetError, match="expected"):
        load_dataset(path)


def test_bad_json_reports_the_line(tmp_path):
    path = _write(tmp_path, '{"prompt": "p", "expected": "e"}\n{nope}\n')
    with pytest.raises(DatasetError, match=r":2:"):
        load_dataset(path)


def test_non_object_line_is_rejected(tmp_path):
    path = _write(tmp_path, '["not", "an", "object"]\n')
    with pytest.raises(DatasetError, match="JSON object"):
        load_dataset(path)


def test_unknown_field_is_rejected(tmp_path):
    path = _write(tmp_path, '{"prompt": "p", "expected": "e", "answer": "e"}\n')
    with pytest.raises(DatasetError, match="unknown field"):
        load_dataset(path)


def test_duplicate_id_is_rejected(tmp_path):
    path = _write(tmp_path, (
        '{"id": "a", "prompt": "p1", "expected": "e1"}\n'
        '{"id": "a", "prompt": "p2", "expected": "e2"}\n'
    ))
    with pytest.raises(DatasetError, match="duplicate id"):
        load_dataset(path)


def test_tags_must_be_strings(tmp_path):
    path = _write(tmp_path, '{"prompt": "p", "expected": "e", "tags": ["ok", 7]}\n')
    with pytest.raises(DatasetError, match="tags"):
        load_dataset(path)


def test_empty_file_is_rejected(tmp_path):
    path = _write(tmp_path, "\n\n")
    with pytest.raises(DatasetError, match="no cases"):
        load_dataset(path)


def test_filter_by_tag(tmp_path):
    path = _write(tmp_path, (
        '{"id": "a", "prompt": "p", "expected": "e", "tags": ["math"]}\n'
        '{"id": "b", "prompt": "p", "expected": "e", "tags": ["geo"]}\n'
    ))
    dataset = load_dataset(path)
    math_only = dataset.filter_by_tag("math")
    assert [c.id for c in math_only.cases] == ["a"]
    assert dataset.tags() == ["math", "geo"]


def test_shipped_datasets_load():
    general = load_dataset("datasets/general-knowledge.jsonl")
    assert len(general) == 8
    assert "geography" in general.tags()
    math = load_dataset("datasets/math.jsonl")
    assert len(math) == 6
    assert math.filter_by_tag("algebra").cases[0].id == "math-5"
