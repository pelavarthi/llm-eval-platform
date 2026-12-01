"""Golden datasets: the prompts and expected answers evals run against.

A dataset is a JSONL file, one case per line:

    {"id": "capitals-1", "prompt": "What is the capital of France?",
     "expected": "Paris", "tags": ["geography", "factual"]}

``id`` and ``tags`` are optional; ``prompt`` and ``expected`` are required and
must be non-empty strings. Anything else in a line is rejected so a typo in a
field name fails loudly instead of silently changing the eval.
"""

import json
from dataclasses import dataclass, field
from pathlib import Path

_KNOWN_KEYS = {"id", "prompt", "expected", "tags"}


class DatasetError(ValueError):
    """Raised when a dataset file fails validation."""


@dataclass(frozen=True)
class Case:
    """One eval case: a prompt, the expected answer, and tags for slicing."""

    id: str
    prompt: str
    expected: str
    tags: tuple = ()


@dataclass
class Dataset:
    """A loaded golden dataset."""

    name: str
    cases: list = field(default_factory=list)

    def __len__(self):
        return len(self.cases)

    def filter_by_tag(self, tag):
        """A new dataset holding only the cases carrying this tag."""
        return Dataset(self.name, [c for c in self.cases if tag in c.tags])

    def tags(self):
        """Every tag used, in first-seen order."""
        seen = []
        for case in self.cases:
            for tag in case.tags:
                if tag not in seen:
                    seen.append(tag)
        return seen


def load_dataset(path, name=None):
    """Load and validate a JSONL dataset file."""
    path = Path(path)
    cases = []
    seen_ids = set()
    with open(path, encoding="utf-8") as f:
        for lineno, line in enumerate(f, start=1):
            if not line.strip():
                continue
            record = _parse_line(line, path, lineno)
            cases.append(_parse_case(record, path, lineno, seen_ids))
    if not cases:
        raise DatasetError(f"{path}: no cases found")
    return Dataset(name or path.stem, cases)


def _parse_line(line, path, lineno):
    try:
        record = json.loads(line)
    except json.JSONDecodeError as exc:
        raise DatasetError(f"{path}:{lineno}: not valid JSON ({exc.msg})") from exc
    if not isinstance(record, dict):
        raise DatasetError(f"{path}:{lineno}: each line must be a JSON object")
    return record


def _parse_case(record, path, lineno, seen_ids):
    location = f"{path}:{lineno}"
    unknown = sorted(set(record) - _KNOWN_KEYS)
    if unknown:
        raise DatasetError(f"{location}: unknown field(s): {', '.join(unknown)}")
    prompt = _required_text(record, "prompt", location)
    expected = _required_text(record, "expected", location)
    case_id = record.get("id") or f"line-{lineno}"
    if not isinstance(case_id, str):
        raise DatasetError(f"{location}: 'id' must be a string")
    if case_id in seen_ids:
        raise DatasetError(f"{location}: duplicate id '{case_id}'")
    seen_ids.add(case_id)
    tags = _parse_tags(record.get("tags", []), location)
    return Case(id=case_id, prompt=prompt, expected=expected, tags=tags)


def _required_text(record, key, location):
    value = record.get(key)
    if not isinstance(value, str) or not value.strip():
        raise DatasetError(f"{location}: '{key}' must be a non-empty string")
    return value


def _parse_tags(value, location):
    if not isinstance(value, list) or any(not isinstance(t, str) for t in value):
        raise DatasetError(f"{location}: 'tags' must be a list of strings")
    return tuple(value)
