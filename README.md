# llm-eval-platform
LLM eval platform in Python: golden datasets, prompt regression tests, and an LLM judge that scores answers.

## Golden datasets

A dataset is a JSONL file in `datasets/`, one case per line:

```json
{"id": "capitals-1", "prompt": "What is the capital of France?", "expected": "Paris", "tags": ["geography", "factual"]}
```

`prompt` and `expected` are required. `id` and `tags` are optional. Load one with:

```python
from llmeval import load_dataset

dataset = load_dataset("datasets/general-knowledge.jsonl")
print(len(dataset))                    # 8
print(dataset.filter_by_tag("math"))   # only the math cases
```

Bad lines fail loudly: missing or empty fields, bad JSON, duplicate ids, and
unknown fields all raise `DatasetError` with the file and line number.

## Runner

Any model that can answer a prompt plugs in by implementing `complete`:

```python
from llmeval import FakeModel, run_dataset, load_dataset

model = FakeModel({"What is the capital of France?": "Paris"})
result = run_dataset(model, load_dataset("datasets/general-knowledge.jsonl"))
print(result.total_seconds)   # time for all 8 cases
print(result.error_count)     # 0 — a failing case is recorded, not fatal
result.save("runs/run.json")  # reload later with RunResult.load(...)
```

Or from the command line (the fake model answers "I don't know" unless you
pass `--answers`, a JSON file mapping prompts to answers):

```bash
python -m llmeval datasets/math.jsonl --out runs/math.json
```
