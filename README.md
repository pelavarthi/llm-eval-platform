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

## Prompt regression tests

A prompt version is a JSON file with a name, a version, and a template
containing `{prompt}` where the case prompt goes — see `prompts/qa-v1.json`
and `prompts/qa-v2.json`. Run the same dataset under two versions and the
gate fails if any metric drops:

```bash
python -m llmeval regress datasets/math.jsonl \
    --old prompts/qa-v1.json --new prompts/qa-v2.json \
    --answers answers.json --out runs/regression.json
```

`--answers` maps the exact text the model sees (the prompt after the
template is applied) to answers. `--tolerance metric=value` lets a named
metric drop by that much and still pass; without it, no metric may drop.
The command exits 1 when the gate fails, so it works as a CI check:

```python
from llmeval import FakeModel, PromptVersion, load_dataset, run_regression

old = PromptVersion("qa", "v1", "{prompt}")
new = PromptVersion("qa", "v2", "Answer briefly: {prompt}")
report = run_regression(FakeModel(answers), load_dataset("datasets/math.jsonl"), old, new)
print(report.passed)    # False if any metric dropped
print(report.failures)  # ["exact_match"] — the metrics that dropped
report.save("runs/regression.json")
```
