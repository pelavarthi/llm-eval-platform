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

## Comparison + reports

Score two or more runs, then put them side by side. The comparison
table shows each metric's mean per run, marks the best run with ★, and
breaks the same means down per tag when you pass the dataset, so a
model that wins overall but loses on math still shows up:

```bash
python -m llmeval compare runs/a-scores.json runs/b-scores.json \
    --labels model-a model-b --dataset datasets/math.jsonl \
    --out runs/comparison.json --md runs/comparison.md \
    --html runs/comparison.html
```

```python
from llmeval import ComparisonReport, compare_reports, to_markdown

comparison = compare_reports([report_a, report_b], dataset=dataset)
print(comparison.best)    # {"exact_match": "model-a", ...}
print(comparison.tags["math"]["model-a"]["exact_match"])
Path("runs/comparison.md").write_text(to_markdown(comparison))
```

Reports must cover the same dataset, and labels must be unique — both
fail loudly instead of producing a misleading table.

## Judge calibration + cost/latency

A judge is only useful if it agrees with a human. Label a few cases
yourself (one `{"case_id": ..., "label": 0..1}` per line, 1 = the answer
was right) and calibrate:

```bash
python -m llmeval calibrate runs/scores.json --labels labels.jsonl \
    --out runs/calibration.json
```

The report gives raw agreement, Cohen's kappa (agreement beyond
chance), mean absolute error, and a confusion table — plus the
threshold where the judge agrees with humans most, so a generous judge
can be reined in by raising the bar instead of thrown out.

Every run also has a price. Tokens are estimated from word count
(~4 per 3 words), so the numbers are for comparing models and catching
a runaway bill, not an invoice:

```bash
python -m llmeval cost runs/math.json --price-in 0.005 \
    --price-out 0.015 --budget 1.00 --out runs/costs.json
```

The summary lists total and per-case cost plus mean, p50, p95, and max
latency. `--budget` (dollars) and `--max-seconds` cap a run — the
command exits 1 when over, so it works as a CI check:

```python
from llmeval import Budget, Pricing, summarize_cost

summary = summarize_cost(run_result, Pricing("gpt-4o", 0.005, 0.015))
Budget(max_cost=1.00, max_seconds=60.0).check(summary)
print(summary.total_cost, summary.p95_latency)
```
