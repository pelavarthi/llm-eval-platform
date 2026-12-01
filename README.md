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
