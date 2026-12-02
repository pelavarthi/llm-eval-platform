"""Command line: run a dataset through the fake model and save the results.

    python -m llmeval datasets/math.jsonl --out runs/math.json
    python -m llmeval datasets/math.jsonl --answers answers.json --out runs/math.json

``--answers`` is a JSON object mapping prompts to answers; without it the
fake model answers "I don't know" to everything.
"""

import argparse
import json
from pathlib import Path

from .dataset import load_dataset
from .model import FakeModel
from .runner import run_dataset


def main(argv=None):
    parser = argparse.ArgumentParser(prog="llmeval",
                                     description="Run a golden dataset through a model.")
    parser.add_argument("dataset", help="path to a JSONL dataset file")
    parser.add_argument("--answers", help="JSON file mapping prompts to answers")
    parser.add_argument("--out", required=True, help="where to write the run JSON")
    args = parser.parse_args(argv)

    answers = {}
    if args.answers:
        answers = json.loads(Path(args.answers).read_text(encoding="utf-8"))
    result = run_dataset(FakeModel(answers), load_dataset(args.dataset))
    result.save(args.out)
    print(f"ran {len(result.results)} cases in {result.total_seconds:.2f}s "
          f"({result.error_count} errors) -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
