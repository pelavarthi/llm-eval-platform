"""LLM eval platform: golden datasets, a runner, scorers, and reports."""

from .dataset import Case, Dataset, DatasetError, load_dataset
from .model import FakeModel, Model
from .runner import CaseResult, RunResult, run_dataset

__all__ = ["Case", "CaseResult", "Dataset", "DatasetError", "FakeModel",
           "Model", "RunResult", "load_dataset", "run_dataset"]
