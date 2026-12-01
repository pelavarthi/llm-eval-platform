"""LLM eval platform: golden datasets, a runner, scorers, and reports."""

from .dataset import Case, Dataset, DatasetError, load_dataset

__all__ = ["Case", "Dataset", "DatasetError", "load_dataset"]
