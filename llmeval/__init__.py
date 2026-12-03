"""LLM eval platform: golden datasets, a runner, scorers, and reports."""

from .dataset import Case, Dataset, DatasetError, load_dataset
from .model import FakeModel, Model
from .runner import CaseResult, RunResult, run_dataset
from .scorers import (CaseScore, FakeJudge, Judge, JudgeVerdict, ScoreReport,
                      exact_match, score_run, word_overlap)

__all__ = ["Case", "CaseResult", "CaseScore", "Dataset", "DatasetError",
           "FakeJudge", "FakeModel", "Judge", "JudgeVerdict", "Model",
           "RunResult", "ScoreReport", "exact_match", "load_dataset",
           "run_dataset", "score_run", "word_overlap"]
