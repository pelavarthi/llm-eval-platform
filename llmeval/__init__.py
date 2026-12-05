"""LLM eval platform: golden datasets, a runner, scorers, and reports."""

from .compare import (ComparisonReport, compare_reports, to_html,
                      to_markdown)
from .dataset import Case, Dataset, DatasetError, load_dataset
from .model import FakeModel, Model
from .prompts import PromptVersion, PromptedModel, load_prompt
from .regression import (CaseDiff, MetricDelta, RegressionReport,
                         run_regression)
from .runner import CaseResult, RunResult, run_dataset
from .scorers import (CaseScore, FakeJudge, Judge, JudgeVerdict, ScoreReport,
                      exact_match, score_run, word_overlap)

__all__ = ["Case", "CaseDiff", "CaseResult", "CaseScore", "ComparisonReport",
           "Dataset", "DatasetError", "FakeJudge", "FakeModel", "Judge",
           "JudgeVerdict", "MetricDelta", "Model", "PromptVersion",
           "PromptedModel", "RegressionReport", "RunResult", "ScoreReport",
           "compare_reports", "exact_match", "load_dataset", "load_prompt",
           "run_dataset", "run_regression", "score_run", "to_html",
           "to_markdown", "word_overlap"]
