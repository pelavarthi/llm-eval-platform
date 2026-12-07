"""LLM eval platform: golden datasets, a runner, scorers, and reports."""

from .calibration import (CalibrationReport, CaseAgreement, HumanLabel,
                          calibrate, load_labels)
from .compare import (ComparisonReport, compare_reports, to_html,
                      to_markdown)
from .costs import (Budget, BudgetExceeded, CaseCost, CostSummary, Pricing,
                    estimate_tokens, summarize_cost)
from .dataset import Case, Dataset, DatasetError, load_dataset
from .model import FakeModel, Model
from .prompts import PromptVersion, PromptedModel, load_prompt
from .regression import (CaseDiff, MetricDelta, RegressionReport,
                         run_regression)
from .runner import CaseResult, RunResult, run_dataset
from .scorers import (CaseScore, FakeJudge, Judge, JudgeVerdict, ScoreReport,
                      exact_match, score_run, word_overlap)

__all__ = ["Budget", "BudgetExceeded", "CalibrationReport", "Case",
           "CaseAgreement", "CaseCost", "CaseDiff", "CaseResult", "CaseScore",
           "ComparisonReport", "CostSummary", "Dataset", "DatasetError",
           "FakeJudge", "FakeModel", "HumanLabel", "Judge", "JudgeVerdict",
           "MetricDelta", "Model", "Pricing", "PromptVersion",
           "PromptedModel", "RegressionReport", "RunResult", "ScoreReport",
           "calibrate", "compare_reports", "estimate_tokens", "exact_match",
           "load_dataset", "load_labels", "load_prompt", "run_dataset",
           "run_regression", "score_run", "summarize_cost", "to_html",
           "to_markdown", "word_overlap"]
