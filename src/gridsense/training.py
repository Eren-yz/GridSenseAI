"""Cross-validation execution, aggregation, and deterministic model selection."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import make_scorer, precision_score, recall_score
from sklearn.model_selection import cross_validate
from sklearn.pipeline import Pipeline

from .config import POSITIVE_CLASS

CLASSIFICATION_METRICS = (
    "accuracy",
    "balanced_accuracy",
    "macro_f1",
    "unstable_precision",
    "unstable_recall",
    "roc_auc",
    "average_precision",
)
REGRESSION_METRICS = ("mae", "rmse", "r2")


def classification_scorers() -> dict:
    """Return the classification metrics, with unstable as the positive class."""
    return {
        "accuracy": "accuracy",
        "balanced_accuracy": "balanced_accuracy",
        "macro_f1": "f1_macro",
        "unstable_precision": make_scorer(
            precision_score, pos_label=POSITIVE_CLASS, zero_division=0
        ),
        "unstable_recall": make_scorer(
            recall_score, pos_label=POSITIVE_CLASS, zero_division=0
        ),
        "roc_auc": "roc_auc",
        "average_precision": "average_precision",
    }


def run_classification_cv(
    pipeline: Pipeline,
    X: pd.DataFrame,
    y: pd.Series,
    folds: list[tuple[np.ndarray, np.ndarray]],
) -> pd.DataFrame:
    """Return one row per fold with test metrics, fit time, and score time."""
    raw = cross_validate(
        pipeline,
        X,
        y,
        cv=folds,
        scoring=classification_scorers(),
        return_train_score=False,
        error_score="raise",
        n_jobs=1,
    )
    rows = []
    for fold_index in range(len(folds)):
        row = {"fold": fold_index + 1}
        for metric in CLASSIFICATION_METRICS:
            row[metric] = float(raw[f"test_{metric}"][fold_index])
        row["fit_seconds"] = float(raw["fit_time"][fold_index])
        row["score_seconds"] = float(raw["score_time"][fold_index])
        rows.append(row)
    return pd.DataFrame(rows)


def run_regression_cv(
    pipeline: Pipeline,
    X: pd.DataFrame,
    y: pd.Series,
    folds: list[tuple[np.ndarray, np.ndarray]],
) -> pd.DataFrame:
    """Return one row per fold with MAE, RMSE, R2, fit time, and score time."""
    raw = cross_validate(
        pipeline,
        X,
        y,
        cv=folds,
        scoring={
            "mae": "neg_mean_absolute_error",
            "rmse": "neg_root_mean_squared_error",
            "r2": "r2",
        },
        return_train_score=False,
        error_score="raise",
        n_jobs=1,
    )
    rows = []
    for fold_index in range(len(folds)):
        rows.append(
            {
                "fold": fold_index + 1,
                "mae": float(-raw["test_mae"][fold_index]),
                "rmse": float(-raw["test_rmse"][fold_index]),
                "r2": float(raw["test_r2"][fold_index]),
                "fit_seconds": float(raw["fit_time"][fold_index]),
                "score_seconds": float(raw["score_time"][fold_index]),
            }
        )
    return pd.DataFrame(rows)


def summarize_cv(fold_frame: pd.DataFrame, metric_names: tuple[str, ...]) -> pd.DataFrame:
    """Aggregate fold metrics into means and sample standard deviations."""
    rows = []
    keys = ["model", "candidate_id", "params_json"]
    for (model, candidate_id, params_json), group in fold_frame.groupby(
        keys, sort=False
    ):
        row = {
            "model": model,
            "candidate_id": candidate_id,
            "params_json": params_json,
            "fold_count": int(len(group)),
        }
        for metric in metric_names:
            row[f"{metric}_mean"] = float(group[metric].mean())
            row[f"{metric}_std"] = float(group[metric].std(ddof=1))
        row["fit_seconds_mean"] = float(group["fit_seconds"].mean())
        row["fit_seconds_total"] = float(group["fit_seconds"].sum())
        row["score_seconds_mean"] = float(group["score_seconds"].mean())
        rows.append(row)
    return pd.DataFrame(rows)


def select_best_configuration(
    summary: pd.DataFrame, metric: str, *, maximize: bool = True
) -> pd.Series:
    """Select by mean metric, then lower fold variability, then candidate order."""
    ordered = summary.sort_values(
        by=[f"{metric}_mean", f"{metric}_std", "candidate_id"],
        ascending=[not maximize, True, True],
        kind="mergesort",
    )
    return ordered.iloc[0]


def format_params(params: dict) -> str:
    """Format selected hyperparameters compactly for reports."""
    if not params:
        return "defaults"
    return ", ".join(f"{key}={params[key]}" for key in sorted(params))


__all__ = [
    "CLASSIFICATION_METRICS",
    "REGRESSION_METRICS",
    "classification_scorers",
    "format_params",
    "run_classification_cv",
    "run_regression_cv",
    "select_best_configuration",
    "summarize_cv",
]
