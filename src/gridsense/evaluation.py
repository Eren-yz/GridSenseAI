"""Held-out test evaluation: metrics, importance, residuals, boundary, agreement."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    median_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)

from .config import BOUNDARY_BAND, MODEL_METADATA_PATH, POSITIVE_CLASS, RANDOM_STATE

CLASSIFICATION_METRIC_KEYS = (
    "accuracy",
    "balanced_accuracy",
    "macro_f1",
    "stable_precision",
    "stable_recall",
    "stable_f1",
    "unstable_precision",
    "unstable_recall",
    "unstable_f1",
    "roc_auc",
    "average_precision",
    "predicted_unstable_rate",
)
CONFUSION_KEYS = ("true_negative", "false_positive", "false_negative", "true_positive")
REGRESSION_METRIC_KEYS = (
    "mae",
    "rmse",
    "r2",
    "median_absolute_error",
    "max_absolute_error",
    "mean_residual",
    "std_residual",
)


def load_model_metadata(path: Path | str = MODEL_METADATA_PATH) -> dict:
    """Read the Stage 1 model metadata that defines the eight saved pipelines."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def classification_metrics(pipeline, X: pd.DataFrame, y_true: np.ndarray) -> dict:
    """Return overall, per-class, ranking, and confusion-count test metrics.

    Unstable (encoded 1) remains the positive class, matching Stage 1.
    """
    labels = np.asarray(y_true, dtype=int)
    predictions = np.asarray(pipeline.predict(X), dtype=int)
    probabilities = np.asarray(pipeline.predict_proba(X), dtype=float)[:, 1]
    if set(np.unique(labels)) != {0, 1}:
        raise ValueError("Test labels must contain both classes.")

    matrix = confusion_matrix(labels, predictions, labels=[0, 1])
    metrics = {
        "accuracy": float(accuracy_score(labels, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, predictions)),
        "macro_f1": float(f1_score(labels, predictions, average="macro")),
        "stable_precision": float(
            precision_score(labels, predictions, pos_label=0, zero_division=0)
        ),
        "stable_recall": float(
            recall_score(labels, predictions, pos_label=0, zero_division=0)
        ),
        "stable_f1": float(f1_score(labels, predictions, pos_label=0, zero_division=0)),
        "unstable_precision": float(
            precision_score(labels, predictions, pos_label=POSITIVE_CLASS, zero_division=0)
        ),
        "unstable_recall": float(
            recall_score(labels, predictions, pos_label=POSITIVE_CLASS, zero_division=0)
        ),
        "unstable_f1": float(
            f1_score(labels, predictions, pos_label=POSITIVE_CLASS, zero_division=0)
        ),
        "roc_auc": float(roc_auc_score(labels, probabilities)),
        "average_precision": float(average_precision_score(labels, probabilities)),
        "predicted_unstable_rate": float(predictions.mean()),
    }
    metrics.update(
        {
            "true_negative": int(matrix[0, 0]),
            "false_positive": int(matrix[0, 1]),
            "false_negative": int(matrix[1, 0]),
            "true_positive": int(matrix[1, 1]),
        }
    )
    return metrics


def regression_metrics(pipeline, X: pd.DataFrame, y_true: np.ndarray) -> dict:
    """Return error, fit, bias, and spread metrics for one regressor."""
    labels = np.asarray(y_true, dtype=float)
    predictions = np.asarray(pipeline.predict(X), dtype=float)
    residuals = labels - predictions
    return {
        "mae": float(mean_absolute_error(labels, predictions)),
        "rmse": float(np.sqrt(mean_squared_error(labels, predictions))),
        "r2": float(r2_score(labels, predictions)),
        "median_absolute_error": float(median_absolute_error(labels, predictions)),
        "max_absolute_error": float(np.abs(residuals).max()),
        "mean_residual": float(residuals.mean()),
        "std_residual": float(residuals.std(ddof=1)),
    }


def boundary_mask(stab_values: np.ndarray | pd.Series, band: float = BOUNDARY_BAND) -> np.ndarray:
    """Flag records whose |stab| lies inside the documented boundary band."""
    if band <= 0:
        raise ValueError("Boundary band must be positive.")
    return np.abs(np.asarray(stab_values, dtype=float)) <= band


def classification_boundary_summary(
    stab_values: np.ndarray | pd.Series,
    y_true: np.ndarray,
    predictions: np.ndarray,
    *,
    band: float = BOUNDARY_BAND,
) -> dict:
    """Compare classification error rates inside and outside the boundary band."""
    inside = boundary_mask(stab_values, band)
    labels = np.asarray(y_true, dtype=int)
    predicted = np.asarray(predictions, dtype=int)
    errors = (labels != predicted).astype(int)
    n_inside = int(inside.sum())
    n_outside = int(len(inside) - n_inside)
    errors_inside = int(errors[inside].sum())
    errors_outside = int(errors[~inside].sum())
    rate_inside = errors_inside / n_inside if n_inside else float("nan")
    rate_outside = errors_outside / n_outside if n_outside else float("nan")
    return {
        "band": float(band),
        "n_boundary": n_inside,
        "n_non_boundary": n_outside,
        "boundary_errors": errors_inside,
        "non_boundary_errors": errors_outside,
        "boundary_error_rate": rate_inside,
        "non_boundary_error_rate": rate_outside,
        "error_rate_ratio": (
            float(rate_inside / rate_outside)
            if np.isfinite(rate_outside) and rate_outside > 0
            else float("nan")
        ),
    }


def regression_boundary_summary(
    stab_values: np.ndarray | pd.Series,
    y_true: np.ndarray,
    predictions: np.ndarray,
    *,
    band: float = BOUNDARY_BAND,
) -> dict:
    """Compare regression absolute error inside and outside the boundary band."""
    inside = boundary_mask(stab_values, band)
    labels = np.asarray(y_true, dtype=float)
    predicted = np.asarray(predictions, dtype=float)
    absolute = np.abs(labels - predicted)
    n_inside = int(inside.sum())
    n_outside = int(len(inside) - n_inside)
    mae_inside = float(absolute[inside].mean()) if n_inside else float("nan")
    mae_outside = float(absolute[~inside].mean()) if n_outside else float("nan")
    return {
        "band": float(band),
        "n_boundary": n_inside,
        "n_non_boundary": n_outside,
        "boundary_mae": mae_inside,
        "non_boundary_mae": mae_outside,
        "mae_ratio": (
            float(mae_inside / mae_outside)
            if np.isfinite(mae_outside) and mae_outside > 0
            else float("nan")
        ),
    }


def agreement_table(
    classifier_predictions: dict[str, np.ndarray],
    regressor_predictions: dict[str, np.ndarray],
) -> pd.DataFrame:
    """Measure classifier labels against the sign rule of regressed stab.

    A regressor predicts instability when its predicted continuous target is
    positive, which mirrors the documented dataset label rule.
    """
    rows = []
    for classifier, labels in classifier_predictions.items():
        labels = np.asarray(labels, dtype=int)
        for regressor, continuous in regressor_predictions.items():
            implied = (np.asarray(continuous, dtype=float) > 0).astype(int)
            if labels.shape != implied.shape:
                raise ValueError("Prediction arrays must share their length.")
            agree = int((labels == implied).sum())
            rows.append(
                {
                    "classifier": classifier,
                    "regressor": regressor,
                    "n_records": int(len(labels)),
                    "n_agree": agree,
                    "n_disagree": int(len(labels) - agree),
                    "agreement_rate": float(agree / len(labels)),
                }
            )
    return pd.DataFrame(rows)


def native_feature_importance(pipeline, feature_names: list[str]) -> pd.Series | None:
    """Return impurity importance or absolute linear coefficients when available."""
    estimator = pipeline.named_steps["model"]
    if hasattr(estimator, "feature_importances_"):
        values = np.asarray(estimator.feature_importances_, dtype=float)
        method = "impurity"
    elif hasattr(estimator, "coef_"):
        coefficients = np.asarray(estimator.coef_, dtype=float)
        if coefficients.ndim == 1:
            values = np.abs(coefficients)
        else:
            values = np.abs(coefficients).sum(axis=0)
        method = "absolute_coefficient"
    else:
        return None
    if len(values) != len(feature_names):
        raise ValueError("Importance length does not match the feature schema.")
    series = pd.Series(values, index=list(feature_names), name=method)
    total = float(series.sum())
    if method == "impurity" and total > 0:
        series = series / total
    return series


def permutation_importance_table(
    pipeline,
    X: pd.DataFrame,
    y: np.ndarray,
    *,
    task: str,
    model_name: str,
    n_repeats: int = 10,
    random_state: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Return model-agnostic permutation importance measured on test records.

    The held-out set is used for interpretation only; nothing is selected,
    tuned, or refitted from these values.
    """
    scoring = "f1_macro" if task == "classification" else "neg_root_mean_squared_error"
    result = permutation_importance(
        pipeline,
        X,
        y,
        scoring=scoring,
        n_repeats=n_repeats,
        random_state=random_state,
        n_jobs=1,
    )
    return pd.DataFrame(
        {
            "task": task,
            "model": model_name,
            "feature": list(X.columns),
            "importance_mean": result.importances_mean.astype(float),
            "importance_std": result.importances_std.astype(float),
        }
    )


def residual_summary(
    stab_values: np.ndarray | pd.Series,
    y_true: np.ndarray,
    predictions: np.ndarray,
) -> dict:
    """Summarize signed residuals and their distribution across the test set."""
    labels = np.asarray(y_true, dtype=float)
    predicted = np.asarray(predictions, dtype=float)
    residuals = labels - predicted
    summary = {
        "mae": float(np.abs(residuals).mean()),
        "rmse": float(np.sqrt(np.mean(residuals**2))),
        "bias": float(residuals.mean()),
        "std": float(residuals.std(ddof=1)),
        "min": float(residuals.min()),
        "max": float(residuals.max()),
        "share_abs_over_005": float((np.abs(residuals) > 0.05).mean()),
        "share_abs_over_010": float((np.abs(residuals) > 0.10).mean()),
    }
    for quantile in (0.05, 0.25, 0.5, 0.75, 0.95):
        summary[f"quantile_{quantile:.2f}".replace(".", "")] = float(
            np.quantile(residuals, quantile)
        )
    inside = boundary_mask(stab_values)
    summary["boundary_share"] = float(inside.mean())
    return summary


__all__ = [
    "CLASSIFICATION_METRIC_KEYS",
    "CONFUSION_KEYS",
    "REGRESSION_METRIC_KEYS",
    "agreement_table",
    "boundary_mask",
    "classification_boundary_summary",
    "classification_metrics",
    "load_model_metadata",
    "native_feature_importance",
    "permutation_importance_table",
    "regression_boundary_summary",
    "regression_metrics",
    "residual_summary",
]
