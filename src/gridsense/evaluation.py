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

from .config import (
    BOUNDARY_BAND,
    FEATURE_COLUMNS,
    MODEL_METADATA_PATH,
    POSITIVE_CLASS,
    RANDOM_STATE,
)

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


CONSUMER_PERMUTATIONS = (
    (2, 3, 4),
    (2, 4, 3),
    (3, 2, 4),
    (3, 4, 2),
    (4, 2, 3),
    (4, 3, 2),
)
SIMULATION_INPUT_RANGES = {
    "tau1": (0.5, 10.0),
    "tau2": (0.5, 10.0),
    "tau3": (0.5, 10.0),
    "tau4": (0.5, 10.0),
    "p2": (-2.0, -0.5),
    "p3": (-2.0, -0.5),
    "p4": (-2.0, -0.5),
    "g1": (0.05, 1.0),
    "g2": (0.05, 1.0),
    "g3": (0.05, 1.0),
    "g4": (0.05, 1.0),
}


def classification_calibration_diagnostics(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    *,
    n_bins: int = 10,
) -> tuple[dict, pd.DataFrame]:
    """Return Brier/ECE summary and equal-width reliability bins (post-hoc)."""
    labels = np.asarray(y_true, dtype=int)
    proba = np.asarray(probabilities, dtype=float)
    if labels.shape != proba.shape:
        raise ValueError("Labels and probabilities must share their length.")
    if n_bins <= 0:
        raise ValueError("Number of calibration bins must be positive.")
    brier = float(np.mean((proba - labels) ** 2))
    base_rate = float(labels.mean())
    bins = np.clip(np.floor(proba * n_bins).astype(int), 0, n_bins - 1)
    ece = reliability = resolution = 0.0
    rows = []
    for index in range(n_bins):
        mask = bins == index
        count = int(mask.sum())
        lower = index / n_bins
        upper = (index + 1) / n_bins
        if count == 0:
            rows.append(
                {
                    "bin": index + 1,
                    "lower_bound": lower,
                    "upper_bound": upper,
                    "count": 0,
                    "mean_predicted_probability": float("nan"),
                    "observed_unstable_rate": float("nan"),
                    "absolute_gap": float("nan"),
                }
            )
            continue
        mean_predicted = float(proba[mask].mean())
        observed = float(labels[mask].mean())
        weight = count / len(labels)
        gap = abs(mean_predicted - observed)
        ece += weight * gap
        reliability += weight * (mean_predicted - observed) ** 2
        resolution += weight * (observed - base_rate) ** 2
        rows.append(
            {
                "bin": index + 1,
                "lower_bound": lower,
                "upper_bound": upper,
                "count": count,
                "mean_predicted_probability": mean_predicted,
                "observed_unstable_rate": observed,
                "absolute_gap": gap,
            }
        )
    summary = {
        "brier_score": brier,
        "brier_reliability": float(reliability),
        "brier_resolution": float(resolution),
        "brier_uncertainty": float(base_rate * (1.0 - base_rate)),
        "ece_10bin": float(ece),
        "mean_predicted_probability": float(proba.mean()),
    }
    return summary, pd.DataFrame(rows)


def _bootstrap_intervals(
    metrics: dict[str, float],
    sampler,
    *,
    model_name: str,
    display_name: str,
    task: str,
    n_resamples: int,
    random_state: int,
) -> list[dict]:
    """Percentile bootstrap intervals for a fixed set of test-set metrics."""
    if n_resamples <= 0:
        raise ValueError("Number of bootstrap resamples must be positive.")
    generator = np.random.default_rng(random_state)
    samples = {name: [] for name in metrics}
    for _ in range(n_resamples):
        estimates = sampler(generator)
        if estimates is None:
            continue
        for name, value in estimates.items():
            if np.isfinite(value):
                samples[name].append(float(value))
    rows = []
    for name, estimate in metrics.items():
        values = np.asarray(samples[name], dtype=float)
        low = float(np.percentile(values, 2.5)) if values.size else float("nan")
        high = float(np.percentile(values, 97.5)) if values.size else float("nan")
        rows.append(
            {
                "task": task,
                "model": model_name,
                "display_name": display_name,
                "metric": name,
                "estimate": float(estimate),
                "ci_low": low,
                "ci_high": high,
            }
        )
    return rows


def classification_confidence_intervals(
    y_true: np.ndarray,
    predictions: np.ndarray,
    probabilities: np.ndarray,
    *,
    model_name: str,
    display_name: str,
    n_resamples: int = 1000,
    random_state: int = RANDOM_STATE,
) -> list[dict]:
    """Bootstrap 95% intervals for frozen classification scores (post-hoc)."""
    labels = np.asarray(y_true, dtype=int)
    predicted = np.asarray(predictions, dtype=int)
    proba = np.asarray(probabilities, dtype=float)
    metrics = {
        "accuracy": float(accuracy_score(labels, predicted)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, predicted)),
        "macro_f1": float(f1_score(labels, predicted, average="macro")),
        "roc_auc": float(roc_auc_score(labels, proba)),
        "average_precision": float(average_precision_score(labels, proba)),
        "brier_score": float(np.mean((proba - labels) ** 2)),
    }

    def sampler(generator) -> dict[str, float] | None:
        indices = generator.integers(0, len(labels), len(labels))
        sample_labels = labels[indices]
        if sample_labels.min() == sample_labels.max():
            return None
        sample_pred = predicted[indices]
        sample_proba = proba[indices]
        return {
            "accuracy": float(accuracy_score(sample_labels, sample_pred)),
            "balanced_accuracy": float(
                balanced_accuracy_score(sample_labels, sample_pred)
            ),
            "macro_f1": float(f1_score(sample_labels, sample_pred, average="macro")),
            "roc_auc": float(roc_auc_score(sample_labels, sample_proba)),
            "average_precision": float(
                average_precision_score(sample_labels, sample_proba)
            ),
            "brier_score": float(np.mean((sample_proba - sample_labels) ** 2)),
        }

    return _bootstrap_intervals(
        metrics,
        sampler,
        model_name=model_name,
        display_name=display_name,
        task="classification",
        n_resamples=n_resamples,
        random_state=random_state,
    )


def regression_confidence_intervals(
    y_true: np.ndarray,
    predictions: np.ndarray,
    *,
    model_name: str,
    display_name: str,
    n_resamples: int = 1000,
    random_state: int = RANDOM_STATE,
) -> list[dict]:
    """Bootstrap 95% intervals for frozen regression predictions (post-hoc)."""
    labels = np.asarray(y_true, dtype=float)
    predicted = np.asarray(predictions, dtype=float)
    metrics = {
        "mae": float(mean_absolute_error(labels, predicted)),
        "rmse": float(np.sqrt(mean_squared_error(labels, predicted))),
        "r2": float(r2_score(labels, predicted)),
    }

    def sampler(generator) -> dict[str, float]:
        indices = generator.integers(0, len(labels), len(labels))
        sample_labels = labels[indices]
        sample_pred = predicted[indices]
        return {
            "mae": float(mean_absolute_error(sample_labels, sample_pred)),
            "rmse": float(
                np.sqrt(mean_squared_error(sample_labels, sample_pred))
            ),
            "r2": float(r2_score(sample_labels, sample_pred)),
        }

    return _bootstrap_intervals(
        metrics,
        sampler,
        model_name=model_name,
        display_name=display_name,
        task="regression",
        n_resamples=n_resamples,
        random_state=random_state,
    )


def disagreement_performance_table(
    classifier_predictions: dict[str, np.ndarray],
    regressor_predictions: dict[str, np.ndarray],
    y_true: np.ndarray,
) -> pd.DataFrame:
    """Measure both models' accuracy where the classifier and regressor disagree."""
    labels_true = np.asarray(y_true, dtype=int)
    rows = []
    for classifier, labels in classifier_predictions.items():
        labels = np.asarray(labels, dtype=int)
        for regressor, continuous in regressor_predictions.items():
            implied = (np.asarray(continuous, dtype=float) > 0).astype(int)
            if labels.shape != implied.shape or labels.shape != labels_true.shape:
                raise ValueError("Prediction arrays must share their length.")
            disagrees = labels != implied
            n_disagree = int(disagrees.sum())
            agrees = ~disagrees
            classifier_correct = int((labels[disagrees] == labels_true[disagrees]).sum())
            regressor_correct = int((implied[disagrees] == labels_true[disagrees]).sum())
            rows.append(
                {
                    "classifier": classifier,
                    "regressor": regressor,
                    "n_disagree": n_disagree,
                    "n_agree": int(agrees.sum()),
                    "classifier_correct_on_disagreements": classifier_correct,
                    "regressor_correct_on_disagreements": regressor_correct,
                    "classifier_accuracy_on_disagreements": (
                        classifier_correct / n_disagree if n_disagree else float("nan")
                    ),
                    "regressor_accuracy_on_disagreements": (
                        regressor_correct / n_disagree if n_disagree else float("nan")
                    ),
                    "agreement_accuracy": float(
                        (labels[agrees] == labels_true[agrees]).mean()
                    )
                    if agrees.any()
                    else float("nan"),
                }
            )
    return pd.DataFrame(rows)


def conditional_residual_summary(
    y_true: np.ndarray,
    predictions: np.ndarray,
    *,
    n_groups: int = 5,
) -> dict:
    """Residual statistics conditional on the frozen prediction (post-hoc)."""
    labels = np.asarray(y_true, dtype=float)
    predicted = np.asarray(predictions, dtype=float)
    if labels.shape != predicted.shape:
        raise ValueError("Labels and predictions must share their length.")
    if n_groups <= 0:
        raise ValueError("Number of prediction groups must be positive.")
    residuals = labels - predicted
    result: dict[str, float] = {
        "bias": float(residuals.mean()),
        "residual_std": float(residuals.std(ddof=1)),
        "residual_prediction_correlation": float("nan"),
        "residual_on_prediction_slope": float("nan"),
    }
    if np.std(predicted) > 0:
        result["residual_prediction_correlation"] = float(
            np.corrcoef(residuals, predicted)[0, 1]
        )
        result["residual_on_prediction_slope"] = float(
            np.polyfit(predicted, residuals, 1)[0]
        )
    negative = predicted < 0
    result["mean_residual_pred_negative"] = (
        float(residuals[negative].mean()) if negative.any() else float("nan")
    )
    result["mean_residual_pred_nonnegative"] = (
        float(residuals[~negative].mean()) if (~negative).any() else float("nan")
    )
    groups = (
        np.zeros(len(labels), dtype=int)
        if np.ptp(predicted) > 0
        else np.full(len(labels), -1, dtype=int)
    )
    if np.ptp(predicted) > 0:
        order = np.argsort(predicted, kind="mergesort")
        groups[order] = (np.arange(len(labels)) * n_groups) // len(labels)
    for index in range(n_groups):
        mask = groups == index
        label = index + 1
        result[f"mean_residual_q{label}"] = (
            float(residuals[mask].mean()) if mask.any() else float("nan")
        )
        result[f"mae_q{label}"] = (
            float(np.abs(residuals[mask]).mean()) if mask.any() else float("nan")
        )
        result[f"count_q{label}"] = int(mask.sum())
    return result


def regression_error_location(
    stab_values: np.ndarray | pd.Series,
    y_true: np.ndarray,
    predictions: np.ndarray,
    *,
    band: float = BOUNDARY_BAND,
    top_fraction: float = 0.10,
) -> dict:
    """Describe whether the largest regression errors concentrate near zero."""
    stab = np.asarray(stab_values, dtype=float)
    labels = np.asarray(y_true, dtype=float)
    predicted = np.asarray(predictions, dtype=float)
    if not (stab.shape == labels.shape == predicted.shape):
        raise ValueError("All arrays must share their length.")
    if not 0 < top_fraction <= 1:
        raise ValueError("Top fraction must lie in (0, 1].")
    absolute_errors = np.abs(labels - predicted)
    inside = boundary_mask(stab, band)
    top_count = max(1, int(round(top_fraction * len(absolute_errors))))
    top_indices = np.argsort(-absolute_errors, kind="mergesort")[:top_count]
    largest_index = int(np.argmax(absolute_errors))
    return {
        "boundary_share": float(inside.mean()),
        "mae_inside": float(absolute_errors[inside].mean())
        if inside.any()
        else float("nan"),
        "mae_outside": float(absolute_errors[~inside].mean())
        if (~inside).any()
        else float("nan"),
        "max_abs_error_inside": float(absolute_errors[inside].max())
        if inside.any()
        else float("nan"),
        "max_abs_error_outside": float(absolute_errors[~inside].max())
        if (~inside).any()
        else float("nan"),
        f"top{int(round(top_fraction * 100))}_share_inside_band": float(
            inside[top_indices].mean()
        ),
        "corr_abs_error_abs_stab": float(
            np.corrcoef(absolute_errors, np.abs(stab))[0, 1]
        )
        if np.std(absolute_errors) > 0 and np.std(np.abs(stab)) > 0
        else float("nan"),
        "largest_error_abs_stab": float(abs(stab[largest_index])),
        "largest_error_inside_band": bool(inside[largest_index]),
    }


def linear_coefficient_table(
    pipeline,
    features: pd.DataFrame,
    y_true: np.ndarray,
) -> pd.DataFrame:
    """Report raw and standardized coefficients for an unscaled linear model."""
    if "scaler" in pipeline.named_steps:
        raise ValueError("Expected an unscaled linear regression pipeline.")
    estimator = pipeline.named_steps["model"]
    coefficients = np.asarray(estimator.coef_, dtype=float).ravel()
    names = list(features.columns)
    if coefficients.shape[0] != len(names):
        raise ValueError("Coefficient length does not match the feature schema.")
    feature_std = features.std(ddof=1).to_numpy(dtype=float)
    target_std = float(np.std(np.asarray(y_true, dtype=float), ddof=1))
    if target_std <= 0:
        raise ValueError("Target standard deviation must be positive.")
    standardized = coefficients * feature_std / target_std
    return pd.DataFrame(
        {
            "feature": names,
            "raw_coefficient": coefficients,
            "feature_std": feature_std,
            "target_std": target_std,
            "standardized_coefficient": standardized,
        }
    )


def _permuted_consumer_frame(
    features: pd.DataFrame, permutation: tuple[int, int, int]
) -> pd.DataFrame:
    """Rotate consumer 2-4 columns (tau, p, g) according to a permutation."""
    permuted = features.copy()
    for prefix in ("tau", "p", "g"):
        for source_index, destination_index in zip((2, 3, 4), permutation):
            permuted[f"{prefix}{destination_index}"] = features[
                f"{prefix}{source_index}"
            ].to_numpy(dtype=float)
    return permuted[list(features.columns)]


def consumer_permutation_table(
    classifier_pipelines: dict[str, object],
    regressor_pipelines: dict[str, object],
    features: pd.DataFrame,
) -> pd.DataFrame:
    """Measure frozen-model sensitivity to permuting exchangeable consumers."""
    rows = []
    for permutation in CONSUMER_PERMUTATIONS:
        permuted = _permuted_consumer_frame(features, permutation)
        label = ",".join(
            f"dest{destination}<-src{source}"
            for source, destination in zip((2, 3, 4), permutation)
        )
        for name, pipeline in classifier_pipelines.items():
            base_labels = np.asarray(pipeline.predict(features))
            permuted_labels = np.asarray(pipeline.predict(permuted))
            base_proba = np.asarray(pipeline.predict_proba(features), dtype=float)[:, 1]
            permuted_proba = np.asarray(
                pipeline.predict_proba(permuted), dtype=float
            )[:, 1]
            shift = np.abs(permuted_proba - base_proba)
            rows.append(
                {
                    "task": "classification",
                    "model": name,
                    "permutation": label,
                    "mean_abs_change": float(shift.mean()),
                    "max_abs_change": float(shift.max()),
                    "share_over_boundary": float(
                        (shift > BOUNDARY_BAND).mean()
                    ),
                    "label_flip_rate": float((base_labels != permuted_labels).mean()),
                    "sign_flip_rate": float("nan"),
                }
            )
        for name, pipeline in regressor_pipelines.items():
            base = np.asarray(pipeline.predict(features), dtype=float)
            changed = np.asarray(pipeline.predict(permuted), dtype=float)
            delta = np.abs(changed - base)
            rows.append(
                {
                    "task": "regression",
                    "model": name,
                    "permutation": label,
                    "mean_abs_change": float(delta.mean()),
                    "max_abs_change": float(delta.max()),
                    "share_over_boundary": float(
                        (delta > BOUNDARY_BAND).mean()
                    ),
                    "label_flip_rate": float("nan"),
                    "sign_flip_rate": float(
                        (np.sign(changed) != np.sign(base)).mean()
                    ),
                }
            )
    return pd.DataFrame(rows)


def _ks_uniform_distance(values: np.ndarray, low: float, high: float) -> float:
    """One-sample Kolmogorov-Smirnov distance from Uniform(low, high)."""
    ordered = np.sort(np.asarray(values, dtype=float))
    cdf = (ordered - low) / (high - low)
    positions = np.arange(1, len(ordered) + 1)
    return float(
        max(np.max(positions / len(ordered) - cdf), np.max(cdf - (positions - 1) / len(ordered)))
    )


def simulation_structure_table(df: pd.DataFrame) -> pd.DataFrame:
    """Summarize documented ranges and the uniform stratified sampling design."""
    rows = []
    row_count = len(df)
    for feature in FEATURE_COLUMNS:
        if feature not in df.columns:
            raise ValueError(f"Input frame is missing feature {feature!r}.")
        values = df[feature].to_numpy(dtype=float)
        low, high = SIMULATION_INPUT_RANGES.get(feature, (float("nan"), float("nan")))
        uniform_design = np.isfinite(low) and row_count > 0 and high > low
        covered_strata = float("nan")
        max_rows_per_stratum = float("nan")
        ks_distance = float("nan")
        if uniform_design:
            strata = np.clip(
                np.floor((values - low) / (high - low) * row_count).astype(int),
                0,
                row_count - 1,
            )
            counts = np.bincount(strata, minlength=row_count)
            covered_strata = float(np.count_nonzero(counts))
            max_rows_per_stratum = float(counts.max())
            ks_distance = _ks_uniform_distance(values, low, high)
        lag1 = float("nan")
        if row_count > 1 and np.std(values[:-1]) > 0 and np.std(values[1:]) > 0:
            lag1 = float(np.corrcoef(values[:-1], values[1:])[0, 1])
        rows.append(
            {
                "feature": feature,
                "min": float(values.min()),
                "max": float(values.max()),
                "mean": float(values.mean()),
                "std": float(values.std(ddof=1)),
                "documented_low": low,
                "documented_high": high,
                "ks_uniform_distance": ks_distance,
                "covered_strata": covered_strata,
                "max_rows_per_stratum": max_rows_per_stratum,
                "lag1_autocorrelation": lag1,
            }
        )
    return pd.DataFrame(rows)


__all__ = [
    "CLASSIFICATION_METRIC_KEYS",
    "CONFUSION_KEYS",
    "CONSUMER_PERMUTATIONS",
    "REGRESSION_METRIC_KEYS",
    "SIMULATION_INPUT_RANGES",
    "agreement_table",
    "boundary_mask",
    "classification_boundary_summary",
    "classification_calibration_diagnostics",
    "classification_confidence_intervals",
    "classification_metrics",
    "conditional_residual_summary",
    "consumer_permutation_table",
    "disagreement_performance_table",
    "linear_coefficient_table",
    "load_model_metadata",
    "native_feature_importance",
    "permutation_importance_table",
    "regression_boundary_summary",
    "regression_confidence_intervals",
    "regression_error_location",
    "regression_metrics",
    "residual_summary",
    "simulation_structure_table",
]
