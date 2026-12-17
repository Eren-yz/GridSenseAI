"""Evaluate the eight saved Stage 1 pipelines on the frozen held-out test set."""

from __future__ import annotations

import json
import os
import platform
import sys
import time
from datetime import datetime, timezone
from importlib import metadata as package_metadata
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import joblib  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from gridsense.config import (  # noqa: E402
    BOUNDARY_BAND,
    CLASSIFICATION_TARGET,
    EXPECTED_RAW_CSV_SHA256,
    FEATURE_COLUMNS,
    FIGURES_DIR,
    MODEL_METADATA_PATH,
    REGRESSION_TARGET,
    REPORTS_DIR,
    SPLIT_METADATA_PATH,
    TARGET_COLUMNS,
)  # noqa: E402
from gridsense.data import (  # noqa: E402
    encode_classification_target,
    extract_features,
    load_raw_dataset,
    sha256_file,
)  # noqa: E402
from gridsense.evaluation import (  # noqa: E402
    agreement_table,
    classification_boundary_summary,
    classification_calibration_diagnostics,
    classification_confidence_intervals,
    classification_metrics,
    conditional_residual_summary,
    consumer_permutation_table,
    disagreement_performance_table,
    linear_coefficient_table,
    load_model_metadata,
    native_feature_importance,
    permutation_importance_table,
    regression_boundary_summary,
    regression_confidence_intervals,
    regression_error_location,
    regression_metrics,
    residual_summary,
    simulation_structure_table,
)  # noqa: E402
from gridsense.splitting import load_split_artifacts  # noqa: E402

DEPENDENCIES = (
    "numpy",
    "pandas",
    "scikit-learn",
    "matplotlib",
    "seaborn",
    "pytest",
    "joblib",
)
CLASSIFICATION_COLOR = "#3B7EA1"
REGRESSION_COLOR = "#D1495B"
PERMUTATION_REPEATS = 10
EVALUATION_METADATA_PATH = REPORTS_DIR / "evaluation_metadata.json"
EVALUATION_REPORT_PATH = REPORTS_DIR / "model_evaluation_report.md"

RESULT_FILES = (
    "test_classification_metrics.csv",
    "test_regression_metrics.csv",
    "test_feature_importance.csv",
    "test_residual_summary.csv",
    "test_boundary_analysis.csv",
    "test_agreement_matrix.csv",
    "test_classification_diagnostics.csv",
    "test_calibration_bins.csv",
    "test_metric_confidence_intervals.csv",
    "test_disagreement_performance.csv",
    "test_residual_conditional.csv",
    "test_regression_error_location.csv",
    "test_linear_coefficients.csv",
    "test_consumer_permutation.csv",
    "test_simulation_structure.csv",
)
BOOTSTRAP_RESAMPLES = 1000
FIGURE_FILES = (
    "test_classification_metrics.png",
    "test_regression_metrics.png",
    "classification_confusion_matrices.png",
    "test_feature_importance.png",
    "regression_residuals.png",
    "stability_boundary_errors.png",
    "classifier_regressor_agreement.png",
)


def relative_path(path: Path) -> str:
    return path.relative_to(PROJECT_ROOT).as_posix()


def load_test_partition() -> tuple[pd.DataFrame, np.ndarray, np.ndarray, dict]:
    """Load the verified raw data and the frozen test partition only."""
    df = load_raw_dataset()
    train_idx, test_idx, split_metadata = load_split_artifacts()
    if split_metadata["dataset_sha256"] != EXPECTED_RAW_CSV_SHA256:
        raise ValueError("Split metadata does not match the verified raw CSV checksum.")
    if np.intersect1d(train_idx, test_idx).size:
        raise ValueError("Frozen split partitions overlap.")
    df_test = df.iloc[test_idx].reset_index(drop=True)
    X_test = extract_features(df_test)
    if list(X_test.columns) != FEATURE_COLUMNS:
        raise ValueError("Feature schema/order changed unexpectedly.")
    if set(X_test.columns) & set(TARGET_COLUMNS):
        raise ValueError("Target leakage: target columns entered the feature frame.")
    y_class = encode_classification_target(df_test[CLASSIFICATION_TARGET]).to_numpy()
    y_regression = df_test[REGRESSION_TARGET].to_numpy(dtype=float)
    return df_test, y_class, y_regression, split_metadata


def load_saved_pipelines(model_metadata: dict) -> dict[str, dict[str, object]]:
    """Load and checksum-verify every saved pipeline from model metadata."""
    loaded: dict[str, dict[str, object]] = {"classification": {}, "regression": {}}
    for task in ("classification", "regression"):
        for entry in model_metadata[task]["selected_by_model"]:
            artifact_path = PROJECT_ROOT / entry["artifact"]["path"]
            if not artifact_path.is_file():
                raise FileNotFoundError(f"Missing model artifact: {artifact_path}")
            if sha256_file(artifact_path) != entry["artifact"]["sha256"]:
                raise ValueError(f"Artifact checksum mismatch: {artifact_path.name}")
            loaded[task][entry["model"]] = joblib.load(artifact_path)
    return loaded


def collect_metrics(
    pipelines: dict[str, dict[str, object]],
    model_metadata: dict,
    X_test: pd.DataFrame,
    y_class: np.ndarray,
    y_regression: np.ndarray,
) -> tuple[dict[str, pd.DataFrame], dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Evaluate every saved pipeline once and collect predictions for analysis."""
    class_predictions: dict[str, np.ndarray] = {}
    regression_predictions: dict[str, np.ndarray] = {}
    rows: dict[str, list[dict]] = {"classification": [], "regression": []}

    for entry in model_metadata["classification"]["selected_by_model"]:
        name = entry["model"]
        pipeline = pipelines["classification"][name]
        class_predictions[name] = np.asarray(pipeline.predict(X_test), dtype=int)
        rows["classification"].append(
            {
                "model": name,
                "display_name": entry["display_name"],
                **classification_metrics(pipeline, X_test, y_class),
            }
        )

    for entry in model_metadata["regression"]["selected_by_model"]:
        name = entry["model"]
        pipeline = pipelines["regression"][name]
        regression_predictions[name] = np.asarray(
            pipeline.predict(X_test), dtype=float
        )
        rows["regression"].append(
            {
                "model": name,
                "display_name": entry["display_name"],
                **regression_metrics(pipeline, X_test, y_regression),
            }
        )

    frames = {task: pd.DataFrame(frame) for task, frame in rows.items()}
    return frames, class_predictions, regression_predictions


def collect_importance(
    pipelines: dict[str, dict[str, object]],
    X_test: pd.DataFrame,
    y_class: np.ndarray,
    y_regression: np.ndarray,
) -> pd.DataFrame:
    """Combine native and permutation importance for all models."""
    frames = []
    for task, targets in (("classification", y_class), ("regression", y_regression)):
        for name, pipeline in pipelines[task].items():
            native = native_feature_importance(pipeline, list(X_test.columns))
            if native is not None:
                frames.append(
                    pd.DataFrame(
                        {
                            "task": task,
                            "model": name,
                            "feature": list(native.index),
                            "method": native.name,
                            "importance": native.to_numpy(dtype=float),
                            "importance_std": float("nan"),
                        }
                    )
                )
            permutation = permutation_importance_table(
                pipeline,
                X_test,
                targets,
                task=task,
                model_name=name,
                n_repeats=PERMUTATION_REPEATS,
            )
            frames.append(
                permutation.rename(
                    columns={
                        "importance_mean": "importance",
                        "importance_std": "importance_std",
                    }
                ).assign(method="permutation")
            )
    combined = pd.concat(frames, ignore_index=True)
    return combined[
        ["task", "model", "feature", "method", "importance", "importance_std"]
    ]


def collect_boundary(
    stab_values: np.ndarray,
    y_class: np.ndarray,
    y_regression: np.ndarray,
    class_predictions: dict[str, np.ndarray],
    regression_predictions: dict[str, np.ndarray],
) -> pd.DataFrame:
    """Build a unified boundary-band comparison table."""
    rows = []
    for name, labels in class_predictions.items():
        summary = classification_boundary_summary(
            stab_values, y_class, labels, band=BOUNDARY_BAND
        )
        rows.append(
            {
                "task": "classification",
                "model": name,
                "band": summary["band"],
                "n_boundary": summary["n_boundary"],
                "n_non_boundary": summary["n_non_boundary"],
                "metric": "error_rate",
                "inside_value": summary["boundary_error_rate"],
                "outside_value": summary["non_boundary_error_rate"],
                "ratio": summary["error_rate_ratio"],
            }
        )
    for name, continuous in regression_predictions.items():
        summary = regression_boundary_summary(
            stab_values, y_regression, continuous, band=BOUNDARY_BAND
        )
        rows.append(
            {
                "task": "regression",
                "model": name,
                "band": summary["band"],
                "n_boundary": summary["n_boundary"],
                "n_non_boundary": summary["n_non_boundary"],
                "metric": "mae",
                "inside_value": summary["boundary_mae"],
                "outside_value": summary["non_boundary_mae"],
                "ratio": summary["mae_ratio"],
            }
        )
    return pd.DataFrame(rows)


def collect_residuals(
    stab_values: np.ndarray,
    y_regression: np.ndarray,
    regression_predictions: dict[str, np.ndarray],
) -> pd.DataFrame:
    """Summarize residuals for every regressor."""
    rows = []
    for name, continuous in regression_predictions.items():
        rows.append(
            {
                "model": name,
                **residual_summary(stab_values, y_regression, continuous),
            }
        )
    return pd.DataFrame(rows)


def collect_classification_diagnostics(
    pipelines: dict[str, dict[str, object]],
    model_metadata: dict,
    X_test: pd.DataFrame,
    y_class: np.ndarray,
) -> tuple[pd.DataFrame, pd.DataFrame, list[dict]]:
    """Post-hoc calibration, reliability bins, and bootstrap intervals."""
    summary_rows = []
    bin_frames = []
    interval_rows: list[dict] = []
    for entry in model_metadata["classification"]["selected_by_model"]:
        name = entry["model"]
        pipeline = pipelines["classification"][name]
        predictions = np.asarray(pipeline.predict(X_test), dtype=int)
        probabilities = np.asarray(pipeline.predict_proba(X_test), dtype=float)[:, 1]
        summary, bins = classification_calibration_diagnostics(y_class, probabilities)
        summary_rows.append(
            {
                "model": name,
                "display_name": entry["display_name"],
                **summary,
            }
        )
        bin_frames.append(
            bins.assign(model=name, display_name=entry["display_name"])[
                [
                    "model",
                    "display_name",
                    "bin",
                    "lower_bound",
                    "upper_bound",
                    "count",
                    "mean_predicted_probability",
                    "observed_unstable_rate",
                    "absolute_gap",
                ]
            ]
        )
        interval_rows.extend(
            classification_confidence_intervals(
                y_class,
                predictions,
                probabilities,
                model_name=name,
                display_name=entry["display_name"],
                n_resamples=BOOTSTRAP_RESAMPLES,
            )
        )
    return (
        pd.DataFrame(summary_rows),
        pd.concat(bin_frames, ignore_index=True),
        interval_rows,
    )


def collect_regression_diagnostics(
    pipelines: dict[str, dict[str, object]],
    model_metadata: dict,
    X_test: pd.DataFrame,
    stab_values: np.ndarray,
    y_regression: np.ndarray,
) -> tuple[pd.DataFrame, pd.DataFrame, list[dict]]:
    """Post-hoc conditional residuals, error-location stats, and intervals."""
    conditional_rows = []
    location_rows = []
    interval_rows: list[dict] = []
    for entry in model_metadata["regression"]["selected_by_model"]:
        name = entry["model"]
        pipeline = pipelines["regression"][name]
        predictions = np.asarray(pipeline.predict(X_test), dtype=float)
        conditional_rows.append(
            {
                "model": name,
                "display_name": entry["display_name"],
                **conditional_residual_summary(y_regression, predictions),
            }
        )
        location_rows.append(
            {
                "model": name,
                "display_name": entry["display_name"],
                **regression_error_location(stab_values, y_regression, predictions),
            }
        )
        interval_rows.extend(
            regression_confidence_intervals(
                y_regression,
                predictions,
                model_name=name,
                display_name=entry["display_name"],
                n_resamples=BOOTSTRAP_RESAMPLES,
            )
        )
    return (
        pd.DataFrame(conditional_rows),
        pd.DataFrame(location_rows),
        interval_rows,
    )


def make_classification_figure(metrics: pd.DataFrame, path: Path) -> None:
    ordered = metrics.sort_values("macro_f1", ascending=True)
    labels = ordered["display_name"]
    shown = [
        ("accuracy", "Accuracy"),
        ("balanced_accuracy", "Balanced accuracy"),
        ("macro_f1", "Macro F1"),
    ]
    positions = np.arange(len(labels))
    width = 0.26
    fig, ax = plt.subplots(figsize=(9.0, 4.4))
    for offset, (column, display) in enumerate(shown):
        ax.barh(
            positions + (offset - 1) * width,
            ordered[column],
            height=width,
            label=display,
            alpha=0.9,
        )
    ax.set_yticks(positions, labels)
    ax.set_xlim(0.0, 1.02)
    ax.set_xlabel("Held-out test score (2,000 records)")
    ax.set_title("Classification performance on the frozen test set")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def make_regression_figure(metrics: pd.DataFrame, path: Path) -> None:
    ordered = metrics.sort_values("rmse", ascending=False)
    labels = ordered["display_name"]
    positions = np.arange(len(labels))
    width = 0.38
    fig, ax = plt.subplots(figsize=(8.5, 3.4))
    ax.barh(
        positions + width / 2,
        ordered["mae"],
        height=width,
        color="#E8A0AA",
        label="MAE",
    )
    ax.barh(
        positions - width / 2,
        ordered["rmse"],
        height=width,
        color=REGRESSION_COLOR,
        label="RMSE",
    )
    ax.set_yticks(positions, labels)
    ax.set_xlabel("Held-out test error (stab units)")
    ax.set_title("Regression error on the frozen test set")
    ax.legend(loc="lower right", fontsize=8)
    for position, value in zip(positions - width / 2, ordered["rmse"]):
        ax.text(value, position, f" {value:.4f}", va="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def make_confusion_figure(metrics: pd.DataFrame, path: Path) -> None:
    ordered = metrics.sort_values("macro_f1", ascending=False)
    fig, axes = plt.subplots(1, len(ordered), figsize=(13.0, 2.9))
    for ax, (_, row) in zip(np.atleast_1d(axes), ordered.iterrows()):
        matrix = np.array(
            [
                [row["true_negative"], row["false_positive"]],
                [row["false_negative"], row["true_positive"]],
            ],
            dtype=int,
        )
        ax.imshow(matrix, cmap="Blues")
        for (i, j), value in np.ndenumerate(matrix):
            ax.text(
                j,
                i,
                f"{value}",
                ha="center",
                va="center",
                fontsize=9,
                color="black" if value < matrix.max() * 0.6 else "white",
            )
        ax.set_xticks([0, 1], ["stable", "unstable"], fontsize=7)
        ax.set_yticks([0, 1], ["stable", "unstable"], fontsize=7)
        ax.set_xlabel("Predicted", fontsize=8)
        ax.set_ylabel("Actual", fontsize=8)
        ax.set_title(row["display_name"], fontsize=8)
    fig.suptitle("Held-out confusion matrices (unstable is positive)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def make_importance_figure(importance: pd.DataFrame, path: Path) -> None:
    permutation = importance.loc[importance["method"] == "permutation"]
    permutation = permutation.loc[~permutation["model"].str.startswith("dummy")]
    figure, axes = plt.subplots(
        1, 2, figsize=(13.0, 4.2), gridspec_kw={"width_ratios": [5, 3]}
    )
    for ax, task in zip(axes, ("classification", "regression")):
        subset = permutation.loc[permutation["task"] == task]
        table = subset.pivot(index="model", columns="feature", values="importance")
        table = table[list(FEATURE_COLUMNS)]
        table = table.reindex(table.mean(axis=1).sort_values().index)
        limit = float(np.abs(table.to_numpy()).max())
        image = ax.imshow(
            table.to_numpy(),
            cmap="RdBu_r",
            vmin=-limit,
            vmax=limit,
            aspect="auto",
        )
        ax.set_xticks(range(len(FEATURE_COLUMNS)), FEATURE_COLUMNS, rotation=60, fontsize=7)
        ax.set_yticks(range(len(table)), table.index, fontsize=8)
        ax.set_title(
            f"{task.capitalize()} permutation importance, non-dummy models\n"
            f"(drop in {'macro F1' if task == 'classification' else 'negative RMSE'})",
            fontsize=9,
        )
        figure.colorbar(image, ax=ax, fraction=0.046, pad=0.02)
    figure.tight_layout()
    figure.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(figure)


def make_residual_figure(
    stab_values: np.ndarray,
    y_regression: np.ndarray,
    predictions: np.ndarray,
    model_name: str,
    path: Path,
) -> None:
    residuals = y_regression - predictions
    figure, axes = plt.subplots(1, 2, figsize=(11.0, 4.2))
    axes[0].scatter(y_regression, predictions, s=6, alpha=0.35, color=REGRESSION_COLOR)
    limits = [
        float(min(y_regression.min(), predictions.min())),
        float(max(y_regression.max(), predictions.max())),
    ]
    axes[0].plot(limits, limits, color="#444444", linewidth=1.0, linestyle="--")
    axes[0].set_xlabel("Actual stab")
    axes[0].set_ylabel("Predicted stab")
    axes[0].set_title(f"{model_name}: predicted vs actual (test set)")
    axes[1].hist(residuals, bins=60, color=REGRESSION_COLOR, alpha=0.85)
    axes[1].axvline(0.0, color="#444444", linewidth=1.0, linestyle="--")
    axes[1].set_xlabel("Residual (actual - predicted)")
    axes[1].set_ylabel("Records")
    axes[1].set_title(
        f"Residual distribution (bias {residuals.mean():+.4f}, "
        f"RMSE {np.sqrt(np.mean(residuals**2)):.4f})"
    )
    figure.tight_layout()
    figure.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(figure)


def make_boundary_figure(boundary: pd.DataFrame, path: Path) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(11.5, 3.9))
    for ax, task, color in (
        (axes[0], "classification", CLASSIFICATION_COLOR),
        (axes[1], "regression", REGRESSION_COLOR),
    ):
        subset = boundary.loc[boundary["task"] == task].sort_values(
            "inside_value"
        )
        positions = np.arange(len(subset))
        width = 0.38
        ax.barh(
            positions + width / 2,
            subset["inside_value"],
            height=width,
            color=color,
            label=f"Inside |stab| <= {BOUNDARY_BAND}",
        )
        ax.barh(
            positions - width / 2,
            subset["outside_value"],
            height=width,
            color="#B8B8B8",
            label="Outside band",
        )
        ax.set_yticks(positions, subset["model"], fontsize=8)
        ax.set_xlabel("Error rate" if task == "classification" else "MAE (stab units)")
        ax.set_title(
            "Classification error near the boundary"
            if task == "classification"
            else "Regression error near the boundary",
            fontsize=9,
        )
        ax.legend(fontsize=7, loc="lower right")
    figure.tight_layout()
    figure.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(figure)


def make_agreement_figure(agreement: pd.DataFrame, path: Path) -> None:
    table = agreement.pivot(
        index="classifier", columns="regressor", values="agreement_rate"
    )
    figure, ax = plt.subplots(figsize=(6.8, 4.4))
    image = ax.imshow(table.to_numpy(), cmap="viridis", vmin=0.5, vmax=1.0)
    ax.set_xticks(range(table.shape[1]), table.columns, rotation=25, fontsize=8, ha="right")
    ax.set_yticks(range(table.shape[0]), table.index, fontsize=8)
    for (i, j), value in np.ndenumerate(table.to_numpy()):
        ax.text(
            j,
            i,
            f"{value:.3f}",
            ha="center",
            va="center",
            fontsize=8,
            color="white" if value < 0.85 else "black",
        )
    ax.set_xlabel("Regressor (unstable iff predicted stab > 0)")
    ax.set_ylabel("Classifier")
    ax.set_title("Classifier-regressor agreement on held-out records", fontsize=9)
    figure.colorbar(image, ax=ax, fraction=0.046, pad=0.02)
    figure.tight_layout()
    figure.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(figure)


def format_metric(value: float, digits: int = 4) -> str:
    return f"{value:.{digits}f}"


def build_report(
    *,
    classification: pd.DataFrame,
    regression: pd.DataFrame,
    boundary: pd.DataFrame,
    agreement: pd.DataFrame,
    residuals: pd.DataFrame,
    importance: pd.DataFrame,
    classification_diagnostics: pd.DataFrame,
    calibration_bins: pd.DataFrame,
    confidence_intervals: pd.DataFrame,
    disagreement: pd.DataFrame,
    residual_conditional: pd.DataFrame,
    error_location: pd.DataFrame,
    linear_coefficients: pd.DataFrame,
    consumer_permutation: pd.DataFrame,
    simulation_structure: pd.DataFrame,
    design_rank: int,
    design_condition: float,
    max_abs_pearson_correlation: float,
    max_abs_spearman_correlation: float,
    test_row_count: int,
    test_class_counts: dict[str, int],
    best_classifier: str,
    best_regressor: str,
    split_metadata: dict,
) -> str:
    display = dict(
        zip(
            pd.concat([classification, regression])["model"],
            pd.concat([classification, regression])["display_name"],
        )
    )

    def _format_optional(value: float, digits: int = 4) -> str:
        return "n/a" if pd.isna(value) else f"{value:.{digits}f}"

    overall_header = (
        "| Model | Accuracy | Balanced accuracy | Macro F1 | ROC-AUC | "
        "Average precision | Predicted unstable rate |"
    )
    overall_rule = "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"
    overall_rows = "\n".join(
        f"| {row['display_name']} | {row['accuracy']:.4f} | "
        f"{row['balanced_accuracy']:.4f} | {row['macro_f1']:.4f} | "
        f"{row['roc_auc']:.4f} | {row['average_precision']:.4f} | "
        f"{row['predicted_unstable_rate']:.4f} |"
        for _, row in classification.iterrows()
    )
    class_header = (
        "| Model | Stable P | Stable R | Stable F1 | Unstable P | Unstable R | "
        "Unstable F1 | TN | FP | FN | TP |"
    )
    class_rule = (
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
    )
    class_rows = "\n".join(
        f"| {row['display_name']} | {row['stable_precision']:.4f} | "
        f"{row['stable_recall']:.4f} | {row['stable_f1']:.4f} | "
        f"{row['unstable_precision']:.4f} | {row['unstable_recall']:.4f} | "
        f"{row['unstable_f1']:.4f} | {row['true_negative']} | "
        f"{row['false_positive']} | {row['false_negative']} | {row['true_positive']} |"
        for _, row in classification.iterrows()
    )
    regression_rows = "\n".join(
        f"| {row['display_name']} | {row['mae']:.5f} | {row['rmse']:.5f} | "
        f"{row['r2']:.4f} | {row['median_absolute_error']:.5f} | "
        f"{row['max_absolute_error']:.5f} | {row['mean_residual']:+.5f} | "
        f"{row['std_residual']:.5f} |"
        for _, row in regression.iterrows()
    )
    boundary_rows = "\n".join(
        f"| {row['task'].capitalize()} | {display[row['model']]} | {row['n_boundary']} | "
        f"{row['inside_value']:.4f} | {row['outside_value']:.4f} | "
        f"{row['ratio']:.2f} |"
        for _, row in boundary.iterrows()
    )
    agreement_rows = "\n".join(
        f"| {display[row['classifier']]} | {display[row['regressor']]} | "
        f"{row['n_disagree']} | {row['agreement_rate']:.4f} |"
        for _, row in agreement.sort_values("agreement_rate").iterrows()
    )
    residual_rows = "\n".join(
        f"| {display[row['model']]} | {row['bias']:+.5f} | {row['std']:.5f} | "
        f"{row['quantile_005']:+.5f} | {row['quantile_050']:+.5f} | "
        f"{row['quantile_095']:+.5f} | {row['share_abs_over_005']:.3f} | "
        f"{row['share_abs_over_010']:.3f} |"
        for _, row in residuals.iterrows()
    )

    permutation = importance.loc[importance["method"] == "permutation"]
    top_rows = []
    for task in ("classification", "regression"):
        aggregated = (
            permutation.loc[
                (permutation["task"] == task) & (~permutation["model"].str.startswith("dummy"))
            ]
            .groupby("feature")["importance"]
            .mean()
            .reindex(FEATURE_COLUMNS)
            .sort_values(ascending=False)
        )
        top_rows.append(
            f"| {task.capitalize()} | "
            + ", ".join(f"`{feature}` ({value:+.4f})" for feature, value in aggregated.head(5).items())
            + " |"
        )
    top_feature_rows = "\n".join(top_rows)

    best_clf_row = classification.loc[classification["model"] == best_classifier].iloc[0]
    best_reg_row = regression.loc[regression["model"] == best_regressor].iloc[0]
    non_dummy_agreement = agreement.loc[
        ~agreement["classifier"].str.startswith("dummy")
        & ~agreement["regressor"].str.startswith("dummy")
    ]
    agreement_mean = float(non_dummy_agreement["agreement_rate"].mean())
    agreement_min = float(non_dummy_agreement["agreement_rate"].min())
    agreement_max = float(non_dummy_agreement["agreement_rate"].max())

    calibration_rows = "\n".join(
        f"| {row['display_name']} | {row['brier_score']:.5f} | "
        f"{row['brier_reliability']:.5f} | {row['brier_resolution']:.5f} | "
        f"{row['brier_uncertainty']:.5f} | {row['ece_10bin']:.4f} | "
        f"{row['mean_predicted_probability']:.4f} |"
        for _, row in classification_diagnostics.iterrows()
    )
    rf_bins = calibration_bins.loc[
        calibration_bins["model"] == "random_forest"
    ]
    rf_bin_rows = "\n".join(
        f"| {int(row['bin'])} | [{row['lower_bound']:.1f}, {row['upper_bound']:.1f}) | "
        f"{int(row['count'])} | {row['mean_predicted_probability']:.4f} | "
        f"{row['observed_unstable_rate']:.4f} | {row['absolute_gap']:.4f} |"
        for _, row in rf_bins.iterrows()
    )
    ci_rows = "\n".join(
        f"| {row['task'].capitalize()} | {row['display_name']} | {row['metric']} | "
        f"{row['estimate']:.4f} | [{row['ci_low']:.4f}, {row['ci_high']:.4f}] |"
        for _, row in confidence_intervals.iterrows()
    )
    disagreement_rows = "\n".join(
        f"| {display[row['classifier']]} | {display[row['regressor']]} | "
        f"{int(row['n_disagree'])} | "
        f"{_format_optional(row['classifier_accuracy_on_disagreements'])} | "
        f"{_format_optional(row['regressor_accuracy_on_disagreements'])} |"
        for _, row in disagreement.sort_values(
            ["n_disagree", "classifier", "regressor"], ascending=[False, True, True]
        ).iterrows()
    )
    conditional_rows = "\n".join(
        f"| {row['display_name']} | {row['bias']:+.5f} | "
        f"{_format_optional(row['residual_prediction_correlation'])} | "
        f"{_format_optional(row['residual_on_prediction_slope'])} | "
        + " | ".join(
            _format_optional(row[f"mean_residual_q{index}"], 5)
            for index in range(1, 6)
        )
        + " |"
        for _, row in residual_conditional.iterrows()
    )
    error_rows = "\n".join(
        f"| {row['display_name']} | {row['mae_inside']:.5f} | "
        f"{row['mae_outside']:.5f} | {row['max_abs_error_inside']:.5f} | "
        f"{row['max_abs_error_outside']:.5f} | "
        f"{row['top10_share_inside_band']:.3f} | {row['boundary_share']:.3f} | "
        f"{row['largest_error_abs_stab']:.4f} | "
        f"{'yes' if row['largest_error_inside_band'] else 'no'} |"
        for _, row in error_location.iterrows()
    )
    coefficient_rows = "\n".join(
        f"| {row['feature']} | {row['raw_coefficient']:+.6f} | "
        f"{row['feature_std']:.4f} | {row['standardized_coefficient']:+.4f} |"
        for _, row in linear_coefficients.iterrows()
    )
    permutation_summary = (
        consumer_permutation.groupby(["task", "model"], as_index=False)[
            ["mean_abs_change", "max_abs_change", "label_flip_rate", "sign_flip_rate"]
        ]
        .mean()
    )
    permutation_rows = "\n".join(
        f"| {row['task'].capitalize()} | {display[row['model']]} | "
        f"{row['mean_abs_change']:.5f} | {row['max_abs_change']:.5f} | "
        f"{_format_optional(row['label_flip_rate'])} | "
        f"{_format_optional(row['sign_flip_rate'])} |"
        for _, row in permutation_summary.iterrows()
    )
    free_structure = simulation_structure.loc[
        simulation_structure["ks_uniform_distance"].notna()
    ]
    max_ks = float(free_structure["ks_uniform_distance"].max())
    min_covered_strata = int(free_structure["covered_strata"].min())
    max_rows_per_stratum = int(free_structure["max_rows_per_stratum"].max())
    max_abs_lag1 = float(free_structure["lag1_autocorrelation"].abs().max())
    tau_means = simulation_structure.loc[
        simulation_structure["feature"].str.startswith("tau"), "mean"
    ]
    g_means = simulation_structure.loc[
        simulation_structure["feature"].str.startswith("g"), "mean"
    ]
    p_means = simulation_structure.loc[
        simulation_structure["feature"].isin(["p2", "p3", "p4"]), "mean"
    ]
    rf_cond = residual_conditional.loc[
        residual_conditional["model"] == "random_forest_regressor"
    ].iloc[0]
    lr_cond = residual_conditional.loc[
        residual_conditional["model"] == "linear_regression"
    ].iloc[0]
    rf_error = error_location.loc[
        error_location["model"] == "random_forest_regressor"
    ].iloc[0]
    rf_dis = disagreement.loc[
        (disagreement["classifier"] == "random_forest")
        & (disagreement["regressor"] == "random_forest_regressor")
    ].iloc[0]
    rf_perm = permutation_summary.loc[
        (permutation_summary["task"] == "classification")
        & (permutation_summary["model"] == "random_forest")
    ].iloc[0]
    rf_reg_perm = permutation_summary.loc[
        (permutation_summary["task"] == "regression")
        & (permutation_summary["model"] == "random_forest_regressor")
    ].iloc[0]

    return f"""# GridSense AI - Stage 2A Held-Out Evaluation Report

## Scope

This report is the single final evaluation of the eight pipelines saved in
Stage 1 on the frozen, previously untouched 2,000-record test partition. No
model was retrained, no hyperparameter or decision threshold was changed, and
the dataset, features, and split were not modified. The test rows were used
only for the measurements in this report.

Post-audit corrections added descriptive **post-hoc test-set diagnostics**
(conditional residuals, error location, calibration, confidence intervals,
linear coefficient scaling, consumer-permutation sensitivity) computed from the
same frozen models and predictions. None of these diagnostics was used to
select, retrain, or tune anything.

- Test records: **{test_row_count:,}** (stable {test_class_counts['stable']:,}, unstable {test_class_counts['unstable']:,})
- Split method: {split_metadata['method']}, `random_state={split_metadata['random_state']}`
- Test indices SHA-256: `{split_metadata['split_indices_sha256']}`
- Boundary band used for diagnostics only: `|stab| <= {BOUNDARY_BAND}` ({int(boundary.loc[boundary['task'] == 'classification', 'n_boundary'].iloc[0]):,} test records)
- Unstable remains the positive class; the class rule is unstable iff `stab > 0`.

## Classification metrics

{overall_header}
{overall_rule}
{overall_rows}

### Per-class metrics and confusion counts

{class_header}
{class_rule}
{class_rows}

**Best classifier:** {best_clf_row['display_name']} with macro F1 {format_metric(best_clf_row['macro_f1'])}, balanced accuracy {format_metric(best_clf_row['balanced_accuracy'])}, and ROC-AUC {format_metric(best_clf_row['roc_auc'])}. It misclassified {int(best_clf_row['false_positive'] + best_clf_row['false_negative'])} of {test_row_count:,} records.

![Classification metrics](figures/test_classification_metrics.png)

![Confusion matrices](figures/classification_confusion_matrices.png)

## Calibration and Brier diagnostics (post-hoc)

Brier score is the mean squared error of the predicted unstable probability.
The binned components use ten equal-width probability bins; expected
calibration error (ECE) is the count-weighted absolute gap between mean
predicted probability and observed unstable rate. These are descriptive
diagnostics for the stored classifiers, not calibrated probabilities.

| Model | Brier score | Brier reliability | Brier resolution | Brier uncertainty | ECE (10 bins) | Mean predicted |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
{calibration_rows}

Random Forest reliability bins (`test_calibration_bins.csv` has all models):

| Bin | Range | Count | Mean predicted | Observed unstable rate | Abs gap |
| ---: | --- | ---: | ---: | ---: | ---: |
{rf_bin_rows}

## Confidence intervals (post-hoc)

Percentile bootstrap 95% intervals use {BOOTSTRAP_RESAMPLES} resamples of the
2,000 frozen test records with `random_state=42`. The point estimate is the
reported held-out metric; intervals describe test-set sampling variability only.

| Task | Model | Metric | Estimate | 95% CI |
| --- | --- | --- | ---: | --- |
{ci_rows}

## Regression metrics

| Model | MAE | RMSE | R² | Median AE | Max AE | Mean residual | Residual std |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
{regression_rows}

**Best regressor:** {best_reg_row['display_name']} with RMSE {format_metric(best_reg_row['rmse'], 5)}, MAE {format_metric(best_reg_row['mae'], 5)}, and R² {format_metric(best_reg_row['r2'])}. The continuous target spans roughly
[-0.075, 0.109] on the test rows, so these errors are small relative to the
target range.

![Regression metrics](figures/test_regression_metrics.png)

## Regression residual analysis

| Model | Bias | Residual std | 5th pct | Median | 95th pct | Share abs > 0.05 | Share abs > 0.10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
{residual_rows}

Residuals are reported as actual minus predicted. A near-zero mean residual
only means the average signed error is close to zero; it does **not** establish
the absence of conditional bias. Recomputing conditional residual statistics
from the frozen predictions groups records into equal-count prediction
quintiles (Q1 lowest predicted `stab`, Q5 highest):

| Model | Mean residual | Corr(resid, pred) | Slope resid~pred | Mean resid Q1 | Q2 | Q3 | Q4 | Q5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
{conditional_rows}

For the Random Forest Regressor the mean residual is
{rf_cond['bias']:+.5f}, yet mean residual rises from
{rf_cond['mean_residual_q1']:+.5f} in Q1 to {rf_cond['mean_residual_q5']:+.5f} in
Q5 (correlation {rf_cond['residual_prediction_correlation']:+.4f}, slope
{rf_cond['residual_on_prediction_slope']:+.4f}). It systematically
over-predicts low predicted values and under-predicts high predicted values.
Linear Regression has a near-zero mean residual with correlation
{lr_cond['residual_prediction_correlation']:+.4f} and slope
{lr_cond['residual_on_prediction_slope']:+.4f}. The Dummy Regressor predicts a
constant, so its residual correlation is undefined.

![Regression residuals](figures/regression_residuals.png)

## Stability boundary errors

Records with `|stab| <= {BOUNDARY_BAND}` sit within measurement of the decision
boundary. The band is an analysis-only diagnostic and is not used for training,
selection, or thresholding. Because the simulated target distribution is
concentrated near zero, the band covers {float(boundary.loc[boundary['task'] == 'classification', 'n_boundary'].iloc[0]) / test_row_count:.1%} of the test records.

| Task | Model | Boundary records | Inside value | Outside value | Ratio |
| --- | --- | ---: | ---: | ---: | ---: |
{boundary_rows}

Inside/outside values are classification error rate and regression MAE. A
ratio above 1 means the model performs worse near the boundary.

Classification error is much higher inside the band because a small continuous
difference can flip the sign-implied class. **Regression errors do not
concentrate near the boundary**: every regression MAE ratio is below 1. The
largest regression errors are located as follows (top 10% = 200 largest
absolute residuals; band share = 0.309 of all test records):

| Model | MAE inside | MAE outside | Max abs error inside | Max abs error outside | Top 10% errors inside band | Band share | Largest error abs stab | Largest inside band? |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
{error_rows}

For the Random Forest Regressor, MAE is {rf_error['mae_inside']:.5f} inside the
band versus {rf_error['mae_outside']:.5f} outside, only
{rf_error['top10_share_inside_band']:.1%} of its top 10% errors fall inside the
band (versus {rf_error['boundary_share']:.1%} of records), and the largest
absolute error has `|stab| = {rf_error['largest_error_abs_stab']:.4f}`. The
earlier claim that the largest regression errors concentrate near the boundary
was incorrect; only classification error concentrates there.

![Stability boundary errors](figures/stability_boundary_errors.png)

## Classifier-regressor agreement

Agreement compares the predicted label of each classifier with the class implied
by each regressor's sign rule (unstable iff predicted `stab > 0`). The dummy
baseline models agree trivially because they predict a single class or the
global mean, so they are excluded from the aggregate summary but kept in the
table.

Across the {len(non_dummy_agreement)} non-dummy classifier-regressor pairs the mean agreement is {agreement_mean:.4f} (range {agreement_min:.4f}-{agreement_max:.4f}).

| Classifier | Regressor | Disagreements | Agreement rate |
| --- | --- | ---: | ---: |
{agreement_rows}

### Disagreement performance (post-hoc)

On records where the classifier label and the regressor sign rule disagree,
both accuracies are reported against the held-out `stabf` label. Since the two
predictions are opposite on those records, the two correct counts sum to the
number of disagreements.

| Classifier | Regressor | Disagreements | Classifier accuracy | Regressor accuracy |
| --- | --- | ---: | ---: | ---: |
{disagreement_rows}

For the Random Forest pair, disagreements number {int(rf_dis['n_disagree'])}:
the classifier is correct on {rf_dis['classifier_accuracy_on_disagreements']:.4f}
of them and the regressor sign rule on
{rf_dis['regressor_accuracy_on_disagreements']:.4f}. This is a diagnostic
description, not a reason to prefer either output as ground truth.

![Classifier-regressor agreement](figures/classifier_regressor_agreement.png)

## Feature importance

Permutation importance is measured on the held-out records with
`{PERMUTATION_REPEATS}` repeats and `random_state=42`. Native impurity importance
(tree and forest models) and absolute linear coefficients (linear models) are
also recorded. Importance is interpretative only: no feature was removed,
reweighted, or selected from these values.

| Task | Top features by mean permutation importance (non-dummy models) |
| --- | --- |
{top_feature_rows}

`p1` is retained in the 12-feature representation even though it is
algebraically redundant with `p2`, `p3`, and `p4`. Because all `p2`-`p4` are
negative, `p1 = -(p2 + p3 + p4)` is an exact linear combination: the 12 feature
columns have rank 11 (rank {design_rank} for the 13-column design including an
intercept, condition number {design_condition:.3e}). Individual power
coefficients are therefore not separately identifiable. Correlated power
features share permutation-importance credit, permutation can create
unrealistic feature combinations, and impurity importance favours
high-cardinality continuous features. Native `absolute_coefficient` values in
`test_feature_importance.csv` mix scales: the logistic regression coefficients
are on the pipeline's standardized scale while linear regression coefficients
are raw input-unit coefficients.

Linear Regression coefficients, raw versus standardized (standardized = raw
coefficient × feature SD / target SD):

| Feature | Raw coefficient (stab per input unit) | Feature SD | Standardized coefficient |
| --- | ---: | ---: | ---: |
{coefficient_rows}

![Feature importance](figures/test_feature_importance.png)

## Simulation sampling structure and consumer permutation sensitivity (post-hoc verification)

The {test_row_count:,} held-out rows are drawn from the 10,000-row simulated
dataset generated with fixed simulation constants (2 s averaging time,
8 s^-2 coupling strength, 0.1 s^-1 damping). The sampling design is stratified
rather than simple i.i.d. random sampling: for each of the 11 free inputs,
binning the 10,000 values into 10,000 equal-width strata over the documented
range gives one value in every stratum (minimum {min_covered_strata:,} covered
strata; at most {max_rows_per_stratum} row(s) per stratum), with maximum
one-sample Kolmogorov-Smirnov distance from Uniform(low, high) of
{max_ks:.4f}. Pairwise correlations between the free inputs are small (maximum
absolute Pearson {max_abs_pearson_correlation:.4f}, Spearman
{max_abs_spearman_correlation:.4f}), and lag-1 autocorrelations are at most
{max_abs_lag1:.4f} in magnitude, so rows have no serial ordering. Consumer 2-4
marginal means are nearly identical (tau means
{tau_means.min():.6f} to {tau_means.max():.6f}, p means
{p_means.min():.6f} to {p_means.max():.6f}, g means
{g_means.min():.6f} to {g_means.max():.6f}). The simulation's four-node star
treats consumers 2-4 symmetrically, so permuting consumer labels (tau, p, g
jointly) should not change the underlying physical stability. Because each
free input is stratified, the naive i.i.d. percentile bootstrap confidence
intervals above are descriptive approximations rather than exact sampling
intervals.

Frozen-model sensitivity to all six consumer-column permutations:

| Task | Model | Mean abs change | Max abs change | Mean label flip rate | Mean sign flip rate |
| --- | --- | ---: | ---: | ---: | ---: |
{permutation_rows}

For the Random Forest classifier the mean label flip rate across permutations is
{rf_perm['label_flip_rate']:.4f} (mean probability shift
{rf_perm['mean_abs_change']:.4f}); for the Random Forest Regressor the mean
absolute `stab` change is {rf_reg_perm['mean_abs_change']:.5f} (max
{rf_reg_perm['max_abs_change']:.5f}, sign flip rate
{rf_reg_perm['sign_flip_rate']:.4f}). The fitted models are not permutation
invariant, so individual consumer indices should not be given physical
interpretation; this is a documented limitation of a coordinate-wise model on
exchangeable simulated consumers.

## Interpretation and limitations

- The dataset is generated by a four-node star-system simulation with fixed
  parameters, not by measurements from a real power grid. The target and
  features are simulated; results do not transfer to real grid operations.
- This is a single evaluation of already-selected pipelines. Selection happened
  on training-only CV in Stage 1; all additional diagnostics here are post-hoc
  descriptions of the frozen test predictions and were not used to choose
  anything.
- A near-zero mean residual is not evidence of unbiased conditional prediction;
  the conditional diagnostics show systematic bias for the Random Forest
  Regressor and near-zero linear correlation for Linear Regression.
- The boundary band is a fixed analysis definition; moving it changes the size
  of the diagnostic groups but not the model outputs. Classification error is
  concentrated inside the band; regression MAE is not.
- Raw linear coefficients are unit-dependent; standardized coefficients are
  reported separately. Power features are exactly collinear (`p1` is redundant)
  and correlated, so individual power coefficients and feature-importance
  rankings are unstable and should not be read as physical effects.
- The simulated consumers are exchangeable, but the fitted models are sensitive
  to permuting consumer columns; predictions depend on arbitrary consumer
  indexing.
- The 11 free inputs follow a stratified uniform design (one value per 1/10,000
  range stratum) rather than simple i.i.d. random sampling; naive percentile
  bootstrap intervals resample rows as i.i.d. and are descriptive only.
- Uncalibrated unstable scores mean the classifier probabilities are not
  presented as calibrated risks; Brier/ECE diagnostics describe this limitation.
- Ranking metrics assume the saved pipelines and pinned dependency versions in
  `requirements.txt`. Regenerating artifacts with a different environment can
  change the last digits.

## Reproduction

```powershell
.venv\\Scripts\\python.exe scripts\\evaluate_models.py
.venv\\Scripts\\python.exe -m pytest
```

Numerical results are stored in
`test_classification_metrics.csv`, `test_regression_metrics.csv`,
`test_feature_importance.csv`, `test_residual_summary.csv`,
`test_boundary_analysis.csv`, `test_agreement_matrix.csv`,
`test_classification_diagnostics.csv`, `test_calibration_bins.csv`,
`test_metric_confidence_intervals.csv`, `test_disagreement_performance.csv`,
`test_residual_conditional.csv`, `test_regression_error_location.csv`,
`test_linear_coefficients.csv`, `test_consumer_permutation.csv`, and
`test_simulation_structure.csv`. Machine-readable metadata, including artifact
and result checksums, is in [`evaluation_metadata.json`](evaluation_metadata.json).
"""


def main() -> None:
    start = time.perf_counter()
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    model_metadata = load_model_metadata()
    if model_metadata["stage"] != "stage_1":
        raise ValueError("Expected Stage 1 model metadata as evaluation input.")
    if model_metadata["split"]["held_out_test_used_for_training_or_selection"]:
        raise ValueError("Stage 1 metadata indicates test leakage.")

    df_test, y_class, y_regression, split_metadata = load_test_partition()
    if len(df_test) != split_metadata["test_size"]:
        raise ValueError("Test partition size does not match the frozen metadata.")
    stab_values = df_test[REGRESSION_TARGET].to_numpy(dtype=float)
    test_class_counts = (
        df_test[CLASSIFICATION_TARGET]
        .value_counts()
        .reindex(["stable", "unstable"])
        .astype(int)
        .to_dict()
    )

    pipelines = load_saved_pipelines(model_metadata)
    metrics, class_predictions, regression_predictions = collect_metrics(
        pipelines, model_metadata, df_test[FEATURE_COLUMNS], y_class, y_regression
    )
    importance = collect_importance(
        pipelines, df_test[FEATURE_COLUMNS], y_class, y_regression
    )
    boundary = collect_boundary(
        stab_values, y_class, y_regression, class_predictions, regression_predictions
    )
    agreement = agreement_table(class_predictions, regression_predictions)
    residuals = collect_residuals(stab_values, y_regression, regression_predictions)

    classification, regression = metrics["classification"], metrics["regression"]
    best_classifier = classification.sort_values(
        ["macro_f1", "balanced_accuracy"], ascending=False
    ).iloc[0]["model"]
    best_regressor = regression.sort_values(["rmse", "mae"]).iloc[0]["model"]

    # Post-hoc diagnostics from the same frozen predictions. Nothing is trained,
    # tuned, or selected from these measurements.
    classification_diagnostics, calibration_bins, interval_rows = (
        collect_classification_diagnostics(
            pipelines, model_metadata, df_test[FEATURE_COLUMNS], y_class
        )
    )
    residual_conditional, error_location, regression_intervals = (
        collect_regression_diagnostics(
            pipelines,
            model_metadata,
            df_test[FEATURE_COLUMNS],
            stab_values,
            y_regression,
        )
    )
    interval_rows.extend(regression_intervals)
    confidence_intervals = pd.DataFrame(interval_rows)
    disagreement = disagreement_performance_table(
        class_predictions, regression_predictions, y_class
    )
    linear_model_metadata = next(
        entry
        for entry in model_metadata["regression"]["selected_by_model"]
        if entry["model"] == "linear_regression"
    )
    linear_coefficients = linear_coefficient_table(
        pipelines["regression"]["linear_regression"],
        df_test[FEATURE_COLUMNS],
        y_regression,
    )
    linear_coefficients.insert(
        0, "display_name", linear_model_metadata["display_name"]
    )
    consumer_permutation = consumer_permutation_table(
        pipelines["classification"],
        pipelines["regression"],
        df_test[FEATURE_COLUMNS],
    )
    full_features = extract_features(load_raw_dataset())
    simulation_structure = simulation_structure_table(full_features)
    design = np.column_stack(
        [full_features.to_numpy(dtype=float), np.ones(len(full_features))]
    )
    design_rank = int(np.linalg.matrix_rank(design))
    design_condition = float(np.linalg.cond(design))
    free_columns = simulation_structure.loc[
        simulation_structure["documented_low"].notna(), "feature"
    ].tolist()
    pearson = full_features[free_columns].corr().to_numpy(copy=True)
    np.fill_diagonal(pearson, 0.0)
    spearman = (
        full_features[free_columns].corr(method="spearman").to_numpy(copy=True)
    )
    np.fill_diagonal(spearman, 0.0)
    max_abs_pearson_correlation = float(np.max(np.abs(pearson)))
    max_abs_spearman_correlation = float(np.max(np.abs(spearman)))

    classification.to_csv(
        REPORTS_DIR / "test_classification_metrics.csv",
        index=False,
        float_format="%.8f",
    )
    regression.to_csv(
        REPORTS_DIR / "test_regression_metrics.csv", index=False, float_format="%.8f"
    )
    importance.to_csv(
        REPORTS_DIR / "test_feature_importance.csv", index=False, float_format="%.8f"
    )
    residuals.to_csv(
        REPORTS_DIR / "test_residual_summary.csv", index=False, float_format="%.8f"
    )
    boundary.to_csv(
        REPORTS_DIR / "test_boundary_analysis.csv", index=False, float_format="%.8f"
    )
    agreement.to_csv(
        REPORTS_DIR / "test_agreement_matrix.csv", index=False, float_format="%.8f"
    )
    classification_diagnostics.to_csv(
        REPORTS_DIR / "test_classification_diagnostics.csv",
        index=False,
        float_format="%.8f",
    )
    calibration_bins.to_csv(
        REPORTS_DIR / "test_calibration_bins.csv",
        index=False,
        float_format="%.8f",
    )
    confidence_intervals.to_csv(
        REPORTS_DIR / "test_metric_confidence_intervals.csv",
        index=False,
        float_format="%.8f",
    )
    disagreement.to_csv(
        REPORTS_DIR / "test_disagreement_performance.csv",
        index=False,
        float_format="%.8f",
    )
    residual_conditional.to_csv(
        REPORTS_DIR / "test_residual_conditional.csv",
        index=False,
        float_format="%.8f",
    )
    error_location.to_csv(
        REPORTS_DIR / "test_regression_error_location.csv",
        index=False,
        float_format="%.8f",
    )
    linear_coefficients.to_csv(
        REPORTS_DIR / "test_linear_coefficients.csv",
        index=False,
        float_format="%.8e",
    )
    consumer_permutation.to_csv(
        REPORTS_DIR / "test_consumer_permutation.csv",
        index=False,
        float_format="%.8f",
    )
    simulation_structure.to_csv(
        REPORTS_DIR / "test_simulation_structure.csv",
        index=False,
        float_format="%.8f",
    )

    make_classification_figure(
        classification, FIGURES_DIR / "test_classification_metrics.png"
    )
    make_regression_figure(regression, FIGURES_DIR / "test_regression_metrics.png")
    make_confusion_figure(
        classification, FIGURES_DIR / "classification_confusion_matrices.png"
    )
    make_importance_figure(importance, FIGURES_DIR / "test_feature_importance.png")
    best_predictions = regression_predictions[str(best_regressor)]
    make_residual_figure(
        stab_values,
        y_regression,
        best_predictions,
        display_name_of(regression, best_regressor),
        FIGURES_DIR / "regression_residuals.png",
    )
    make_boundary_figure(boundary, FIGURES_DIR / "stability_boundary_errors.png")
    make_agreement_figure(agreement, FIGURES_DIR / "classifier_regressor_agreement.png")

    report = build_report(
        classification=classification,
        regression=regression,
        boundary=boundary,
        agreement=agreement,
        residuals=residuals,
        importance=importance,
        classification_diagnostics=classification_diagnostics,
        calibration_bins=calibration_bins,
        confidence_intervals=confidence_intervals,
        disagreement=disagreement,
        residual_conditional=residual_conditional,
        error_location=error_location,
        linear_coefficients=linear_coefficients,
        consumer_permutation=consumer_permutation,
        simulation_structure=simulation_structure,
        design_rank=design_rank,
        design_condition=design_condition,
        max_abs_pearson_correlation=max_abs_pearson_correlation,
        max_abs_spearman_correlation=max_abs_spearman_correlation,
        test_row_count=int(len(df_test)),
        test_class_counts={k: int(v) for k, v in test_class_counts.items()},
        best_classifier=best_classifier,
        best_regressor=best_regressor,
        split_metadata=split_metadata,
    )
    EVALUATION_REPORT_PATH.write_text(report, encoding="utf-8")

    package_versions = {
        package: package_metadata.version(package) for package in DEPENDENCIES
    }
    classification_records = classification.to_dict(orient="records")
    regression_records = regression.to_dict(orient="records")
    non_dummy_agreement = agreement.loc[
        ~agreement["classifier"].str.startswith("dummy")
        & ~agreement["regressor"].str.startswith("dummy")
    ]
    metadata = {
        "stage": "stage_2a",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "protocol": {
            "evaluation_scope": "single final held-out test evaluation",
            "test_rows_used": int(len(df_test)),
            "test_rows_used_for_training_or_selection": False,
            "models_retrained": False,
            "hyperparameters_changed": False,
            "decision_thresholds_changed": False,
            "dataset_or_split_modified": False,
            "models_evaluated": int(len(classification) + len(regression)),
            "classification_models": int(len(classification)),
            "regression_models": int(len(regression)),
            "positive_class": "unstable",
            "boundary_band": float(BOUNDARY_BAND),
            "boundary_definition": (
                "analysis-only band of |stab| <= BOUNDARY_BAND around the "
                "zero decision boundary; not a model threshold"
            ),
            "permutation_importance_repeats": PERMUTATION_REPEATS,
            "permutation_importance_random_state": 42,
        },
        "test_set": {
            "n_records": int(len(df_test)),
            "class_counts": {k: int(v) for k, v in test_class_counts.items()},
            "split_indices_sha256": split_metadata["split_indices_sha256"],
            "split_metadata_sha256": sha256_file(SPLIT_METADATA_PATH),
            "dataset_sha256": EXPECTED_RAW_CSV_SHA256,
            "boundary_records": int(
                boundary.loc[boundary["task"] == "classification", "n_boundary"].iloc[0]
            ),
        },
        "model_artifacts_verified": {
            entry["model"]: entry["artifact"]["sha256"]
            for task in ("classification", "regression")
            for entry in model_metadata[task]["selected_by_model"]
        },
        "classification": {
            "best_model_family": str(best_classifier),
            "selection_reference": "Stage 1 training-CV macro F1",
            "metrics": classification_records,
        },
        "regression": {
            "best_model_family": str(best_regressor),
            "selection_reference": "Stage 1 training-CV RMSE",
            "metrics": regression_records,
        },
        "feature_importance": {
            "methods": ["impurity", "absolute_coefficient", "permutation"],
            "rows": int(len(importance)),
        },
        "boundary_analysis": {
            "band": float(BOUNDARY_BAND),
            "records": int(
                boundary.loc[boundary["task"] == "classification", "n_boundary"].iloc[0]
            ),
            "rows": int(len(boundary)),
        },
        "agreement": {
            "pairs": int(len(agreement)),
            "pairs_non_dummy": int(len(non_dummy_agreement)),
            "mean_agreement_all_pairs": float(agreement["agreement_rate"].mean()),
            "mean_agreement_non_dummy": float(
                non_dummy_agreement["agreement_rate"].mean()
            ),
            "min_agreement_non_dummy": float(
                non_dummy_agreement["agreement_rate"].min()
            ),
            "max_agreement_non_dummy": float(
                non_dummy_agreement["agreement_rate"].max()
            ),
        },
        "post_hoc_diagnostics": {
            "description": (
                "Descriptive test-set diagnostics computed from the same frozen "
                "models and predictions; not used for training, tuning, or model "
                "selection."
            ),
            "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
            "bootstrap_random_state": 42,
            "brier_scores": {
                row["model"]: float(row["brier_score"])
                for _, row in classification_diagnostics.iterrows()
            },
            "ece_10bin": {
                row["model"]: float(row["ece_10bin"])
                for _, row in classification_diagnostics.iterrows()
            },
            "residual_prediction_correlation": {
                row["model"]: (
                    None
                    if pd.isna(row["residual_prediction_correlation"])
                    else float(row["residual_prediction_correlation"])
                )
                for _, row in residual_conditional.iterrows()
            },
            "regression_error_location": {
                "random_forest_regressor": {
                    key: (
                        bool(error_location.loc[error_location["model"] == "random_forest_regressor", key].iloc[0])
                        if key == "largest_error_inside_band"
                        else float(error_location.loc[error_location["model"] == "random_forest_regressor", key].iloc[0])
                    )
                    for key in (
                        "mae_inside",
                        "mae_outside",
                        "top10_share_inside_band",
                        "largest_error_inside_band",
                    )
                }
            },
            "design_rank_with_intercept": design_rank,
            "design_columns_with_intercept": int(design.shape[1]),
            "design_condition_number": design_condition,
            "consumer_permutation": {
                "permutations": 6,
                "random_forest_label_flip_rate": float(
                    consumer_permutation.loc[
                        (consumer_permutation["task"] == "classification")
                        & (consumer_permutation["model"] == "random_forest"),
                        "label_flip_rate",
                    ].mean()
                ),
                "random_forest_regressor_mean_abs_change": float(
                    consumer_permutation.loc[
                        (consumer_permutation["task"] == "regression")
                        & (consumer_permutation["model"] == "random_forest_regressor"),
                        "mean_abs_change",
                    ].mean()
                ),
            },
            "sampling_structure": {
                "design": (
                    "stratified uniform design: one value per equal-width range "
                    "stratum per free input, not simple i.i.d. random sampling"
                ),
                "rows": int(len(full_features)),
                "free_inputs": int(len(free_columns)),
                "min_covered_strata": int(
                    simulation_structure.loc[
                        simulation_structure["covered_strata"].notna(),
                        "covered_strata",
                    ].min()
                ),
                "max_rows_per_stratum": int(
                    simulation_structure.loc[
                        simulation_structure["max_rows_per_stratum"].notna(),
                        "max_rows_per_stratum",
                    ].max()
                ),
                "max_ks_uniform_distance": float(
                    simulation_structure["ks_uniform_distance"].max()
                ),
                "max_abs_pearson_correlation": max_abs_pearson_correlation,
                "max_abs_spearman_correlation": max_abs_spearman_correlation,
                "max_abs_lag1_autocorrelation": float(
                    simulation_structure.loc[
                        simulation_structure["ks_uniform_distance"].notna(),
                        "lag1_autocorrelation",
                    ]
                    .abs()
                    .max()
                ),
            },
        },
        "result_files": {
            relative_path(REPORTS_DIR / name): sha256_file(REPORTS_DIR / name)
            for name in RESULT_FILES
        },
        "figure_files": {
            relative_path(FIGURES_DIR / name): sha256_file(FIGURES_DIR / name)
            for name in FIGURE_FILES
        },
        "report": {
            "path": relative_path(EVALUATION_REPORT_PATH),
            "sha256": sha256_file(EVALUATION_REPORT_PATH),
        },
        "environment": {
            "python_version": platform.python_version(),
            "python_implementation": platform.python_implementation(),
            "platform": platform.platform(),
            "machine": platform.machine(),
            "cpu_count": os.cpu_count(),
            "cpu_only": True,
            "dependency_versions": package_versions,
        },
        "execution_times_seconds": {
            "script_total": float(time.perf_counter() - start),
        },
        "held_out_test_evaluated": True,
    }
    EVALUATION_METADATA_PATH.write_text(
        json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )

    print("Stage 2A evaluation complete (single held-out test evaluation).")
    print(f"  Test records: {len(df_test):,} "
          f"(stable {test_class_counts['stable']:,}, unstable {test_class_counts['unstable']:,})")
    print(f"  Classification: {len(classification)} models; best macro F1: {best_classifier}")
    print(f"  Regression: {len(regression)} models; best RMSE: {best_regressor}")
    print(f"  Report: {EVALUATION_REPORT_PATH}")
    print(f"  Metadata: {EVALUATION_METADATA_PATH}")


def display_name_of(frame: pd.DataFrame, model_name: str) -> str:
    """Return the display label recorded for a model family."""
    return str(frame.loc[frame["model"] == model_name, "display_name"].iloc[0])


if __name__ == "__main__":
    main()
