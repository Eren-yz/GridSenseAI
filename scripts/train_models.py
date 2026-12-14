"""Train and compare classification and regression models using training CV only."""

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
    CLASSIFICATION_TARGET,
    CLASS_ENCODING,
    CV_FOLDS,
    DATASET_DOI,
    DATASET_DOWNLOAD_URL,
    DATASET_LICENSE,
    DATASET_SOURCE_URL,
    DATASET_TITLE,
    EXPECTED_RAW_CSV_SHA256,
    EXPECTED_RAW_ZIP_SHA256,
    FEATURE_COLUMNS,
    FIGURES_DIR,
    MODEL_METADATA_PATH,
    MODELS_DIR,
    POSITIVE_CLASS,
    RANDOM_STATE,
    RAW_CSV_PATH,
    RAW_ZIP_PATH,
    REGRESSION_TARGET,
    REPORTS_DIR,
    SPLIT_INDICES_PATH,
    SPLIT_METADATA_PATH,
    TARGET_COLUMNS,
    TEST_SIZE,
)  # noqa: E402
from gridsense.data import (  # noqa: E402
    encode_classification_target,
    extract_features,
    load_raw_dataset,
    sha256_file,
)  # noqa: E402
from gridsense.models import (  # noqa: E402
    CLASSIFICATION_FIXED_PARAMS,
    REGRESSION_FIXED_PARAMS,
    build_classifier,
    build_regressor,
    classification_grid,
    regression_grid,
)  # noqa: E402
from gridsense.splitting import (  # noqa: E402
    load_split_artifacts,
    make_cv_folds,
)  # noqa: E402
from gridsense.training import (  # noqa: E402
    CLASSIFICATION_METRICS,
    REGRESSION_METRICS,
    format_params,
    run_classification_cv,
    run_regression_cv,
    select_best_configuration,
    summarize_cv,
)  # noqa: E402

CLASSIFICATION_DISPLAY = {
    "dummy_classifier": "Dummy Classifier",
    "logistic_regression": "Logistic Regression",
    "decision_tree": "Decision Tree",
    "knn": "K-Nearest Neighbors",
    "random_forest": "Random Forest",
}
REGRESSION_DISPLAY = {
    "dummy_regressor": "Dummy Regressor",
    "linear_regression": "Linear Regression",
    "random_forest_regressor": "Random Forest Regressor",
}
DEPENDENCIES = (
    "numpy",
    "pandas",
    "scikit-learn",
    "matplotlib",
    "seaborn",
    "pytest",
    "joblib",
)
def relative_path(path: Path) -> str:
    return path.relative_to(PROJECT_ROOT).as_posix()


def collect_candidate_results(
    X: pd.DataFrame,
    y: pd.Series,
    folds: list[tuple[np.ndarray, np.ndarray]],
    *,
    task: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate every small-grid candidate on the same folds."""
    if task == "classification":
        grid = classification_grid()
        runner = run_classification_cv
        metrics = CLASSIFICATION_METRICS
    elif task == "regression":
        grid = regression_grid()
        runner = run_regression_cv
        metrics = REGRESSION_METRICS
    else:
        raise ValueError(f"Unknown task: {task}")

    frames = []
    for model_name, configurations in grid.items():
        for index, params in enumerate(configurations, start=1):
            candidate_id = f"c{index:02d}"
            pipeline = (
                build_classifier(model_name, params)
                if task == "classification"
                else build_regressor(model_name, params)
            )
            fold_frame = runner(pipeline, X, y, folds)
            fold_frame.insert(0, "model", model_name)
            fold_frame.insert(1, "candidate_id", candidate_id)
            fold_frame.insert(2, "params_json", json.dumps(params, sort_keys=True))
            frames.append(fold_frame)

    fold_results = pd.concat(frames, ignore_index=True)
    summary = summarize_cv(fold_results, metrics)
    return fold_results, summary


def best_entry(entries: list[dict], metric: str, maximize: bool) -> dict:
    """Return the best class entry by mean metric, lower std, then model name."""
    def sort_key(entry: dict) -> tuple:
        mean = entry["cv_metrics"][metric]["mean"]
        std = entry["cv_metrics"][metric]["std"]
        return ((-mean if maximize else mean), std, entry["model"])

    return min(entries, key=sort_key)


def refit_selected(
    task: str, model_name: str, row: pd.Series, X: pd.DataFrame, y: pd.Series
) -> dict:
    """Refit the chosen configuration on all training rows and save the pipeline."""
    params = json.loads(row["params_json"])
    if task == "classification":
        pipeline = build_classifier(model_name, params)
        metrics = CLASSIFICATION_METRICS
        fixed_params = CLASSIFICATION_FIXED_PARAMS[model_name]
    else:
        pipeline = build_regressor(model_name, params)
        metrics = REGRESSION_METRICS
        fixed_params = REGRESSION_FIXED_PARAMS[model_name]

    start = time.perf_counter()
    pipeline.fit(X, y)
    refit_seconds = time.perf_counter() - start

    artifact_path = MODELS_DIR / f"{model_name}.joblib"
    joblib.dump(pipeline, artifact_path, compress=3)

    return {
        "model": model_name,
        "display_name": (
            CLASSIFICATION_DISPLAY.get(model_name)
            if task == "classification"
            else REGRESSION_DISPLAY.get(model_name)
        ),
        "candidate_id": str(row["candidate_id"]),
        "params": params,
        "fixed_params": dict(fixed_params),
        "model_class": type(pipeline.named_steps["model"]).__name__,
        "pipeline_steps": list(pipeline.named_steps),
        "cv_metrics": {
            metric: {
                "mean": float(row[f"{metric}_mean"]),
                "std": float(row[f"{metric}_std"]),
            }
            for metric in metrics
        },
        "cv_fold_count": int(row["fold_count"]),
        "cv_fit_seconds_total": float(row["fit_seconds_total"]),
        "refit_seconds": float(refit_seconds),
        "artifact": {
            "path": relative_path(artifact_path),
            "sha256": sha256_file(artifact_path),
            "size_bytes": int(artifact_path.stat().st_size),
        },
    }


def select_models(
    summary: pd.DataFrame,
    task: str,
    X: pd.DataFrame,
    y: pd.Series,
    model_order: list[str],
) -> tuple[list[dict], str, str]:
    """Select the best configuration for each model family and refit it."""
    if task == "classification":
        metric, maximize = "macro_f1", True
    else:
        metric, maximize = "rmse", False

    entries = []
    for model_name in model_order:
        family = summary.loc[summary["model"] == model_name]
        selected_row = select_best_configuration(family, metric, maximize=maximize)
        entries.append(refit_selected(task, model_name, selected_row, X, y))
    best = best_entry(entries, metric, maximize)
    return entries, metric, best["model"]


def mean_std(metric_entry: dict, digits: int = 4) -> str:
    return f"{metric_entry['mean']:.{digits}f} ± {metric_entry['std']:.{digits}f}"


def make_classification_comparison(entries: list[dict], path: Path) -> None:
    ordered = sorted(
        entries, key=lambda entry: entry["cv_metrics"]["macro_f1"]["mean"], reverse=True
    )
    labels = [entry["display_name"] for entry in ordered]
    means = [entry["cv_metrics"]["macro_f1"]["mean"] for entry in ordered]
    stds = [entry["cv_metrics"]["macro_f1"]["std"] for entry in ordered]
    fig, ax = plt.subplots(figsize=(8.5, 4.3))
    positions = np.arange(len(labels))
    ax.barh(positions, means, xerr=stds, color="#3B7EA1", alpha=0.85, capsize=3)
    ax.set_yticks(positions, labels)
    ax.invert_yaxis()
    ax.set_xlabel("5-fold CV macro F1 (mean +/- 1 std)")
    ax.set_title("Classification model comparison (training CV only)")
    ax.set_xlim(0.0, 1.05)
    for position, mean in zip(positions, means):
        ax.text(mean + 0.01, position, f"{mean:.4f}", va="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def make_regression_comparison(entries: list[dict], path: Path) -> None:
    ordered = sorted(entries, key=lambda entry: entry["cv_metrics"]["rmse"]["mean"])
    labels = [entry["display_name"] for entry in ordered]
    means = [entry["cv_metrics"]["rmse"]["mean"] for entry in ordered]
    stds = [entry["cv_metrics"]["rmse"]["std"] for entry in ordered]
    fig, ax = plt.subplots(figsize=(8.5, 3.6))
    positions = np.arange(len(labels))
    ax.barh(positions, means, xerr=stds, color="#D1495B", alpha=0.85, capsize=3)
    ax.set_yticks(positions, labels)
    ax.invert_yaxis()
    ax.set_xlabel("5-fold CV RMSE (mean +/- 1 std)")
    ax.set_title("Regression model comparison (training CV only)")
    for position, mean in zip(positions, means):
        ax.text(mean, position, f" {mean:.4f}", va="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def build_report(
    *,
    entries_by_task: dict[str, list[dict]],
    best_by_task: dict[str, str],
    cv_wall_seconds: dict[str, float],
    classification_counts: dict[str, int],
    regression_counts: dict[str, int],
    split_metadata: dict,
    cv_method: str,
    fold_count: int,
    figures: dict[str, str],
) -> str:
    classification_entries = entries_by_task["classification"]
    regression_entries = entries_by_task["regression"]

    def classification_row(entry: dict) -> str:
        metrics = entry["cv_metrics"]
        cells = [
            entry["display_name"],
            format_params(entry["params"]),
            mean_std(metrics["accuracy"]),
            mean_std(metrics["balanced_accuracy"]),
            mean_std(metrics["macro_f1"]),
            mean_std(metrics["unstable_precision"]),
            mean_std(metrics["unstable_recall"]),
            mean_std(metrics["roc_auc"]),
            mean_std(metrics["average_precision"]),
        ]
        return "| " + " | ".join(cells) + " |"

    def regression_row(entry: dict) -> str:
        metrics = entry["cv_metrics"]
        cells = [
            entry["display_name"],
            format_params(entry["params"]),
            mean_std(metrics["mae"]),
            mean_std(metrics["rmse"]),
            mean_std(metrics["r2"]),
        ]
        return "| " + " | ".join(cells) + " |"

    def entry_lookup(entries: list[dict], family: str) -> dict:
        return next(entry for entry in entries if entry["model"] == family)

    clf_best = entry_lookup(classification_entries, best_by_task["classification"])
    reg_best = entry_lookup(regression_entries, best_by_task["regression"])

    artifact_rows = []
    runtime_rows = []
    for entry in classification_entries + regression_entries:
        artifact_rows.append(
            f"| `{entry['artifact']['path']}` | {entry['display_name']} | "
            f"{' -> '.join(entry['pipeline_steps'])} | "
            f"`{entry['artifact']['sha256']}` |"
        )
        runtime_rows.append(
            f"| {entry['display_name']} | {entry['cv_fit_seconds_total']:.3f} | "
            f"{entry['refit_seconds']:.3f} |"
        )

    classification_lines = "\n".join(
        classification_row(entry) for entry in classification_entries
    )
    regression_lines = "\n".join(
        regression_row(entry) for entry in regression_entries
    )
    artifact_lines = "\n".join(artifact_rows)
    runtime_lines = "\n".join(runtime_rows)

    report = f"""# GridSense AI - Stage 1 Model Training Report

## Scope

This report covers CPU-only model training for the simulation-based UCI
Electrical Grid Stability dataset (DOI `{DATASET_DOI}`, license {DATASET_LICENSE}).
All metrics below are **training-side cross-validation** results. The frozen
held-out test set was not used for fitting, preprocessing, selection, or
evaluation.

## Leakage controls

- Inputs are exactly the original 12 physical features in fixed order:
  `{", ".join(FEATURE_COLUMNS)}`.
- Classification uses only `stabf` as the target and never includes `stab`.
- Regression uses only `stab` as the target and never includes `stabf`.
- Target columns are excluded from extraction and never enter preprocessing.
- `stable = 0`, `unstable = 1`; unstable is the positive classification class.
- Raw CSV SHA-256: `{EXPECTED_RAW_CSV_SHA256}`; the loader verifies it.
- `p1` is retained even though it is algebraically redundant (`p1 + p2 + p3 + p4 = 0`).

## Validation protocol

- Model selection uses only the {split_metadata['train_size']:,} training rows.
- The identical {fold_count}-fold {cv_method} split assignments are reused for
  every classification and regression candidate. Folds are stratified by `stabf`
  and generated with `random_state={RANDOM_STATE}`.
- Small hyperparameter grids are evaluated with the same folds. StandardScaler
  is fitted **inside** the Logistic Regression and KNN pipelines; it is never
  fitted on validation folds or on the held-out test rows.
- Per-model configuration selection and the overall model-family comparison use
  mean macro F1 for classification (higher is better) and mean RMSE for regression
  (lower is better). Ties are broken by lower fold standard deviation and then
  candidate order.
- Reported spread is the sample standard deviation across 5 folds (`ddof=1`).
- Full candidate-level results are in:
  [classification_cv_results.csv](classification_cv_results.csv),
  [classification_cv_folds.csv](classification_cv_folds.csv),
  [regression_cv_results.csv](regression_cv_results.csv), and
  [regression_cv_folds.csv](regression_cv_folds.csv).

## Classification results (training CV only)

| Model | Tuned hyperparameters | Accuracy | Balanced accuracy | Macro F1 | Unstable precision | Unstable recall | ROC-AUC | Average precision |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
{classification_lines}

**Best classifier by mean CV macro F1:** **{clf_best['display_name']}**
({format_params(clf_best['params'])}; macro F1
{mean_std(clf_best['cv_metrics']['macro_f1'])}).

![Classification model comparison]({figures['classification']})

## Regression results (training CV only)

| Model | Tuned hyperparameters | MAE | RMSE | R² |
| --- | --- | ---: | ---: | ---: |
{regression_lines}

**Best regressor by mean CV RMSE:** **{reg_best['display_name']}**
({format_params(reg_best['params'])}; RMSE {mean_std(reg_best['cv_metrics']['rmse'])}).

![Regression model comparison]({figures['regression']})

## Selected models and persistence

The best configuration for each model family was refit on all training rows and
saved as a complete pipeline. All {len(classification_entries) + len(regression_entries)} artifacts use joblib and retain their
preprocessing steps.

| Artifact | Model family | Pipeline steps | SHA-256 |
| --- | --- | --- | --- |
{artifact_lines}

Feature schema, feature order, fixed and tuned hyperparameters, dataset
checksums, split metadata, random seeds, dependency versions, execution times,
CV summaries, and artifact checksums are recorded in
[model_metadata.json](../models/model_metadata.json).

## Execution times

| Model family | CV sum of fold fit times (s) | Full-train refit (s) |
| --- | ---: | ---: |
{runtime_lines}

Wall-clock classification CV search: **{cv_wall_seconds['classification']:.2f} s**
({classification_counts['candidates']} candidates x {fold_count} folds).
Wall-clock regression CV search: **{cv_wall_seconds['regression']:.2f} s**
({regression_counts['candidates']} candidates x {fold_count} folds). The
full-train refit times are listed in the table above and are not part of the
CV-search wall-clock times. Total script runtime is recorded in the metadata.

## Reproducibility

Random seeds: split `{RANDOM_STATE}`, CV `{RANDOM_STATE}`, and estimators
`{RANDOM_STATE}`. The retained dataset, pinned dependencies, frozen split
indices, and saved pipelines make the workflow reproducible on CPU. Run:

```powershell
.venv\\Scripts\\python.exe scripts\\acquire_dataset.py
.venv\\Scripts\\python.exe scripts\\audit_dataset.py
.venv\\Scripts\\python.exe scripts\\train_models.py
.venv\\Scripts\\python.exe -m pytest
```

## Limitations

The dataset is generated by a four-node star-system simulation with fixed
parameters, not by measurements from a real power grid. These results do not
establish real-world stability prediction or deployment reliability. The
reported CV scores are selection CV scores: choosing hyperparameters and
model families on the same folds can make them mildly optimistic. A future stage
should perform one final evaluation on the frozen test set. No neural networks,
custom simulators, external APIs, or new datasets were used. Stage 1 ends here;
no Streamlit interface or GitHub publication is included.
"""
    return report


def main() -> None:
    start = time.perf_counter()
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    df = load_raw_dataset()
    train_idx, test_idx, split_metadata = load_split_artifacts()
    if split_metadata["dataset_sha256"] != EXPECTED_RAW_CSV_SHA256:
        raise ValueError("Split metadata does not match the verified raw CSV checksum.")
    if len(train_idx) + len(test_idx) != len(df):
        raise ValueError("Split indices do not cover the dataset.")

    df_train = df.iloc[train_idx].reset_index(drop=True)
    X_train = extract_features(df_train)
    y_class = encode_classification_target(df_train[CLASSIFICATION_TARGET])
    y_regression = df_train[REGRESSION_TARGET].copy()
    if set(X_train.columns) & set(TARGET_COLUMNS):
        raise AssertionError("Target leakage: target columns entered the feature frame.")
    if list(X_train.columns) != FEATURE_COLUMNS:
        raise AssertionError("Feature schema/order changed unexpectedly.")

    folds, cv_method = make_cv_folds(df_train)
    if len(folds) != CV_FOLDS:
        raise AssertionError("Unexpected number of cross-validation folds.")

    classification_search_start = time.perf_counter()
    classification_folds, classification_summary = collect_candidate_results(
        X_train, y_class, folds, task="classification"
    )
    classification_wall = time.perf_counter() - classification_search_start

    regression_search_start = time.perf_counter()
    regression_folds, regression_summary = collect_candidate_results(
        X_train, y_regression, folds, task="regression"
    )
    regression_wall = time.perf_counter() - regression_search_start

    classification_folds.to_csv(
        REPORTS_DIR / "classification_cv_folds.csv", index=False, float_format="%.8f"
    )
    classification_summary.to_csv(
        REPORTS_DIR / "classification_cv_results.csv", index=False, float_format="%.8f"
    )
    regression_folds.to_csv(
        REPORTS_DIR / "regression_cv_folds.csv", index=False, float_format="%.8f"
    )
    regression_summary.to_csv(
        REPORTS_DIR / "regression_cv_results.csv", index=False, float_format="%.8f"
    )

    # Selection uses the same folds and training records as the candidate search.
    classification_entries, classification_metric, best_classifier = select_models(
        classification_summary,
        "classification",
        X_train,
        y_class,
        list(classification_grid()),
    )
    regression_entries, regression_metric, best_regressor = select_models(
        regression_summary,
        "regression",
        X_train,
        y_regression,
        list(regression_grid()),
    )

    figures = {
        "classification": "figures/classification_model_comparison.png",
        "regression": "figures/regression_model_comparison.png",
    }
    make_classification_comparison(
        classification_entries,
        FIGURES_DIR / "classification_model_comparison.png",
    )
    make_regression_comparison(
        regression_entries,
        FIGURES_DIR / "regression_model_comparison.png",
    )

    selected_entries = classification_entries + regression_entries
    artifact_checksums = {
        entry["model"]: entry["artifact"]["sha256"] for entry in selected_entries
    }
    package_versions = {
        package: package_metadata.version(package) for package in DEPENDENCIES
    }
    classification_counts = {
        "candidates": len(classification_summary),
        "model_families": len(classification_entries),
    }
    regression_counts = {
        "candidates": len(regression_summary),
        "model_families": len(regression_entries),
    }

    report = build_report(
        entries_by_task={
            "classification": classification_entries,
            "regression": regression_entries,
        },
        best_by_task={"classification": best_classifier, "regression": best_regressor},
        cv_wall_seconds={"classification": classification_wall, "regression": regression_wall},
        classification_counts=classification_counts,
        regression_counts=regression_counts,
        split_metadata=split_metadata,
        cv_method=cv_method,
        fold_count=CV_FOLDS,
        figures=figures,
    )
    (REPORTS_DIR / "model_training_report.md").write_text(report, encoding="utf-8")

    metadata = {
        "stage": "stage_1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dataset": {
            "title": DATASET_TITLE,
            "source_url": DATASET_SOURCE_URL,
            "download_url": DATASET_DOWNLOAD_URL,
            "doi": DATASET_DOI,
            "license": DATASET_LICENSE,
            "raw_zip_sha256": EXPECTED_RAW_ZIP_SHA256,
            "raw_csv_sha256": EXPECTED_RAW_CSV_SHA256,
            "raw_csv_path": "data/raw/Data_for_UCI_named.csv",
            "rows": int(len(df)),
            "feature_count": len(FEATURE_COLUMNS),
        },
        "feature_schema": {
            "features_in_order": list(FEATURE_COLUMNS),
            "classification_target": CLASSIFICATION_TARGET,
            "regression_target": REGRESSION_TARGET,
            "excluded_from_features": list(TARGET_COLUMNS),
            "positive_class": "unstable",
            "class_encoding": dict(CLASS_ENCODING),
            "target_used_as_input": False,
            "scaling": (
                "StandardScaler fitted inside the pipelines for logistic_regression "
                "and knn only"
            ),
        },
        "split": {
            "indices_path": "data/processed/split_indices.json",
            "indices_sha256": split_metadata["split_indices_sha256"],
            "metadata_path": "data/processed/split_metadata.json",
            "metadata_sha256": sha256_file(SPLIT_METADATA_PATH),
            "method": split_metadata["method"],
            "random_state": split_metadata["random_state"],
            "test_fraction": split_metadata["test_fraction"],
            "train_size": split_metadata["train_size"],
            "test_size": split_metadata["test_size"],
            "train_class_counts": split_metadata["train_class_counts"],
            "test_class_counts": split_metadata["test_class_counts"],
            "shared_by_tasks": split_metadata["shared_by_tasks"],
            "duplicate_audit": split_metadata["duplicate_audit"],
            "held_out_test_used_for_training_or_selection": False,
        },
        "protocol": {
            "cv_folds": CV_FOLDS,
            "cv_method": cv_method,
            "cv_random_state": RANDOM_STATE,
            "cv_stratified_by": CLASSIFICATION_TARGET,
            "classification_primary_metric": classification_metric,
            "classification_primary_metric_direction": "higher_is_better",
            "regression_primary_metric": regression_metric,
            "regression_primary_metric_direction": "lower_is_better",
            "cv_std": "sample standard deviation across folds (ddof=1)",
            "training_rows_used": int(len(train_idx)),
            "test_rows_used": 0,
            "hyperparameter_selection_scope": "training-only cross-validation",
            "preprocessing_scope": "fitted inside each pipeline on the current training fold",
            "target_columns_in_features": False,
            "same_cv_folds_for_classification_and_regression": True,
        },
        "random_seeds": {
            "train_test_split": split_metadata["random_state"],
            "cross_validation": RANDOM_STATE,
            "estimators": RANDOM_STATE,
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
            "classification_cv_fit_and_score_total": classification_wall,
            "regression_cv_fit_and_score_total": regression_wall,
            "selected_refits_total": float(
                sum(entry["refit_seconds"] for entry in selected_entries)
            ),
            "script_total": float(time.perf_counter() - start),
        },
        "classification": {
            "selection_metric": classification_metric,
            "selection_direction": "higher_is_better",
            "selected_metric_display_name": "Macro F1",
            "validation_fold_count": CV_FOLDS,
            "candidate_count": classification_counts["candidates"],
            "selected_by_model": classification_entries,
            "best_model_family": best_classifier,
            "cv_results_file": "reports/classification_cv_results.csv",
            "cv_fold_results_file": "reports/classification_cv_folds.csv",
            "comparison_figure": f"reports/{figures['classification']}",
        },
        "regression": {
            "selection_metric": regression_metric,
            "selection_direction": "lower_is_better",
            "selected_metric_display_name": "RMSE",
            "validation_fold_count": CV_FOLDS,
            "candidate_count": regression_counts["candidates"],
            "selected_by_model": regression_entries,
            "best_model_family": best_regressor,
            "cv_results_file": "reports/regression_cv_results.csv",
            "cv_fold_results_file": "reports/regression_cv_folds.csv",
            "comparison_figure": f"reports/{figures['regression']}",
        },
        "artifact_checksums": artifact_checksums,
        "cv_result_file_checksums": {
            "reports/classification_cv_results.csv": sha256_file(
                REPORTS_DIR / "classification_cv_results.csv"
            ),
            "reports/classification_cv_folds.csv": sha256_file(
                REPORTS_DIR / "classification_cv_folds.csv"
            ),
            "reports/regression_cv_results.csv": sha256_file(
                REPORTS_DIR / "regression_cv_results.csv"
            ),
            "reports/regression_cv_folds.csv": sha256_file(
                REPORTS_DIR / "regression_cv_folds.csv"
            ),
        },
        "held_out_test_evaluated": False,
    }
    MODEL_METADATA_PATH.write_text(
        json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )

    print("Model training complete (training-only CV).")
    for task, metric, best, entries in [
        ("Classification", "macro F1", best_classifier, classification_entries),
        ("Regression", "RMSE", best_regressor, regression_entries),
    ]:
        print(f"  {task}: {len(entries)} model families; best by CV {metric}: {best}")
    print(f"  CV method: {cv_method}; folds: {CV_FOLDS}; training rows: {len(train_idx):,}")
    print(f"  Report: {REPORTS_DIR / 'model_training_report.md'}")
    print(f"  Metadata: {MODEL_METADATA_PATH}")
    print("  Held-out test rows were not used.")


if __name__ == "__main__":
    main()
