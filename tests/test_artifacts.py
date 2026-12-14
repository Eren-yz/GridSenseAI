"""Saved model, metadata, report, and serialization consistency tests."""

from __future__ import annotations

import json
import sys
from importlib import metadata as package_metadata
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from gridsense.config import (
    CLASSIFICATION_TARGET,
    EXPECTED_RAW_CSV_SHA256,
    EXPECTED_RAW_ZIP_SHA256,
    FEATURE_COLUMNS,
    FIGURES_DIR,
    MODEL_METADATA_PATH,
    MODELS_DIR,
    REGRESSION_TARGET,
    REPORTS_DIR,
    SPLIT_METADATA_PATH,
    TARGET_COLUMNS,
)
from gridsense.data import extract_features, sha256_file
from gridsense.training import CLASSIFICATION_METRICS, REGRESSION_METRICS

PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXPECTED_CLASSIFIERS = {
    "dummy_classifier",
    "logistic_regression",
    "decision_tree",
    "knn",
    "random_forest",
}
EXPECTED_REGRESSORS = {
    "dummy_regressor",
    "linear_regression",
    "random_forest_regressor",
}
EXPECTED_CVS = (
    "classification_cv_results.csv",
    "classification_cv_folds.csv",
    "regression_cv_results.csv",
    "regression_cv_folds.csv",
)
EXPECTED_FIGURES = (
    "target_structure.png",
    "feature_distributions.png",
    "correlation_heatmap.png",
    "feature_class_boxplots.png",
    "power_balance.png",
    "classification_model_comparison.png",
    "regression_model_comparison.png",
)


@pytest.fixture(scope="session")
def model_metadata():
    return json.loads(MODEL_METADATA_PATH.read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def selected_entries(model_metadata):
    return [
        ("classification", entry)
        for entry in model_metadata["classification"]["selected_by_model"]
    ] + [
        ("regression", entry)
        for entry in model_metadata["regression"]["selected_by_model"]
    ]


@pytest.fixture(scope="session")
def loaded_models(selected_entries):
    loaded = {}
    for task, entry in selected_entries:
        loaded[(task, entry["model"])] = joblib.load(
            PROJECT_ROOT / entry["artifact"]["path"]
        )
    return loaded


def test_model_metadata_records_schema_checksums_and_protocol(model_metadata, split_data):
    _, _, split_metadata = split_data
    assert model_metadata["stage"] == "stage_1"
    assert model_metadata["held_out_test_evaluated"] is False
    assert model_metadata["dataset"]["raw_csv_sha256"] == EXPECTED_RAW_CSV_SHA256
    assert model_metadata["dataset"]["raw_zip_sha256"] == EXPECTED_RAW_ZIP_SHA256
    assert model_metadata["dataset"]["rows"] == 10_000

    feature_schema = model_metadata["feature_schema"]
    assert feature_schema["features_in_order"] == FEATURE_COLUMNS
    assert feature_schema["classification_target"] == CLASSIFICATION_TARGET
    assert feature_schema["regression_target"] == REGRESSION_TARGET
    assert feature_schema["excluded_from_features"] == TARGET_COLUMNS
    assert feature_schema["positive_class"] == "unstable"
    assert feature_schema["class_encoding"] == {"stable": 0, "unstable": 1}
    assert feature_schema["target_used_as_input"] is False

    split = model_metadata["split"]
    assert split["indices_sha256"] == split_metadata["split_indices_sha256"]
    assert split["metadata_sha256"] == sha256_file(SPLIT_METADATA_PATH)
    assert split["train_size"] == 8_000
    assert split["test_size"] == 2_000
    assert split["random_state"] == 42
    assert split["held_out_test_used_for_training_or_selection"] is False
    assert split["shared_by_tasks"] == ["classification", "regression"]

    protocol = model_metadata["protocol"]
    assert protocol["cv_folds"] == 5
    assert protocol["cv_random_state"] == 42
    assert protocol["training_rows_used"] == 8_000
    assert protocol["test_rows_used"] == 0
    assert protocol["target_columns_in_features"] is False
    assert protocol["same_cv_folds_for_classification_and_regression"] is True
    assert protocol["classification_primary_metric"] == "macro_f1"
    assert protocol["regression_primary_metric"] == "rmse"
    assert protocol["cv_std"].startswith("sample standard deviation")

    assert model_metadata["random_seeds"] == {
        "train_test_split": 42,
        "cross_validation": 42,
        "estimators": 42,
    }
    execution_times = model_metadata["execution_times_seconds"]
    assert all(value > 0 for value in execution_times.values())
    assert model_metadata["environment"]["cpu_only"] is True
    assert model_metadata["environment"]["python_version"].startswith("3.12")


def test_model_metadata_contains_all_selected_models_and_metric_sets(model_metadata):
    classification = model_metadata["classification"]
    regression = model_metadata["regression"]
    assert {entry["model"] for entry in classification["selected_by_model"]} == EXPECTED_CLASSIFIERS
    assert {entry["model"] for entry in regression["selected_by_model"]} == EXPECTED_REGRESSORS
    assert classification["best_model_family"] in EXPECTED_CLASSIFIERS
    assert regression["best_model_family"] in EXPECTED_REGRESSORS
    assert classification["selection_metric"] == "macro_f1"
    assert regression["selection_metric"] == "rmse"
    assert classification["candidate_count"] == 13
    assert regression["candidate_count"] == 4

    for entry in classification["selected_by_model"]:
        assert set(entry["cv_metrics"]) == set(CLASSIFICATION_METRICS)
        assert entry["pipeline_steps"]
        assert isinstance(entry["params"], dict)
        assert isinstance(entry["fixed_params"], dict)
        assert entry["artifact"]["path"].endswith(".joblib")
        for metric in CLASSIFICATION_METRICS:
            assert set(entry["cv_metrics"][metric]) == {"mean", "std"}
            assert np.isfinite(entry["cv_metrics"][metric]["mean"])
            assert np.isfinite(entry["cv_metrics"][metric]["std"])

    for entry in regression["selected_by_model"]:
        assert set(entry["cv_metrics"]) == set(REGRESSION_METRICS)
        assert entry["pipeline_steps"]
        assert isinstance(entry["params"], dict)
        assert isinstance(entry["fixed_params"], dict)
        assert entry["artifact"]["path"].endswith(".joblib")
        for metric in REGRESSION_METRICS:
            assert set(entry["cv_metrics"][metric]) == {"mean", "std"}
            assert np.isfinite(entry["cv_metrics"][metric]["mean"])
            assert np.isfinite(entry["cv_metrics"][metric]["std"])

    artifact_checksums = model_metadata["artifact_checksums"]
    for entry in classification["selected_by_model"] + regression["selected_by_model"]:
        artifact_path = PROJECT_ROOT / entry["artifact"]["path"]
        assert artifact_path.is_file()
        assert artifact_checksums[entry["model"]] == entry["artifact"]["sha256"]
        assert sha256_file(artifact_path) == entry["artifact"]["sha256"]
        assert artifact_path.stat().st_size == entry["artifact"]["size_bytes"]


def test_cv_result_files_exist_and_have_recorded_checksums(model_metadata):
    for name in EXPECTED_CVS:
        path = REPORTS_DIR / name
        assert path.is_file()
        expected = model_metadata["cv_result_file_checksums"][f"reports/{name}"]
        assert sha256_file(path) == expected
    classification = pd.read_csv(REPORTS_DIR / "classification_cv_results.csv")
    regression = pd.read_csv(REPORTS_DIR / "regression_cv_results.csv")
    assert len(classification) == 13
    assert len(regression) == 4
    assert set(classification["model"]) == EXPECTED_CLASSIFIERS
    assert set(regression["model"]) == EXPECTED_REGRESSORS


def test_metadata_selected_configurations_match_cv_summary(model_metadata):
    checks = (
        (
            "classification",
            REPORTS_DIR / "classification_cv_results.csv",
            "macro_f1",
            True,
        ),
        ("regression", REPORTS_DIR / "regression_cv_results.csv", "rmse", False),
    )
    for task, path, metric, maximize in checks:
        summary = pd.read_csv(path)
        metadata_task = model_metadata[task]
        selected_means = {}
        for entry in metadata_task["selected_by_model"]:
            family = summary.loc[summary["model"] == entry["model"]]
            ordered = family.sort_values(
                [f"{metric}_mean", f"{metric}_std", "candidate_id"],
                ascending=[not maximize, True, True],
                kind="mergesort",
            )
            expected = ordered.iloc[0]
            assert entry["candidate_id"] == expected["candidate_id"]
            assert entry["params"] == json.loads(expected["params_json"])
            selected_means[entry["model"]] = entry["cv_metrics"][metric]["mean"]

        best_mean = (
            max(selected_means.values()) if maximize else min(selected_means.values())
        )
        best_family = metadata_task["best_model_family"]
        assert selected_means[best_family] == best_mean


def test_requirements_are_exact_pins_and_match_the_environment(model_metadata):
    requirements_path = PROJECT_ROOT / "requirements.txt"
    pins = {}
    for raw_line in requirements_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        assert line.count("==") == 1, f"Requirement is not exactly pinned: {line}"
        name, version = line.split("==")
        pins[name] = version
    assert set(pins) == {
        "numpy",
        "pandas",
        "scikit-learn",
        "matplotlib",
        "seaborn",
        "pytest",
        "joblib",
    }
    for name, version in pins.items():
        assert package_metadata.version(name) == version
        assert model_metadata["environment"]["dependency_versions"][name] == version
    assert sys.version_info[:2] == (3, 12)


def test_saved_pipelines_load_and_predict_with_exactly_12_features(
    selected_entries, loaded_models, train_xy
):
    X = train_xy["X"].head(128)
    assert list(X.columns) == FEATURE_COLUMNS
    for task, entry in selected_entries:
        pipeline = loaded_models[(task, entry["model"])]
        assert list(pipeline.named_steps) == entry["pipeline_steps"]
        assert list(pipeline.feature_names_in_) == FEATURE_COLUMNS
        assert pipeline.n_features_in_ == 12
        assert pipeline.named_steps["model"].n_features_in_ == 12
        assert set(pipeline.feature_names_in_).isdisjoint(TARGET_COLUMNS)
        if "scaler" in pipeline.named_steps:
            assert list(pipeline.named_steps["scaler"].feature_names_in_) == FEATURE_COLUMNS

        if task == "classification":
            labels = pipeline.predict(X)
            probabilities = pipeline.predict_proba(X)
            assert labels.shape == (len(X),)
            assert set(np.unique(labels)) <= {0, 1}
            assert probabilities.shape == (len(X), 2)
            assert np.isfinite(probabilities).all()
            np.testing.assert_allclose(probabilities.sum(axis=1), 1.0, atol=1e-9)
        else:
            predictions = pipeline.predict(X)
            assert predictions.shape == (len(X),)
            assert np.isfinite(predictions).all()


def test_final_scaler_means_use_training_rows_only(
    loaded_models, train_xy, dataset
):
    scaler = loaded_models[("classification", "logistic_regression")].named_steps["scaler"]
    training_means = train_xy["X"].mean().to_numpy()
    all_means = extract_features(dataset).mean().to_numpy()
    assert scaler.n_samples_seen_ == len(train_xy["X"])
    np.testing.assert_allclose(scaler.mean_, training_means, rtol=1e-12, atol=1e-12)
    assert not np.allclose(scaler.mean_, all_means, rtol=1e-8, atol=1e-9)


def test_joblib_roundtrip_preserves_predictions(
    loaded_models, train_xy, tmp_path
):
    X = train_xy["X"].head(64)
    cases = (("classification", "logistic_regression"), ("regression", "linear_regression"))
    for task, model_name in cases:
        pipeline = loaded_models[(task, model_name)]
        destination = tmp_path / f"{task}_{model_name}.joblib"
        joblib.dump(pipeline, destination)
        reloaded = joblib.load(destination)
        if task == "classification":
            np.testing.assert_array_equal(pipeline.predict(X), reloaded.predict(X))
            np.testing.assert_allclose(
                pipeline.predict_proba(X), reloaded.predict_proba(X), rtol=0, atol=1e-12
            )
        else:
            np.testing.assert_allclose(
                pipeline.predict(X), reloaded.predict(X), rtol=0, atol=1e-12
            )


def test_required_stage1_deliverables_exist():
    required = [
        "README.md",
        "requirements.txt",
        "reports/dataset_audit.md",
        "reports/model_training_report.md",
        "reports/dataset_metadata.json",
        "data/processed/split_indices.json",
        "data/processed/split_metadata.json",
        "data/raw/Data_for_UCI_named.csv",
        "data/raw/electrical_grid_stability_simulated_data.zip",
        "scripts/acquire_dataset.py",
        "scripts/audit_dataset.py",
        "scripts/train_models.py",
        "src/gridsense/data.py",
        "src/gridsense/preprocessing.py",
        "src/gridsense/models.py",
        "src/gridsense/splitting.py",
        "src/gridsense/training.py",
    ]
    for relative in required:
        assert (PROJECT_ROOT / relative).is_file(), relative
    for name in EXPECTED_CVS:
        assert (REPORTS_DIR / name).is_file(), name
    for name in EXPECTED_FIGURES:
        assert (FIGURES_DIR / name).is_file(), name
    for name in ("dataset_metadata.json", "model_metadata.json"):
        assert (REPORTS_DIR / name).is_file() or (MODELS_DIR / name).is_file()
    assert MODEL_METADATA_PATH.is_file()
