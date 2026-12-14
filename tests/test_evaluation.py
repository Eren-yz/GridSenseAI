"""Held-out evaluation consistency tests for Stage 2A artifacts."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from gridsense.config import (
    BOUNDARY_BAND,
    FEATURE_COLUMNS,
    FIGURES_DIR,
    MODEL_METADATA_PATH,
    REPORTS_DIR,
)
from gridsense.data import (
    encode_classification_target,
    extract_features,
    sha256_file,
)
from gridsense.evaluation import (
    agreement_table,
    boundary_mask,
    classification_boundary_summary,
    classification_metrics,
    regression_boundary_summary,
    regression_metrics,
    residual_summary,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
EVALUATION_METADATA_PATH = REPORTS_DIR / "evaluation_metadata.json"
EVALUATION_REPORT_PATH = REPORTS_DIR / "model_evaluation_report.md"
RESULT_FILES = (
    "test_classification_metrics.csv",
    "test_regression_metrics.csv",
    "test_feature_importance.csv",
    "test_residual_summary.csv",
    "test_boundary_analysis.csv",
    "test_agreement_matrix.csv",
)
FIGURE_FILES = (
    "test_classification_metrics.png",
    "test_regression_metrics.png",
    "classification_confusion_matrices.png",
    "test_feature_importance.png",
    "regression_residuals.png",
    "stability_boundary_errors.png",
    "classifier_regressor_agreement.png",
)


@pytest.fixture(scope="session")
def test_frame(dataset, split_data):
    return dataset.iloc[split_data[1]].reset_index(drop=True)


@pytest.fixture(scope="session")
def test_targets(test_frame):
    return {
        "X": extract_features(test_frame),
        "y_class": encode_classification_target(test_frame["stabf"]).to_numpy(),
        "y_regression": test_frame["stab"].to_numpy(dtype=float),
    }


@pytest.fixture(scope="session")
def evaluation_metadata():
    return json.loads(EVALUATION_METADATA_PATH.read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def stage1_metadata():
    return json.loads(MODEL_METADATA_PATH.read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def evaluation_results():
    return {
        name: pd.read_csv(REPORTS_DIR / name)
        for name in RESULT_FILES
    }


def test_evaluation_metadata_records_frozen_protocol(
    evaluation_metadata, stage1_metadata, split_data
):
    split_metadata = split_data[2]
    assert evaluation_metadata["stage"] == "stage_2a"
    assert evaluation_metadata["held_out_test_evaluated"] is True

    protocol = evaluation_metadata["protocol"]
    assert protocol["test_rows_used"] == 2_000
    assert protocol["test_rows_used_for_training_or_selection"] is False
    assert protocol["models_retrained"] is False
    assert protocol["hyperparameters_changed"] is False
    assert protocol["decision_thresholds_changed"] is False
    assert protocol["dataset_or_split_modified"] is False
    assert protocol["models_evaluated"] == 8
    assert protocol["boundary_band"] == BOUNDARY_BAND

    test_set = evaluation_metadata["test_set"]
    assert test_set["n_records"] == 2_000
    assert test_set["split_indices_sha256"] == split_metadata["split_indices_sha256"]
    assert test_set["class_counts"] == split_metadata["test_class_counts"]
    assert evaluation_metadata["environment"]["cpu_only"] is True

    artifacts = evaluation_metadata["model_artifacts_verified"]
    for task in ("classification", "regression"):
        for entry in stage1_metadata[task]["selected_by_model"]:
            assert artifacts[entry["model"]] == entry["artifact"]["sha256"]


def test_classification_metrics_reproduce_from_saved_models(
    test_targets, evaluation_results, stage1_metadata
):
    results = evaluation_results["test_classification_metrics.csv"]
    assert len(results) == 5
    assert set(results["model"]) == {
        entry["model"] for entry in stage1_metadata["classification"]["selected_by_model"]
    }

    X, y_class = test_targets["X"], test_targets["y_class"]
    assert len(X) == 2_000 and set(np.unique(y_class)) == {0, 1}
    for entry in stage1_metadata["classification"]["selected_by_model"]:
        pipeline = joblib.load(PROJECT_ROOT / entry["artifact"]["path"])
        fresh = classification_metrics(pipeline, X, y_class)
        saved = results.loc[results["model"] == entry["model"]].iloc[0]
        for metric, value in fresh.items():
            assert saved[metric] == pytest.approx(value, abs=1e-6), metric
        assert fresh["true_negative"] + fresh["false_positive"] == 724
        assert fresh["false_negative"] + fresh["true_positive"] == 1_276
        assert (
            fresh["true_positive"] + fresh["false_negative"] + fresh["true_negative"]
            + fresh["false_positive"]
            == 2_000
        )


def test_regression_metrics_reproduce_from_saved_models(
    test_targets, evaluation_results, stage1_metadata
):
    results = evaluation_results["test_regression_metrics.csv"]
    assert len(results) == 3
    X, y_regression = test_targets["X"], test_targets["y_regression"]
    for entry in stage1_metadata["regression"]["selected_by_model"]:
        pipeline = joblib.load(PROJECT_ROOT / entry["artifact"]["path"])
        fresh = regression_metrics(pipeline, X, y_regression)
        saved = results.loc[results["model"] == entry["model"]].iloc[0]
        for metric, value in fresh.items():
            assert saved[metric] == pytest.approx(value, abs=1e-6), metric
        assert fresh["mae"] >= 0.0 and fresh["rmse"] >= fresh["mae"] - 1e-12
        assert fresh["r2"] <= 1.0


def test_boundary_band_and_saved_boundary_analysis_are_consistent(
    test_targets, evaluation_results
):
    X = test_targets["X"]
    stab = test_targets["y_regression"]
    inside = boundary_mask(stab)
    assert BOUNDARY_BAND > 0
    assert int(inside.sum()) == 618
    np.testing.assert_allclose(inside, np.abs(stab) <= 0.02)

    saved = evaluation_results["test_boundary_analysis.csv"]
    assert len(saved) == 8
    assert set(saved["task"]) == {"classification", "regression"}
    assert set(saved["band"]) == {BOUNDARY_BAND}
    assert (saved["n_boundary"] + saved["n_non_boundary"] == 2_000).all()

    for row in saved.itertuples():
        pipeline_path = (
            PROJECT_ROOT
            / "models"
            / f"{row.model}.joblib"
        )
        pipeline = joblib.load(pipeline_path)
        if row.task == "classification":
            fresh = classification_boundary_summary(
                stab, test_targets["y_class"], pipeline.predict(X)
            )
            assert row.inside_value == pytest.approx(
                fresh["boundary_error_rate"], abs=1e-6
            )
            assert row.outside_value == pytest.approx(
                fresh["non_boundary_error_rate"], abs=1e-6
            )
        else:
            fresh = regression_boundary_summary(stab, test_targets["y_regression"], pipeline.predict(X))
            assert row.inside_value == pytest.approx(fresh["boundary_mae"], abs=1e-6)
            assert row.outside_value == pytest.approx(fresh["non_boundary_mae"], abs=1e-6)


def test_classifier_regressor_agreement_follows_the_sign_rule(
    test_targets, evaluation_results
):
    X = test_targets["X"]
    labels = {
        name: joblib.load(PROJECT_ROOT / "models" / f"{name}.joblib").predict(X)
        for name in (
            "dummy_classifier",
            "logistic_regression",
            "decision_tree",
            "knn",
            "random_forest",
        )
    }
    continuous = {
        name: joblib.load(PROJECT_ROOT / "models" / f"{name}.joblib").predict(X)
        for name in ("dummy_regressor", "linear_regression", "random_forest_regressor")
    }
    fresh = agreement_table(labels, continuous)
    saved = evaluation_results["test_agreement_matrix.csv"]
    assert len(fresh) == len(saved) == 15
    merged = fresh.merge(saved, on=["classifier", "regressor"], suffixes=("_fresh", "_saved"))
    assert len(merged) == 15
    np.testing.assert_allclose(
        merged["agreement_rate_fresh"], merged["agreement_rate_saved"], atol=1e-6
    )
    assert (merged["n_disagree_fresh"] + merged["n_agree_fresh"] == 2_000).all()

    best_pair = fresh.loc[
        (fresh["classifier"] == "random_forest")
        & (fresh["regressor"] == "random_forest_regressor")
    ].iloc[0]
    assert best_pair["agreement_rate"] == pytest.approx(0.9510, abs=1e-4)


def test_feature_importance_covers_every_feature_and_model(evaluation_results):
    importance = evaluation_results["test_feature_importance.csv"]
    assert set(importance["feature"]) == set(FEATURE_COLUMNS)
    assert np.isfinite(importance["importance"]).all()

    permutation = importance.loc[importance["method"] == "permutation"]
    assert len(permutation) == 8 * len(FEATURE_COLUMNS)
    assert permutation.groupby(["task", "model"]).size().eq(len(FEATURE_COLUMNS)).all()

    for task, entry_name in (
        ("classification", "random_forest"),
        ("classification", "decision_tree"),
        ("regression", "random_forest_regressor"),
    ):
        native = importance.loc[
            (importance["task"] == task)
            & (importance["model"] == entry_name)
            & (importance["method"] == "impurity")
        ]
        assert len(native) == len(FEATURE_COLUMNS)
        assert native["importance"].sum() == pytest.approx(1.0, abs=1e-6)

    linear = importance.loc[
        (importance["model"] == "linear_regression")
        & (importance["method"] == "absolute_coefficient")
    ]
    assert len(linear) == len(FEATURE_COLUMNS)


def test_residual_summary_matches_reported_regression_metrics(evaluation_results):
    residuals = evaluation_results["test_residual_summary.csv"]
    metrics = evaluation_results["test_regression_metrics.csv"]
    assert len(residuals) == len(metrics) == 3
    merged = residuals.merge(metrics, on="model", suffixes=("_residual", "_metric"))
    assert len(merged) == 3
    np.testing.assert_allclose(merged["mae_residual"], merged["mae_metric"], atol=1e-6)
    np.testing.assert_allclose(merged["rmse_residual"], merged["rmse_metric"], atol=1e-6)
    np.testing.assert_allclose(merged["bias"], merged["mean_residual"], atol=1e-6)
    np.testing.assert_allclose(merged["std"], merged["std_residual"], atol=1e-6)
    assert (merged["share_abs_over_005"] >= merged["share_abs_over_010"] - 1e-12).all()


def test_evaluation_helpers_validate_inputs():
    with pytest.raises(ValueError, match="positive"):
        boundary_mask(np.array([0.0, 0.1]), band=0.0)
    with pytest.raises(ValueError, match="share their length"):
        agreement_table({"a": np.array([0, 1])}, {"b": np.array([0.1])})

    residual = residual_summary(
        np.array([-0.01, 0.015]), np.array([0.0, 0.02]), np.array([0.0, 0.0])
    )
    assert residual["mae"] == pytest.approx(0.01)
    assert residual["bias"] == pytest.approx(0.01)
    assert residual["boundary_share"] == pytest.approx(1.0)


def test_saved_evaluation_artifacts_and_checksums(
    evaluation_metadata, evaluation_results, stage1_metadata
):
    for name in RESULT_FILES:
        path = REPORTS_DIR / name
        assert path.is_file(), name
        assert (
            evaluation_metadata["result_files"][f"reports/{name}"] == sha256_file(path)
        ), name
    for name in FIGURE_FILES:
        path = FIGURES_DIR / name
        assert path.is_file(), name
        assert path.stat().st_size > 1_000, name
        assert (
            evaluation_metadata["figure_files"][f"reports/figures/{name}"]
            == sha256_file(path)
        ), name

    report = EVALUATION_REPORT_PATH.read_text(encoding="utf-8")
    assert evaluation_metadata["report"]["sha256"] == sha256_file(EVALUATION_REPORT_PATH)
    assert "Stage 2A" in report
    assert "0.9252" in report
    assert "0.01171" in report

    classification = evaluation_results["test_classification_metrics.csv"]
    assert (
        evaluation_metadata["classification"]["best_model_family"]
        == classification.sort_values("macro_f1", ascending=False).iloc[0]["model"]
    )
    regression = evaluation_results["test_regression_metrics.csv"]
    assert (
        evaluation_metadata["regression"]["best_model_family"]
        == regression.sort_values("rmse").iloc[0]["model"]
    )
    assert stage1_metadata["held_out_test_evaluated"] is False
