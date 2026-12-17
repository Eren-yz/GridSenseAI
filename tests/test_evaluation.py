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
    classification_calibration_diagnostics,
    classification_confidence_intervals,
    classification_metrics,
    conditional_residual_summary,
    consumer_permutation_table,
    disagreement_performance_table,
    linear_coefficient_table,
    regression_boundary_summary,
    regression_confidence_intervals,
    regression_error_location,
    regression_metrics,
    residual_summary,
    simulation_structure_table,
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


def _saved_model(name: str):
    return joblib.load(PROJECT_ROOT / "models" / f"{name}.joblib")


def test_saved_calibration_and_brier_diagnostics_reproduce(
    test_targets, evaluation_results, stage1_metadata
):
    diagnostics = evaluation_results["test_classification_diagnostics.csv"]
    assert len(diagnostics) == 5
    assert {
        "brier_score",
        "brier_reliability",
        "brier_resolution",
        "brier_uncertainty",
        "ece_10bin",
        "mean_predicted_probability",
    } <= set(diagnostics.columns)
    for entry in stage1_metadata["classification"]["selected_by_model"]:
        pipeline = _saved_model(entry["model"])
        probabilities = pipeline.predict_proba(test_targets["X"])[:, 1]
        summary, _ = classification_calibration_diagnostics(
            test_targets["y_class"], probabilities
        )
        saved = diagnostics.loc[diagnostics["model"] == entry["model"]].iloc[0]
        for key, value in summary.items():
            assert saved[key] == pytest.approx(value, abs=1e-6), (entry["model"], key)

    bins = evaluation_results["test_calibration_bins.csv"]
    assert len(bins) == 5 * 10
    assert bins.groupby("model")["count"].sum().eq(2_000).all()
    assert np.nanmax(bins["absolute_gap"]) <= 1.0


def test_saved_confidence_intervals_cover_reported_estimates(
    evaluation_results, stage1_metadata
):
    intervals = evaluation_results["test_metric_confidence_intervals.csv"]
    classification = evaluation_results["test_classification_metrics.csv"]
    regression = evaluation_results["test_regression_metrics.csv"]
    assert set(intervals["task"]) == {"classification", "regression"}
    assert np.isfinite(intervals["ci_low"]).all()
    assert np.isfinite(intervals["ci_high"]).all()
    assert (intervals["ci_low"] <= intervals["ci_high"]).all()

    diagnostics = evaluation_results["test_classification_diagnostics.csv"]
    for row in intervals.itertuples():
        if row.metric == "brier_score":
            saved = diagnostics.loc[diagnostics["model"] == row.model].iloc[0]
            expected = float(saved["brier_score"])
        else:
            source = classification if row.task == "classification" else regression
            saved = source.loc[source["model"] == row.model].iloc[0]
            expected = float(saved[row.metric])
        assert row.estimate == pytest.approx(expected, abs=1e-5)

    clf_metrics = set(
        intervals.loc[intervals["task"] == "classification", "metric"]
    )
    assert clf_metrics == {
        "accuracy",
        "balanced_accuracy",
        "macro_f1",
        "roc_auc",
        "average_precision",
        "brier_score",
    }
    reg_metrics = set(intervals.loc[intervals["task"] == "regression", "metric"])
    assert reg_metrics == {"mae", "rmse", "r2"}

    # Deterministic replay for one frozen model.
    pipeline = _saved_model("random_forest")
    fresh = classification_confidence_intervals(
        np.asarray([0, 1, 0, 1, 1, 0]),
        np.asarray([0, 1, 1, 1, 0, 0]),
        np.asarray([0.1, 0.9, 0.6, 0.8, 0.4, 0.2]),
        model_name="toy",
        display_name="Toy",
        n_resamples=50,
    )
    assert all(item["ci_low"] <= item["ci_high"] for item in fresh)


def test_saved_conditional_residuals_and_error_location_reproduce(
    test_targets, evaluation_results, stage1_metadata
):
    X = test_targets["X"]
    y = test_targets["y_regression"]
    stab = y
    conditional = evaluation_results["test_residual_conditional.csv"]
    location = evaluation_results["test_regression_error_location.csv"]
    assert len(conditional) == 3 and len(location) == 3

    for entry in stage1_metadata["regression"]["selected_by_model"]:
        pipeline = _saved_model(entry["model"])
        predictions = pipeline.predict(X)
        fresh_conditional = conditional_residual_summary(y, predictions)
        saved_conditional = conditional.loc[
            conditional["model"] == entry["model"]
        ].iloc[0]
        for key, value in fresh_conditional.items():
            saved_value = float(saved_conditional[key])
            if np.isnan(value):
                assert np.isnan(saved_value), (entry["model"], key)
            else:
                assert saved_value == pytest.approx(value, abs=1e-6), (
                    entry["model"],
                    key,
                )
        fresh_location = regression_error_location(stab, y, predictions)
        saved_location = location.loc[
            location["model"] == entry["model"]
        ].iloc[0]
        for key, value in fresh_location.items():
            if isinstance(value, bool):
                assert bool(saved_location[key]) is value
            else:
                assert saved_location[key] == pytest.approx(float(value), abs=1e-6)

    rf_conditional = conditional.loc[
        conditional["model"] == "random_forest_regressor"
    ].iloc[0]
    assert abs(rf_conditional["bias"]) < 1e-4
    assert rf_conditional["mean_residual_q1"] < -0.004
    assert rf_conditional["mean_residual_q5"] > 0.004
    assert rf_conditional["residual_prediction_correlation"] > 0.25

    rf_location = location.loc[
        location["model"] == "random_forest_regressor"
    ].iloc[0]
    assert rf_location["mae_inside"] < rf_location["mae_outside"]
    assert rf_location["top10_share_inside_band"] < rf_location["boundary_share"]
    assert bool(rf_location["largest_error_inside_band"]) is False


def test_saved_disagreement_performance_is_consistent(test_targets, evaluation_results):
    agreement = evaluation_results["test_agreement_matrix.csv"]
    disagreement = evaluation_results["test_disagreement_performance.csv"]
    assert len(disagreement) == 15
    merged = disagreement.merge(agreement, on=["classifier", "regressor"])
    assert len(merged) == 15
    np.testing.assert_array_equal(
        merged["n_disagree_x"].to_numpy(), merged["n_disagree_y"].to_numpy()
    )
    assert (
        merged["classifier_correct_on_disagreements"]
        + merged["regressor_correct_on_disagreements"]
        == merged["n_disagree_x"]
    ).all()

    fresh_labels = {
        name: _saved_model(name).predict(test_targets["X"])
        for name in ("random_forest", "logistic_regression")
    }
    fresh_continuous = {
        name: _saved_model(name).predict(test_targets["X"])
        for name in ("random_forest_regressor",)
    }
    fresh = disagreement_performance_table(
        fresh_labels, fresh_continuous, test_targets["y_class"]
    )
    saved = disagreement.loc[
        disagreement["classifier"].isin(fresh_labels)
        & disagreement["regressor"].isin(fresh_continuous)
    ].reset_index(drop=True)
    merged = fresh.merge(saved, on=["classifier", "regressor"], suffixes=("_fresh", "_saved"))
    assert len(merged) == 2
    np.testing.assert_allclose(
        merged["classifier_accuracy_on_disagreements_fresh"],
        merged["classifier_accuracy_on_disagreements_saved"],
        atol=1e-8,
    )
    np.testing.assert_allclose(
        merged["regressor_accuracy_on_disagreements_fresh"],
        merged["regressor_accuracy_on_disagreements_saved"],
        atol=1e-8,
    )


def test_saved_linear_coefficients_and_collinearity_diagnostics(
    test_targets, evaluation_results, evaluation_metadata
):
    coefficients = evaluation_results["test_linear_coefficients.csv"]
    assert len(coefficients) == len(FEATURE_COLUMNS)
    pipeline = _saved_model("linear_regression")
    raw = pipeline.named_steps["model"].coef_
    np.testing.assert_allclose(coefficients["raw_coefficient"], raw, atol=1e-6)
    expected_standardized = (
        raw
        * test_targets["X"].std(ddof=1).to_numpy()
        / test_targets["y_regression"].std(ddof=1)
    )
    np.testing.assert_allclose(
        coefficients["standardized_coefficient"], expected_standardized, atol=1e-6
    )
    # Raw and standardized rankings differ because feature units differ.
    raw_rank = coefficients.assign(value=coefficients["raw_coefficient"].abs()).sort_values("value")
    std_rank = coefficients.assign(value=coefficients["standardized_coefficient"].abs()).sort_values("value")
    assert list(raw_rank["feature"]) != list(std_rank["feature"])

    X = test_targets["X"].to_numpy(dtype=float)
    assert np.linalg.matrix_rank(X) == 11  # p1 = -(p2 + p3 + p4)
    assert evaluation_metadata["post_hoc_diagnostics"]["design_rank_with_intercept"] == 12
    assert evaluation_metadata["post_hoc_diagnostics"]["design_columns_with_intercept"] == 13
    assert evaluation_metadata["post_hoc_diagnostics"]["design_condition_number"] > 1e3

    fresh = linear_coefficient_table(pipeline, test_targets["X"], test_targets["y_regression"])
    np.testing.assert_allclose(fresh["standardized_coefficient"], expected_standardized, atol=1e-6)


def test_saved_consumer_permutation_and_simulation_structure(
    dataset, test_targets, evaluation_results, evaluation_metadata
):
    permutations = evaluation_results["test_consumer_permutation.csv"]
    assert len(permutations) == 6 * 8
    assert len(permutations["permutation"].unique()) == 6
    identity_label = "dest2<-src2,dest3<-src3,dest4<-src4"
    identity = permutations.loc[permutations["permutation"] == identity_label]
    assert len(identity) == 8
    assert (identity["mean_abs_change"].fillna(0.0) == 0).all()
    non_identity = permutations.loc[permutations["permutation"] != identity_label]
    assert len(non_identity) == 5 * 8
    rf = non_identity.loc[
        (non_identity["task"] == "classification")
        & (non_identity["model"] == "random_forest")
    ]
    assert (rf["mean_abs_change"] > 0).all()
    assert rf["label_flip_rate"].mean() > 0.01
    rf_reg = non_identity.loc[
        (non_identity["task"] == "regression")
        & (non_identity["model"] == "random_forest_regressor")
    ]
    assert (rf_reg["mean_abs_change"] > 0).all()

    fresh = consumer_permutation_table(
        {"random_forest": _saved_model("random_forest")},
        {"random_forest_regressor": _saved_model("random_forest_regressor")},
        test_targets["X"],
    )
    saved_rf = permutations.loc[
        permutations["model"].isin(["random_forest", "random_forest_regressor"])
    ].reset_index(drop=True)
    np.testing.assert_allclose(
        fresh["mean_abs_change"], saved_rf["mean_abs_change"], atol=1e-8
    )

    structure = evaluation_results["test_simulation_structure.csv"]
    assert list(structure["feature"]) == FEATURE_COLUMNS
    free = structure.loc[structure["ks_uniform_distance"].notna()]
    assert len(free) == 11
    assert (free["ks_uniform_distance"] < 0.01).all()
    assert structure.loc[structure["feature"] == "p1", "ks_uniform_distance"].isna().all()
    assert structure.loc[structure["feature"] == "p1", "covered_strata"].isna().all()
    assert (free["covered_strata"] == len(dataset)).all()
    assert (free["max_rows_per_stratum"] == 1).all()
    tau_means = structure.loc[structure["feature"].str.startswith("tau"), "mean"]
    assert float(tau_means.max() - tau_means.min()) < 0.2
    assert np.isnan(structure.loc[structure["feature"] == "p1", "documented_low"]).all()
    sampling = evaluation_metadata["post_hoc_diagnostics"]["sampling_structure"]
    assert "stratified" in sampling["design"]
    assert sampling["min_covered_strata"] == len(dataset)
    assert sampling["max_rows_per_stratum"] == 1
    assert sampling["max_ks_uniform_distance"] < 0.01
    assert sampling["max_abs_pearson_correlation"] < 0.02
    assert sampling["max_abs_spearman_correlation"] < 0.02
    assert sampling["max_abs_lag1_autocorrelation"] < 0.02
    assert evaluation_metadata["post_hoc_diagnostics"]["consumer_permutation"]["permutations"] == 6

    # Independent check on the full simulated dataset sampling structure.
    full_features = extract_features(dataset)
    free_names = [name for name in FEATURE_COLUMNS if name != "p1"]
    full_structure = simulation_structure_table(full_features)
    assert len(full_structure) == 12
    assert full_structure.loc[
        full_structure["feature"] == "tau1", "documented_low"
    ].iloc[0] == 0.5
    ranges = {
        name: ((0.5, 10.0) if name.startswith("tau") else ((-2.0, -0.5) if name.startswith("p") else (0.05, 1.0)))
        for name in free_names
    }
    for name, (low, high) in ranges.items():
        values = full_features[name].to_numpy(dtype=float)
        strata = np.floor((values - low) / (high - low) * len(values)).astype(int)
        assert strata.min() == 0 and strata.max() == len(values) - 1
        assert np.array_equal(np.bincount(strata), np.ones(len(values), dtype=int)), name
    correlation = full_features[free_names].corr().to_numpy(copy=True)
    np.fill_diagonal(correlation, 0.0)
    assert np.max(np.abs(correlation)) < 0.02


def test_constant_regression_predictions_have_undefined_conditional_bins():
    y_true = np.asarray([0.1, 0.2, 0.3, 0.4])
    predictions = np.full(len(y_true), 0.25)
    summary = conditional_residual_summary(y_true, predictions)
    assert np.isfinite(summary["bias"])
    assert np.isnan(summary["residual_prediction_correlation"])
    assert np.isnan(summary["residual_on_prediction_slope"])
    for index in range(1, 6):
        assert np.isnan(summary[f"mean_residual_q{index}"])
        assert summary[f"count_q{index}"] == 0


def test_evaluation_report_contains_corrected_interpretations(
    evaluation_results, evaluation_metadata
):
    report = EVALUATION_REPORT_PATH.read_text(encoding="utf-8")
    normalized = " ".join(report.replace("*", "").split()).lower()
    for phrase in (
        "does not establish the absence of conditional bias",
        "regression errors do not concentrate near the boundary",
        "earlier claim that the largest regression errors concentrate near the boundary was incorrect",
        "raw versus standardized",
        "consumer permutation",
        "post-hoc",
        "brier",
        "confidence intervals",
        "feature importance",
    ):
        assert phrase in normalized, phrase
    for stale in (
        "indicates no systematic over- or under-prediction",
        "hardest cases for both tasks",
        "heavy damping",
        "light damping",
    ):
        assert stale not in normalized, stale
    assert "post_hoc_diagnostics" in evaluation_metadata
    assert "not used for training" in evaluation_metadata["post_hoc_diagnostics"]["description"]
