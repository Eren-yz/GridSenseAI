"""Inference, validation, and batch-export tests for the dashboard layer."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from gridsense.config import BOUNDARY_BAND, FEATURE_COLUMNS
from gridsense.inference import (
    DEFAULT_FREE_VALUES,
    EXAMPLE_SCENARIOS,
    MAX_BATCH_ROWS,
    PARAMETER_RANGES,
    agreement_state,
    build_feature_frame,
    classify_from_stab,
    complete_feature_values,
    default_feature_values,
    derive_p1,
    load_trusted_pipelines,
    predict_batch,
    predict_record,
    results_to_csv_bytes,
    scenario_feature_values,
    validate_batch_frame,
    validate_features,
)


@pytest.fixture(scope="module")
def pipelines():
    return load_trusted_pipelines()


@pytest.fixture(scope="module")
def best_models(pipelines):
    return (
        pipelines["classification"]["random_forest"],
        pipelines["regression"]["random_forest_regressor"],
    )


def test_p1_derivation_and_documented_feature_order():
    assert derive_p1(-1.25, -1.25, -1.25) == pytest.approx(3.75)
    defaults = default_feature_values()
    assert list(defaults) == FEATURE_COLUMNS
    assert defaults["p1"] == pytest.approx(3.75)
    assert abs(sum(defaults[name] for name in ("p1", "p2", "p3", "p4"))) < 1e-12
    assert validate_features(defaults) == []


def test_parameter_ranges_match_the_documented_bounds():
    assert set(PARAMETER_RANGES) == {
        "tau1",
        "tau2",
        "tau3",
        "tau4",
        "p2",
        "p3",
        "p4",
        "g1",
        "g2",
        "g3",
        "g4",
    }
    assert PARAMETER_RANGES["tau1"] == (0.5, 10.0)
    assert PARAMETER_RANGES["p2"] == (-2.0, -0.5)
    assert PARAMETER_RANGES["g1"] == (0.05, 1.0)
    assert set(DEFAULT_FREE_VALUES) == set(PARAMETER_RANGES)
    assert set(EXAMPLE_SCENARIOS) == {
        "Stable - heavy damping",
        "Unstable - light damping",
        "Near boundary - mixed signals",
    }


def test_validation_rejects_ranges_signs_and_power_balance():
    values = default_feature_values()
    values["tau1"] = 0.1
    values["p2"] = 0.5
    values["g1"] = 2.0
    values["p1"] = 1.0
    errors = " ".join(validate_features(values))
    assert "tau1 must be between 0.5 and 10" in errors
    assert "p2 must be between -2.0 and -0.5" in errors
    assert "g1 must be between 0.05 and 1.0" in errors
    assert "Power balance violated" in errors
    assert "p2 must be negative" in errors

    values = default_feature_values()
    values["stab"] = 0.0
    assert "Unsupported features: stab" in " ".join(validate_features(values))
    values = default_feature_values()
    del values["tau4"]
    assert "Missing required features: tau4" in " ".join(validate_features(values))
    values = default_feature_values()
    values["g2"] = float("nan")
    assert "g2 must be finite" in " ".join(validate_features(values))


def test_build_feature_frame_enforces_schema_and_order():
    frame = build_feature_frame(default_feature_values())
    assert list(frame.columns) == FEATURE_COLUMNS
    assert frame.shape == (1, 12)
    with pytest.raises(ValueError, match="Missing required features"):
        build_feature_frame({name: 1.0 for name in FEATURE_COLUMNS[:11]})


def test_predict_record_scores_are_bounded_and_consistent(best_models):
    classifier, regressor = best_models
    result = predict_record(classifier, regressor, default_feature_values())
    assert 0.0 <= result["unstable_score"] <= 1.0
    assert np.isfinite(result["predicted_stab"])
    assert result["predicted_class"] in {"stable", "unstable"}
    assert result["predicted_class"] == (
        "unstable" if result["unstable_score"] >= 0.5 else "stable"
    )
    assert result["sign_implied_class"] in {"stable", "unstable", "boundary"}
    assert result["agreement"] in {"agree", "disagree", "boundary"}
    assert result["near_boundary"] == (
        abs(result["predicted_stab"]) <= BOUNDARY_BAND
    )
    assert result["p1"] == pytest.approx(3.75)


def test_zero_predicted_stab_is_explicitly_a_boundary_case():
    assert classify_from_stab(0.0) == "boundary"
    assert classify_from_stab(1e-13) == "boundary"
    assert classify_from_stab(-1e-6) == "stable"
    assert classify_from_stab(1e-6) == "unstable"
    assert agreement_state("boundary", 0.0) == "boundary"
    assert agreement_state("stable", 0.0) == "boundary"
    assert agreement_state("stable", -0.01) == "agree"
    assert agreement_state("stable", 0.01) == "disagree"


def test_batch_validation_rejects_schema_targets_and_bad_rows():
    frame = pd.DataFrame([default_feature_values()])
    assert validate_batch_frame(frame) == []

    with_targets = frame.assign(stab=0.01)
    assert "Unsupported columns" in " ".join(validate_batch_frame(with_targets))

    missing = frame.drop(columns=["tau3"])
    assert "Missing required columns: tau3" in " ".join(
        validate_batch_frame(missing)
    )

    broken_power = frame.copy()
    broken_power.loc[0, "p1"] = 2.0
    assert "Power balance violated" in " ".join(validate_batch_frame(broken_power))

    out_of_range = frame.copy()
    out_of_range.loc[0, "tau1"] = 12.0
    assert "Column tau1 has 1 value(s) outside" in " ".join(
        validate_batch_frame(out_of_range)
    )

    empty = frame.iloc[0:0]
    assert validate_batch_frame(empty) == [
        "The uploaded file contains no data rows."
    ]
    too_many = pd.concat([frame] * (MAX_BATCH_ROWS + 1), ignore_index=True)
    assert "limit is 5,000 rows" in " ".join(validate_batch_frame(too_many))


def test_batch_prediction_and_csv_export_roundtrip(best_models):
    classifier, regressor = best_models
    names = list(EXAMPLE_SCENARIOS)
    frame = pd.DataFrame([scenario_feature_values(name) for name in names])

    results = predict_batch(classifier, regressor, frame)
    assert list(results.columns[:12]) == FEATURE_COLUMNS
    assert len(results) == len(frame)
    assert {"predicted_class", "unstable_score", "predicted_stab", "agreement"} <= set(
        results.columns
    )
    assert results["unstable_score"].between(0.0, 1.0).all()
    assert set(results["predicted_class"]) <= {"stable", "unstable"}
    assert set(results["sign_implied_class"]) <= {"stable", "unstable", "boundary"}

    exported = results_to_csv_bytes(results)
    assert isinstance(exported, bytes)
    reloaded = pd.read_csv(pd.io.common.BytesIO(exported))
    assert len(reloaded) == len(results)
    np.testing.assert_allclose(
        reloaded["predicted_stab"], results["predicted_stab"], atol=1e-9
    )
    assert list(reloaded["agreement"]) == list(results["agreement"])

    with pytest.raises(ValueError, match="Power balance violated"):
        predict_batch(classifier, regressor, frame.assign(p1=1.0))


def test_trusted_pipelines_load_eight_checksum_verified_models(pipelines):
    assert len(pipelines["classification"]) == 5
    assert len(pipelines["regression"]) == 3
    for task in ("classification", "regression"):
        for pipeline in pipelines[task].values():
            assert pipeline.n_features_in_ == len(FEATURE_COLUMNS)


def test_tampered_artifact_checksum_is_rejected(monkeypatch):
    import gridsense.inference as inference

    monkeypatch.setattr(inference, "sha256_file", lambda path: "0" * 64)
    with pytest.raises(ValueError, match="Checksum mismatch"):
        load_trusted_pipelines()


def test_complete_feature_values_rejects_unknown_scenario():
    with pytest.raises(KeyError):
        scenario_feature_values("unknown scenario")
