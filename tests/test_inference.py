"""Inference, validation, and batch-export tests for the dashboard layer."""

from __future__ import annotations

import io
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from gridsense.config import (
    BOUNDARY_BAND,
    FEATURE_COLUMNS,
    MODEL_METADATA_PATH,
    PROJECT_ROOT,
)
from gridsense.data import sha256_file
from gridsense.inference import (
    DEFAULT_FREE_VALUES,
    EXAMPLE_SCENARIOS,
    MAX_BATCH_ROWS,
    PARAMETER_RANGES,
    ModelArtifactError,
    agreement_state,
    build_feature_frame,
    canonicalize_batch_frame,
    classify_from_stab,
    complete_feature_values,
    default_feature_values,
    derive_p1,
    load_trusted_pipelines,
    predict_batch,
    predict_record,
    read_batch_csv,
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
        "Illustrative A: high reaction times, low price elasticity",
        "Illustrative B: low reaction times, high price elasticity",
        "Illustrative C: intermediate settings, mixed signals",
    }
    assert all("damping" not in name.lower() for name in EXAMPLE_SCENARIOS)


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


@pytest.mark.parametrize("boolean", [True, False, np.bool_(True)])
def test_scalar_validation_rejects_booleans(boolean):
    values = default_feature_values()
    values["tau1"] = boolean
    errors = " ".join(validate_features(values))
    assert "tau1 must be numeric, not boolean" in errors
    with pytest.raises(ValueError, match="not boolean"):
        build_feature_frame(values)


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
    assert result["sign_implied_class"] in {"stable", "unstable", "boundary"}
    assert result["agreement"] in {"agree", "disagree", "boundary"}
    assert result["near_boundary"] == (
        abs(result["predicted_stab"]) <= BOUNDARY_BAND
    )
    assert result["p1"] == pytest.approx(3.75)


class _TieClassifier:
    """Minimal classifier whose predict() sends an exact 0.5 tie to class 0."""

    def predict_proba(self, frame):
        return np.tile([0.5, 0.5], (len(frame), 1))

    def predict(self, frame):
        return np.zeros(len(frame), dtype=int)


class _TieRegressor:
    def predict(self, frame):
        return np.zeros(len(frame), dtype=float)


def test_predict_record_uses_classifier_predict_for_exact_half_ties():
    result = predict_record(
        _TieClassifier(), _TieRegressor(), default_feature_values()
    )
    assert result["unstable_score"] == pytest.approx(0.5)
    assert result["predicted_class"] == "stable"
    assert result["predicted_class"] == (
        "unstable"
        if _TieClassifier().predict(build_feature_frame(default_feature_values()))[0] == 1
        else "stable"
    )


def test_predict_batch_labels_match_classifier_predict_including_ties(
    dataset, split_data, best_models
):
    classifier, regressor = best_models
    test_frame = dataset.iloc[split_data[1]].reset_index(drop=True)
    features = test_frame[FEATURE_COLUMNS].copy()
    probabilities = classifier.predict_proba(features)[:, 1]
    assert int((probabilities == 0.5).sum()) == 10  # exact ties exist in the test set

    results = predict_batch(classifier, regressor, features)
    expected = np.asarray(classifier.predict(features), dtype=int)
    predicted = (results["predicted_class"] == "unstable").astype(int).to_numpy()
    np.testing.assert_array_equal(predicted, expected)
    ties = results.loc[probabilities == 0.5]
    assert set(ties["predicted_class"]) == {"stable"}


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


def test_batch_validation_rejects_duplicate_columns_and_boolean_values():
    frame = pd.DataFrame([default_feature_values()])

    duplicate = pd.concat([frame, frame[["tau1"]]], axis=1)
    errors = " ".join(validate_batch_frame(duplicate))
    assert "Duplicate columns are not allowed: tau1" in errors

    boolean = frame.copy()
    boolean["tau1"] = boolean["tau1"].astype(bool)
    assert "Column tau1 must contain numeric values, not booleans" in " ".join(
        validate_batch_frame(boolean)
    )

    object_boolean = frame.astype({"tau1": object})
    object_boolean.loc[0, "tau1"] = True
    assert "Column tau1 must contain numeric values, not booleans" in " ".join(
        validate_batch_frame(object_boolean)
    )

    invalid = frame.astype({"tau1": object})
    invalid.loc[0, "tau1"] = "not-a-number"
    assert "Column tau1 must contain numeric values only" in " ".join(
        validate_batch_frame(invalid)
    )


def test_read_batch_csv_rejects_duplicate_and_empty_headers(tmp_path):
    header = ",".join(FEATURE_COLUMNS)
    row = ",".join(["5.0"] * len(FEATURE_COLUMNS))
    valid = f"{header}\n{row}\n"
    parsed = read_batch_csv(io.StringIO(valid))
    assert list(parsed.columns) == FEATURE_COLUMNS

    path = tmp_path / "batch.csv"
    path.write_text(valid, encoding="utf-8")
    assert list(read_batch_csv(path).columns) == FEATURE_COLUMNS
    assert list(read_batch_csv(str(path)).columns) == FEATURE_COLUMNS

    duplicate_header = header.replace("tau1", "tau1,tau1", 1)
    duplicate_row = f"{row},5.0"
    with pytest.raises(ValueError, match="Duplicate CSV header names"):
        read_batch_csv(io.StringIO(f"{duplicate_header}\n{duplicate_row}\n"))

    with pytest.raises(ValueError, match="empty column name"):
        read_batch_csv(io.StringIO(f"{header},\n{row},\n"))

    with pytest.raises(ValueError, match="empty"):
        read_batch_csv(io.BytesIO(b""))


def test_batch_scoring_canonicalizes_numeric_inputs_and_exports_safely(best_models):
    classifier, regressor = best_models
    frame = pd.DataFrame([scenario_feature_values(name) for name in EXAMPLE_SCENARIOS])
    string_frame = frame.astype(str)
    assert all(str(dtype) in {"object", "str"} or "string" in str(dtype).lower() for dtype in string_frame.dtypes)

    results = predict_batch(classifier, regressor, string_frame)
    for name in FEATURE_COLUMNS:
        assert pd.api.types.is_float_dtype(results[name].dtype)
        np.testing.assert_allclose(results[name], frame[name], rtol=0, atol=1e-12)

    canonical = canonicalize_batch_frame(string_frame)
    assert all(pd.api.types.is_float_dtype(dtype) for dtype in canonical.dtypes)
    np.testing.assert_allclose(canonical.to_numpy(), frame.to_numpy(), atol=1e-12)

    crafted = pd.DataFrame(
        {
            "note": [
                "=cmd|' /C calc'!A0",
                "+1+1",
                "-2+3",
                "@SUM(1)",
                " =HYPERLINK(\"http://x\")",
                "safe text",
            ],
            "number": [-1.5, 0.0, 2.5, 3.0, 4.0, 5.0],
        }
    )
    exported = results_to_csv_bytes(crafted)
    assert isinstance(exported, bytes)
    reloaded = pd.read_csv(pd.io.common.BytesIO(exported))
    for dangerous in (
        "=cmd|' /C calc'!A0",
        "+1+1",
        "-2+3",
        "@SUM(1)",
        " =HYPERLINK(\"http://x\")",
    ):
        assert f"'{dangerous}" in set(reloaded["note"])
    assert "safe text" in set(reloaded["note"])
    np.testing.assert_allclose(reloaded["number"], crafted["number"])
    assert "'-1.5" not in exported.decode("utf-8")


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


def test_trusted_pipelines_can_load_only_the_required_models():
    selected = load_trusted_pipelines(
        only={
            "classification": {"random_forest"},
            "regression": {"random_forest_regressor"},
        }
    )
    assert set(selected["classification"]) == {"random_forest"}
    assert set(selected["regression"]) == {"random_forest_regressor"}

    curves = load_trusted_pipelines(only={"classification": None})
    assert len(curves["classification"]) == 5
    assert curves["regression"] == {}


def test_tampered_artifact_checksum_is_rejected(monkeypatch):
    import gridsense.inference as inference

    monkeypatch.setattr(inference, "sha256_file", lambda path: "0" * 64)
    with pytest.raises(ValueError, match="Checksum mismatch"):
        load_trusted_pipelines()


def _write_variant_metadata(tmp_path: Path, mutate) -> Path:
    metadata = json.loads(MODEL_METADATA_PATH.read_text(encoding="utf-8"))
    mutate(metadata)
    destination = tmp_path / "model_metadata.json"
    destination.write_text(json.dumps(metadata), encoding="utf-8")
    return destination


def test_artifact_paths_must_stay_in_the_trusted_model_directory(tmp_path):
    def escape(metadata):
        metadata["classification"]["selected_by_model"][0]["artifact"]["path"] = (
            "../outside.joblib"
        )

    variant = _write_variant_metadata(tmp_path, escape)
    with pytest.raises(ModelArtifactError, match="escapes the trusted model directory"):
        load_trusted_pipelines(variant)

    def absolute(metadata):
        metadata["classification"]["selected_by_model"][0]["artifact"]["path"] = str(
            Path(MODEL_METADATA_PATH).resolve().parents[1]
            / "models"
            / "dummy_classifier.joblib"
        )

    variant = _write_variant_metadata(tmp_path, absolute)
    with pytest.raises(ModelArtifactError, match="must be relative"):
        load_trusted_pipelines(variant)


def test_missing_or_corrupted_artifacts_raise_clear_errors(tmp_path):
    with pytest.raises(ModelArtifactError, match="Could not read model metadata"):
        load_trusted_pipelines(tmp_path / "missing_metadata.json")

    def missing(metadata):
        metadata["classification"]["selected_by_model"][0]["artifact"]["path"] = (
            "models/does_not_exist.joblib"
        )

    variant = _write_variant_metadata(tmp_path, missing)
    with pytest.raises(ModelArtifactError, match="Missing model artifact"):
        load_trusted_pipelines(variant)

    corrupt = tmp_path / "corrupt.joblib"
    corrupt.write_bytes(b"this is not a joblib artifact")
    relative = Path(os.path.relpath(corrupt, PROJECT_ROOT)).as_posix()

    def corrupted(metadata):
        entry = metadata["classification"]["selected_by_model"][0]
        entry["artifact"]["path"] = relative
        entry["artifact"]["sha256"] = sha256_file(corrupt)

    variant = _write_variant_metadata(tmp_path, corrupted)
    with pytest.raises(ModelArtifactError, match="Could not load model artifact"):
        load_trusted_pipelines(variant, models_dir=tmp_path)


def test_complete_feature_values_rejects_unknown_scenario():
    with pytest.raises(KeyError):
        scenario_feature_values("unknown scenario")
