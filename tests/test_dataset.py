"""Dataset schema, integrity, target encoding, and source documentation tests."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from gridsense.config import (
    CLASS_ENCODING,
    CLASSIFICATION_TARGET,
    DATASET_METADATA_PATH,
    EXPECTED_RAW_CSV_SHA256,
    EXPECTED_RAW_CSV_SIZE_BYTES,
    EXPECTED_RAW_ZIP_SHA256,
    EXPECTED_RAW_ZIP_SIZE_BYTES,
    FEATURE_COLUMNS,
    RAW_CSV_PATH,
    RAW_ZIP_PATH,
    REGRESSION_TARGET,
    TARGET_COLUMNS,
)
from gridsense.data import (
    audit_duplicates,
    decode_classification_target,
    encode_classification_target,
    sha256_file,
    validate_dataset,
)


def test_dataset_schema_and_dimensions(dataset):
    assert dataset.shape == (10_000, 14)
    assert list(dataset.columns) == FEATURE_COLUMNS + TARGET_COLUMNS
    assert len(FEATURE_COLUMNS) == 12
    assert TARGET_COLUMNS == ["stab", "stabf"]
    assert set(FEATURE_COLUMNS).isdisjoint(TARGET_COLUMNS)

    for column in FEATURE_COLUMNS + [REGRESSION_TARGET]:
        assert pd.api.types.is_numeric_dtype(dataset[column]), column
    assert not pd.api.types.is_numeric_dtype(dataset[CLASSIFICATION_TARGET])


def test_dataset_has_no_missing_or_nonfinite_values(dataset):
    assert int(dataset.isna().sum().sum()) == 0
    numeric = dataset[FEATURE_COLUMNS + [REGRESSION_TARGET]].to_numpy(dtype=float)
    assert np.isfinite(numeric).all()


def test_raw_files_match_recorded_checksums_and_sizes():
    assert sha256_file(RAW_CSV_PATH) == EXPECTED_RAW_CSV_SHA256
    assert RAW_CSV_PATH.stat().st_size == EXPECTED_RAW_CSV_SIZE_BYTES
    assert sha256_file(RAW_ZIP_PATH) == EXPECTED_RAW_ZIP_SHA256
    assert RAW_ZIP_PATH.stat().st_size == EXPECTED_RAW_ZIP_SIZE_BYTES
    assert EXPECTED_RAW_CSV_SHA256 == "7afc3154fed9cd65258b3403b60381fe6b0d832bf817a1ea4866395d05a84a83"


def test_class_distribution_and_documented_sign_convention(dataset):
    counts = dataset[CLASSIFICATION_TARGET].value_counts().to_dict()
    assert counts == {"unstable": 6380, "stable": 3620}
    assert dataset[REGRESSION_TARGET].eq(0).sum() == 0
    sign_rule = dataset[REGRESSION_TARGET].gt(0).equals(
        dataset[CLASSIFICATION_TARGET].eq("unstable")
    )
    assert sign_rule, "unstable must correspond exactly to stab > 0"
    assert dataset.loc[dataset[REGRESSION_TARGET].gt(0), REGRESSION_TARGET].min() > 0
    assert dataset.loc[dataset[REGRESSION_TARGET].le(0), REGRESSION_TARGET].max() < 0


def test_classification_target_encoding_roundtrip(dataset):
    encoded = encode_classification_target(dataset[CLASSIFICATION_TARGET])
    assert encoded.dtype == np.int64
    assert set(encoded.unique()) == {0, 1}
    assert int(encoded.sum()) == 6380
    decoded = decode_classification_target(encoded)
    np.testing.assert_array_equal(decoded, dataset[CLASSIFICATION_TARGET].to_numpy())
    assert CLASS_ENCODING == {"stable": 0, "unstable": 1}


def test_invalid_or_missing_classification_labels_are_rejected():
    with pytest.raises(ValueError, match="Unknown classification labels"):
        encode_classification_target(pd.Series(["stable", "unknown"]))
    with pytest.raises(ValueError, match="missing"):
        encode_classification_target(pd.Series(["stable", None]))
    with pytest.raises(ValueError, match="Invalid encoded class values"):
        decode_classification_target(np.array([0, 2]))


def test_zero_stab_is_treated_as_stable_per_documentation(dataset):
    sample = dataset.head(50).copy()
    sample.loc[sample.index[0], REGRESSION_TARGET] = 0.0
    sample.loc[sample.index[0], CLASSIFICATION_TARGET] = "stable"
    validate_dataset(sample, expected_rows=len(sample))


def test_mismatched_sign_and_label_is_rejected(dataset):
    sample = dataset.head(50).copy()
    row = sample.index[0]
    sample.loc[row, CLASSIFICATION_TARGET] = (
        "stable" if sample.loc[row, CLASSIFICATION_TARGET] == "unstable" else "unstable"
    )
    with pytest.raises(ValueError, match="Target consistency failure"):
        validate_dataset(sample, expected_rows=len(sample))


def test_duplicate_audit_reports_no_duplicates_in_source(dataset):
    audit = audit_duplicates(dataset)
    assert audit["duplicate_rows_excess"] == 0
    assert audit["rows_in_duplicate_groups"] == 0
    assert audit["duplicate_groups"] == 0
    assert audit["conflicting_label_groups"] == 0
    assert audit["exact_duplicate_all_columns_excess"] == 0


def test_duplicate_audit_detects_conflicting_labels(dataset):
    row = dataset.iloc[[0]][FEATURE_COLUMNS].copy()
    conflicting = pd.concat([row, row], ignore_index=True)
    conflicting[REGRESSION_TARGET] = [-0.01, 0.01]
    conflicting[CLASSIFICATION_TARGET] = ["stable", "unstable"]

    audit = audit_duplicates(conflicting)
    assert audit["duplicate_groups"] == 1
    assert audit["conflicting_label_groups"] == 1
    with pytest.raises(ValueError, match="conflicting labels"):
        validate_dataset(conflicting, expected_rows=2)


def test_power_balance_identity_and_redundancy(dataset):
    derived = (dataset["p2"] + dataset["p3"] + dataset["p4"]).abs()
    assert float((dataset["p1"] - derived).abs().max()) < 1e-9
    assert float((dataset["p1"] + dataset["p2"] + dataset["p3"] + dataset["p4"]).abs().max()) < 1e-9
    assert np.linalg.matrix_rank(dataset[FEATURE_COLUMNS].to_numpy(dtype=float)) == 11
    assert len(FEATURE_COLUMNS) == 12, "p1 redundancy must not trigger feature removal"


def test_documented_dataset_metadata_is_complete(dataset):
    metadata = json.loads(DATASET_METADATA_PATH.read_text(encoding="utf-8"))
    assert metadata["stage"] == "stage_1"
    assert metadata["authors"] == ["Vadim Arzamasov"]
    assert metadata["doi"] == "10.24432/C5PG66"
    assert "CC BY 4.0" in metadata["license"]
    assert metadata["license_url"] == "https://creativecommons.org/licenses/by/4.0/"
    assert metadata["source_url"].startswith("https://archive.ics.uci.edu/dataset/471")
    assert metadata["download_url"].endswith("electrical+grid+stability+simulated+data.zip")
    assert metadata["dimensions"] == {
        "rows": 10_000,
        "columns": 14,
        "features": 12,
        "target_columns": 2,
    }
    assert metadata["columns"]["features"] == FEATURE_COLUMNS
    assert metadata["columns"]["targets"] == TARGET_COLUMNS
    assert metadata["files"]["csv"]["sha256"] == EXPECTED_RAW_CSV_SHA256
    assert metadata["files"]["archive"]["sha256"] == EXPECTED_RAW_ZIP_SHA256
    assert metadata["files"]["csv"]["size_bytes"] == EXPECTED_RAW_CSV_SIZE_BYTES
    assert metadata["files"]["archive"]["size_bytes"] == EXPECTED_RAW_ZIP_SIZE_BYTES
    assert metadata["feature_metadata"].keys() == set(FEATURE_COLUMNS)
    for feature in FEATURE_COLUMNS:
        entry = metadata["feature_metadata"][feature]
        assert entry["definition"].strip()
        assert entry["unit"].strip()
        assert entry["documented_range"].strip()
    assert "non-predictive" in metadata["feature_metadata"]["p1"]["role"]
    assert metadata["quality"] == {"missing_values": 0, "non_finite_values": 0}
    assert metadata["target_relationship"]["label_mismatches"] == 0
    assert metadata["target_relationship"]["stab_exact_zero_rows"] == 0
    assert metadata["duplicate_audit"]["duplicate_groups"] == 0
    assert metadata["redundancy"]["linear_rank_of_12_features"] == 11
    assert metadata["class_counts"] == {"stable": 3620, "unstable": 6380}
    assert metadata["power_balance"]["max_abs_deviation"] < 1e-9
