"""Dataset loading, structural validation, target encoding, and duplicate audit."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from .config import (
    CLASS_ENCODING,
    CLASSIFICATION_TARGET,
    EXPECTED_RAW_CSV_SHA256,
    EXPECTED_RAW_CSV_SIZE_BYTES,
    EXPECTED_ROWS,
    FEATURE_COLUMNS,
    RAW_CSV_PATH,
    REGRESSION_TARGET,
    TARGET_COLUMNS,
)


def sha256_file(path: Path | str) -> str:
    """Return the lowercase SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_file_checksum(path: Path | str, expected_sha256: str) -> str:
    """Verify a file digest and fail loudly on any mismatch."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Required dataset file not found: {path}")
    actual = sha256_file(path)
    if actual != expected_sha256:
        raise ValueError(
            f"SHA-256 mismatch for {path.name}: expected {expected_sha256}, "
            f"found {actual}. Re-acquire the official raw file before proceeding."
        )
    return actual


def audit_duplicates(df: pd.DataFrame) -> dict[str, int]:
    """Audit exact duplicate feature vectors and conflicting labels.

    Duplicate grouping uses the original 12 physical input features only.
    Both categorical and continuous targets are checked for conflicts within a
    repeated-input group.
    """
    feature_duplicate_mask = df.duplicated(subset=FEATURE_COLUMNS, keep=False)
    rows_in_duplicate_groups = int(feature_duplicate_mask.sum())
    excess_rows = int(df.duplicated(subset=FEATURE_COLUMNS, keep="first").sum())
    max_group_size = 1
    duplicate_groups = 0
    conflicting_class_groups = 0
    conflicting_regression_groups = 0
    conflicting_label_groups = 0

    if rows_in_duplicate_groups:
        grouped = df.loc[feature_duplicate_mask].groupby(
            FEATURE_COLUMNS, sort=False, dropna=False
        )
        sizes = grouped.size()
        duplicate_groups = int(len(sizes))
        max_group_size = int(sizes.max())
        class_conflicts = grouped[CLASSIFICATION_TARGET].nunique() > 1
        regression_conflicts = grouped[REGRESSION_TARGET].nunique() > 1
        conflicting_class_groups = int(class_conflicts.sum())
        conflicting_regression_groups = int(regression_conflicts.sum())
        conflicting_label_groups = int(
            ((class_conflicts) | (regression_conflicts)).sum()
        )

    return {
        "duplicate_rows_excess": excess_rows,
        "rows_in_duplicate_groups": rows_in_duplicate_groups,
        "duplicate_groups": duplicate_groups,
        "max_group_size": max_group_size,
        "conflicting_class_groups": conflicting_class_groups,
        "conflicting_regression_groups": conflicting_regression_groups,
        "conflicting_label_groups": conflicting_label_groups,
        "exact_duplicate_all_columns_excess": int(df.duplicated().sum()),
    }


def validate_dataset(df: pd.DataFrame, expected_rows: int = EXPECTED_ROWS) -> None:
    """Validate the raw schema and the documented stability sign convention.

    No rows are dropped or modified here. In particular, the original 12
    features are retained even though p1 is algebraically redundant.
    """
    expected_columns = FEATURE_COLUMNS + TARGET_COLUMNS
    if list(df.columns) != expected_columns:
        raise ValueError(
            "Unexpected dataset schema. Expected columns "
            f"{expected_columns}, found {list(df.columns)}."
        )
    if len(df) != expected_rows:
        raise ValueError(
            f"Expected {expected_rows} observations, found {len(df)}."
        )

    for column in FEATURE_COLUMNS + [REGRESSION_TARGET]:
        if not pd.api.types.is_numeric_dtype(df[column]):
            raise ValueError(f"Column {column!r} must be numeric.")
        values = df[column].to_numpy(dtype=float)
        if df[column].isna().any() or not np.isfinite(values).all():
            raise ValueError(f"Column {column!r} contains missing or non-finite values.")

    if df[CLASSIFICATION_TARGET].isna().any():
        raise ValueError("The classification target contains missing values.")
    observed_labels = set(df[CLASSIFICATION_TARGET].astype(str).unique())
    expected_labels = set(CLASS_ENCODING)
    if observed_labels != expected_labels:
        raise ValueError(
            f"Unexpected classification labels: {sorted(observed_labels)}. "
            f"Expected {sorted(expected_labels)}."
        )

    unstable = df[CLASSIFICATION_TARGET].eq("unstable")
    positive = df[REGRESSION_TARGET].gt(0)
    mismatches = int((unstable != positive).sum())
    if mismatches:
        raise ValueError(
            "Target consistency failure: UCI documents unstable iff stab > 0, "
            f"but {mismatches} rows disagree."
        )

    derived_p1 = (df["p2"] + df["p3"] + df["p4"]).abs()
    max_deviation = float((df["p1"] - derived_p1).abs().max())
    if max_deviation > 1e-9:
        raise ValueError(
            "Power-balance check failed: max |p1 - abs(p2 + p3 + p4)| "
            f"= {max_deviation:.3e}, exceeding tolerance 1e-9."
        )

    duplicate_audit = audit_duplicates(df)
    if duplicate_audit["conflicting_label_groups"]:
        raise ValueError(
            "Data integrity problem: identical input feature vectors carry "
            f"conflicting labels in {duplicate_audit['conflicting_label_groups']} groups."
        )


def load_raw_dataset(
    path: Path | str = RAW_CSV_PATH,
    *,
    verify_checksum: bool = True,
    expected_rows: int = EXPECTED_ROWS,
) -> pd.DataFrame:
    """Load the preserved raw CSV and validate its checksum and schema."""
    path = Path(path)
    if verify_checksum:
        verify_file_checksum(path, EXPECTED_RAW_CSV_SHA256)
        if path.stat().st_size != EXPECTED_RAW_CSV_SIZE_BYTES:
            raise ValueError(
                f"Unexpected raw CSV size: {path.stat().st_size} bytes "
                f"(expected {EXPECTED_RAW_CSV_SIZE_BYTES})."
            )
    df = pd.read_csv(path)
    validate_dataset(df, expected_rows=expected_rows)
    return df


def extract_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return only the 12 input features in a fixed, documented order.

    Target columns are never selected. This is the only allowed model input.
    """
    missing = [column for column in FEATURE_COLUMNS if column not in df.columns]
    if missing:
        raise ValueError(f"Input frame is missing required features: {missing}")
    return df.loc[:, FEATURE_COLUMNS].copy()


def encode_classification_target(series: pd.Series) -> pd.Series:
    """Encode stable=0 and unstable=1, failing on missing or unknown labels."""
    if series.isna().any():
        raise ValueError("Classification target contains missing values.")
    unknown = sorted(set(series.astype(str).unique()) - set(CLASS_ENCODING))
    if unknown:
        raise ValueError(f"Unknown classification labels: {unknown}")
    return series.astype(str).map(CLASS_ENCODING).astype("int64").rename("stabf_encoded")


def decode_classification_target(values: np.ndarray | pd.Series) -> np.ndarray:
    """Decode 0/1 class indices back to stable/unstable strings."""
    array = np.asarray(values)
    invalid = sorted(set(np.unique(array).tolist()) - set(CLASS_ENCODING.values()))
    if invalid:
        raise ValueError(f"Invalid encoded class values: {invalid}")
    lookup = {value: label for label, value in CLASS_ENCODING.items()}
    return np.asarray([lookup[int(value)] for value in array], dtype=object)


__all__ = [
    "audit_duplicates",
    "decode_classification_target",
    "encode_classification_target",
    "extract_features",
    "load_raw_dataset",
    "sha256_file",
    "validate_dataset",
    "verify_file_checksum",
]
