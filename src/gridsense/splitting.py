"""Reproducible train/test splitting with duplicate-group leakage protection."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import (
    StratifiedGroupKFold,
    StratifiedKFold,
    StratifiedShuffleSplit,
)

from .config import (
    CLASS_ENCODING,
    CLASSIFICATION_TARGET,
    CV_FOLDS,
    FEATURE_COLUMNS,
    PROCESSED_DIR,
    RANDOM_STATE,
    SPLIT_INDICES_PATH,
    SPLIT_METADATA_PATH,
    TEST_SIZE,
)
from .data import (
    audit_duplicates,
    encode_classification_target,
    extract_features,
    sha256_file,
)


def duplicate_group_ids(df: pd.DataFrame) -> np.ndarray:
    """Assign the same integer id to rows with identical input feature vectors."""
    features = extract_features(df)
    return (
        features.groupby(list(FEATURE_COLUMNS), sort=False, dropna=False)
        .ngroup()
        .to_numpy()
    )


def _group_leak_count(df: pd.DataFrame, train_idx: np.ndarray, test_idx: np.ndarray) -> int:
    groups = duplicate_group_ids(df)
    return int(np.intersect1d(groups[train_idx], groups[test_idx]).size)


def _validate_split_arrays(train_idx: np.ndarray, test_idx: np.ndarray, n_rows: int) -> None:
    train_idx = np.asarray(train_idx, dtype=int)
    test_idx = np.asarray(test_idx, dtype=int)
    if train_idx.ndim != 1 or test_idx.ndim != 1:
        raise ValueError("Split indices must be one-dimensional.")
    if len(np.unique(train_idx)) != len(train_idx) or len(np.unique(test_idx)) != len(test_idx):
        raise ValueError("Split indices contain duplicates within a partition.")
    if np.intersect1d(train_idx, test_idx).size:
        raise ValueError("Train and test indices overlap.")
    if not np.array_equal(np.sort(np.concatenate([train_idx, test_idx])), np.arange(n_rows)):
        raise ValueError("Train and test indices must partition all rows exactly once.")
    if train_idx.min() < 0 or test_idx.min() < 0 or max(train_idx.max(), test_idx.max()) >= n_rows:
        raise ValueError("Split index out of bounds.")


def make_split_indices(
    df: pd.DataFrame,
    *,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> tuple[np.ndarray, np.ndarray, str]:
    """Create the frozen 80/20 split, stratified by stabf.

    If exact duplicate feature vectors exist, a group-aware stratified fallback
    holds out one of five group folds so identical inputs never cross the
    train/test boundary. The official dataset contains no duplicate feature
    vectors, so the reported split uses StratifiedShuffleSplit.
    """
    features = extract_features(df)
    encoded_y = encode_classification_target(df[CLASSIFICATION_TARGET]).to_numpy()
    duplicate_audit = audit_duplicates(df)

    if duplicate_audit["duplicate_groups"] == 0:
        splitter = StratifiedShuffleSplit(
            n_splits=1, test_size=test_size, random_state=random_state
        )
        train_idx, test_idx = next(splitter.split(features, encoded_y))
        method = "StratifiedShuffleSplit"
    else:
        groups = duplicate_group_ids(df)
        splitter = StratifiedGroupKFold(
            n_splits=CV_FOLDS, shuffle=True, random_state=random_state
        )
        folds = list(splitter.split(features, encoded_y, groups))
        target_test_rows = round(len(df) * test_size)
        _, test_idx = min(
            folds, key=lambda fold: (abs(len(fold[1]) - target_test_rows), fold[0].size)
        )
        test_mask = np.zeros(len(df), dtype=bool)
        test_mask[test_idx] = True
        train_idx = np.flatnonzero(~test_mask)
        test_idx = np.flatnonzero(test_mask)
        method = "StratifiedGroupKFold holdout (duplicate-aware fallback)"

    train_idx = np.sort(np.asarray(train_idx, dtype=int))
    test_idx = np.sort(np.asarray(test_idx, dtype=int))
    _validate_split_arrays(train_idx, test_idx, len(df))

    leaked = _group_leak_count(df, train_idx, test_idx)
    if leaked:
        raise ValueError(
            f"Duplicate-input leakage: {leaked} feature groups cross train and test."
        )
    return train_idx, test_idx, method


def make_cv_folds(
    df_train: pd.DataFrame,
    *,
    n_splits: int = CV_FOLDS,
    random_state: int = RANDOM_STATE,
) -> tuple[list[tuple[np.ndarray, np.ndarray]], str]:
    """Build deterministic folds from training records only.

    Folds are stratified by the classification label and reused unchanged for
    both classification and regression, keeping the two tasks comparable.
    Duplicate feature groups are kept together when present.
    """
    features = extract_features(df_train)
    encoded_y = encode_classification_target(df_train[CLASSIFICATION_TARGET]).to_numpy()
    duplicate_audit = audit_duplicates(df_train)

    if duplicate_audit["duplicate_groups"] == 0:
        splitter = StratifiedKFold(
            n_splits=n_splits, shuffle=True, random_state=random_state
        )
        folds = list(splitter.split(features, encoded_y))
        method = "StratifiedKFold"
    else:
        groups = duplicate_group_ids(df_train)
        splitter = StratifiedGroupKFold(
            n_splits=n_splits, shuffle=True, random_state=random_state
        )
        folds = list(splitter.split(features, encoded_y, groups))
        method = "StratifiedGroupKFold (duplicate-aware fallback)"

    if len(folds) != n_splits:
        raise ValueError(f"Expected {n_splits} folds, built {len(folds)}.")
    return folds, method


def _class_counts(df: pd.DataFrame, indices: np.ndarray) -> dict[str, int]:
    counts = (
        df.iloc[indices][CLASSIFICATION_TARGET]
        .value_counts()
        .reindex(list(CLASS_ENCODING))
        .fillna(0)
        .astype(int)
    )
    return {str(label): int(value) for label, value in counts.items()}


def save_split_artifacts(
    df: pd.DataFrame,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    method: str,
    *,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
    dataset_sha256: str,
) -> dict:
    """Persist freeze-ready row indices and split metadata as JSON."""
    train_idx = np.asarray(train_idx, dtype=int)
    test_idx = np.asarray(test_idx, dtype=int)
    _validate_split_arrays(train_idx, test_idx, len(df))
    leaked = _group_leak_count(df, train_idx, test_idx)
    if leaked:
        raise ValueError(f"Cannot persist split: {leaked} duplicate groups cross partitions.")

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    indices_path = Path(SPLIT_INDICES_PATH)
    indices_payload = {
        "train_indices": train_idx.tolist(),
        "test_indices": test_idx.tolist(),
    }
    indices_path.write_text(
        json.dumps(indices_payload, indent=2) + "\n", encoding="utf-8"
    )
    indices_sha256 = sha256_file(indices_path)

    metadata = {
        "stage": "stage_1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dataset_sha256": dataset_sha256,
        "n_rows": int(len(df)),
        "train_size": int(len(train_idx)),
        "test_size": int(len(test_idx)),
        "test_fraction": float(test_size),
        "random_state": int(random_state),
        "method": method,
        "stratified_by": CLASSIFICATION_TARGET,
        "class_encoding": dict(CLASS_ENCODING),
        "duplicate_audit": audit_duplicates(df),
        "duplicate_groups_crossing_split": 0,
        "shared_by_tasks": ["classification", "regression"],
        "train_class_counts": _class_counts(df, train_idx),
        "test_class_counts": _class_counts(df, test_idx),
        "split_indices_file": "data/processed/split_indices.json",
        "split_indices_sha256": indices_sha256,
        "held_out_test_used_for_training_or_selection": False,
    }
    Path(SPLIT_METADATA_PATH).write_text(
        json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return metadata


def load_split_artifacts(
    indices_path: Path | str = SPLIT_INDICES_PATH,
    metadata_path: Path | str = SPLIT_METADATA_PATH,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Load and validate persisted split indices and metadata."""
    indices_path = Path(indices_path)
    metadata_path = Path(metadata_path)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    payload = json.loads(indices_path.read_text(encoding="utf-8"))
    train_idx = np.asarray(payload["train_indices"], dtype=int)
    test_idx = np.asarray(payload["test_indices"], dtype=int)
    _validate_split_arrays(train_idx, test_idx, int(metadata["n_rows"]))
    if len(train_idx) != int(metadata["train_size"]) or len(test_idx) != int(metadata["test_size"]):
        raise ValueError("Split metadata sizes do not match the saved index file.")
    if sha256_file(indices_path) != metadata["split_indices_sha256"]:
        raise ValueError("Split index file checksum does not match split metadata.")
    return train_idx, test_idx, metadata
