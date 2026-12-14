"""Train/test and cross-validation split integrity tests."""

from __future__ import annotations

import numpy as np
import pandas as pd

from gridsense.config import CLASSIFICATION_TARGET, RANDOM_STATE, TEST_SIZE
from gridsense.data import encode_classification_target
from gridsense.splitting import (
    duplicate_group_ids,
    make_cv_folds,
    make_split_indices,
)


def test_frozen_split_sizes_partition_and_metadata(split_data, dataset):
    train_idx, test_idx, metadata = split_data
    assert len(train_idx) == 8_000
    assert len(test_idx) == 2_000
    assert len(train_idx) + len(test_idx) == len(dataset)
    assert np.intersect1d(train_idx, test_idx).size == 0
    assert np.array_equal(
        np.sort(np.concatenate([train_idx, test_idx])), np.arange(len(dataset))
    )
    assert np.all(np.diff(train_idx) > 0)
    assert np.all(np.diff(test_idx) > 0)
    assert metadata["n_rows"] == len(dataset)
    assert metadata["train_size"] == len(train_idx)
    assert metadata["test_size"] == len(test_idx)
    assert metadata["test_fraction"] == TEST_SIZE
    assert metadata["random_state"] == RANDOM_STATE
    assert metadata["method"] == "StratifiedShuffleSplit"
    assert metadata["shared_by_tasks"] == ["classification", "regression"]
    assert metadata["duplicate_groups_crossing_split"] == 0
    assert metadata["held_out_test_used_for_training_or_selection"] is False


def test_split_is_stratified_and_reproducible(split_data, dataset):
    train_idx, test_idx, metadata = split_data
    labels = dataset[CLASSIFICATION_TARGET].to_numpy()
    actual_train = pd.Series(labels[train_idx]).value_counts().to_dict()
    actual_test = pd.Series(labels[test_idx]).value_counts().to_dict()
    assert actual_train == metadata["train_class_counts"]
    assert actual_test == metadata["test_class_counts"]
    assert actual_train == {"unstable": 5104, "stable": 2896}
    assert actual_test == {"unstable": 1276, "stable": 724}

    recreated_train, recreated_test, method = make_split_indices(dataset)
    assert method == metadata["method"]
    np.testing.assert_array_equal(recreated_train, train_idx)
    np.testing.assert_array_equal(recreated_test, test_idx)


def test_no_duplicate_input_group_crosses_train_test(split_data, dataset):
    train_idx, test_idx, _ = split_data
    groups = duplicate_group_ids(dataset)
    assert np.intersect1d(groups[train_idx], groups[test_idx]).size == 0


def test_duplicate_aware_fallback_keeps_groups_together(dataset):
    with_duplicates = pd.concat([dataset, dataset.iloc[:40].copy()], ignore_index=True)
    train_idx, test_idx, method = make_split_indices(with_duplicates)

    assert "duplicate-aware fallback" in method
    assert len(train_idx) + len(test_idx) == len(with_duplicates)
    assert np.intersect1d(train_idx, test_idx).size == 0
    groups = duplicate_group_ids(with_duplicates)
    assert np.intersect1d(groups[train_idx], groups[test_idx]).size == 0
    assert 0.15 < len(test_idx) / len(with_duplicates) < 0.25


def test_cv_folds_are_stratified_disjoint_and_reproducible(train_frame):
    folds, method = make_cv_folds(train_frame)
    assert method == "StratifiedKFold"
    assert len(folds) == 5
    labels = encode_classification_target(train_frame[CLASSIFICATION_TARGET]).to_numpy()

    validation_indices = []
    for train_part, validation_part in folds:
        assert np.intersect1d(train_part, validation_part).size == 0
        assert len(train_part) + len(validation_part) == len(train_frame)
        assert set(labels[validation_part]) == {0, 1}
        assert set(labels[train_part]) == {0, 1}
        validation_indices.extend(validation_part.tolist())

    assert sorted(validation_indices) == list(range(len(train_frame)))

    folds_again, method_again = make_cv_folds(train_frame)
    assert method_again == method
    for first, second in zip(folds, folds_again):
        np.testing.assert_array_equal(first[0], second[0])
        np.testing.assert_array_equal(first[1], second[1])


def test_duplicate_aware_cv_fallback_keeps_groups_together(dataset):
    with_duplicates = pd.concat([dataset, dataset.iloc[:40].copy()], ignore_index=True)
    folds, method = make_cv_folds(with_duplicates)
    assert "StratifiedGroupKFold" in method
    groups = duplicate_group_ids(with_duplicates)
    for train_part, validation_part in folds:
        assert np.intersect1d(groups[train_part], groups[validation_part]).size == 0
