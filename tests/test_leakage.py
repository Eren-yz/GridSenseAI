"""Explicit target-leakage prevention tests."""

from __future__ import annotations

import numpy as np
import pytest

from gridsense.config import FEATURE_COLUMNS, TARGET_COLUMNS
from gridsense.data import encode_classification_target, extract_features
from gridsense.models import build_classifier, build_regressor


def test_feature_extraction_never_selects_either_target(dataset):
    X = extract_features(dataset)
    assert list(X.columns) == FEATURE_COLUMNS
    assert len(X.columns) == 12
    assert set(X.columns).isdisjoint(TARGET_COLUMNS)
    assert "stab" not in X.columns
    assert "stabf" not in X.columns


def test_targets_have_distinct_roles_and_are_not_inputs(train_frame):
    X = extract_features(train_frame)
    y_class = encode_classification_target(train_frame["stabf"])
    y_regression = train_frame["stab"].copy()

    assert set(y_class.unique()) == {0, 1}
    assert y_regression.nunique() > 100
    assert y_class.name == "stabf_encoded"
    assert y_regression.name == "stab"
    assert "stab" not in X.columns
    assert "stabf" not in X.columns
    assert not np.array_equal(y_class.to_numpy(), y_regression.to_numpy())


def test_classification_pipeline_uses_only_12_features_and_rejects_targets(train_xy, train_frame):
    X = train_xy["X"]
    y_class = train_xy["y_class"]
    pipeline = build_classifier(
        "logistic_regression", {"alpha": 1.0}
    ).fit(X.head(400), y_class.head(400))

    assert list(pipeline.feature_names_in_) == FEATURE_COLUMNS
    assert pipeline.n_features_in_ == 12
    assert list(pipeline.named_steps["scaler"].feature_names_in_) == FEATURE_COLUMNS
    assert set(pipeline.named_steps["scaler"].feature_names_in_).isdisjoint(TARGET_COLUMNS)

    frame_with_targets = train_frame.iloc[:20][FEATURE_COLUMNS + TARGET_COLUMNS]
    with pytest.raises(ValueError):
        pipeline.predict(frame_with_targets)


def test_regression_pipeline_uses_only_12_features_and_rejects_targets(train_xy, train_frame):
    X = train_xy["X"]
    y_regression = train_xy["y_regression"]
    pipeline = build_regressor("linear_regression").fit(
        X.head(400), y_regression.head(400)
    )

    assert list(pipeline.feature_names_in_) == FEATURE_COLUMNS
    assert pipeline.n_features_in_ == 12
    assert set(pipeline.feature_names_in_).isdisjoint(TARGET_COLUMNS)

    frame_with_targets = train_frame.iloc[:20][FEATURE_COLUMNS + TARGET_COLUMNS]
    with pytest.raises(ValueError):
        pipeline.predict(frame_with_targets)


def test_no_preprocessing_step_receives_target_columns(train_xy):
    X = train_xy["X"]
    y_class = train_xy["y_class"]
    for name in ("logistic_regression", "knn"):
        params = {"alpha": 1.0} if name == "logistic_regression" else {"n_neighbors": 5}
        pipeline = build_classifier(name, params).fit(X.head(300), y_class.head(300))
        scaler = pipeline.named_steps["scaler"]
        assert list(scaler.feature_names_in_) == FEATURE_COLUMNS
        assert scaler.n_features_in_ == 12
