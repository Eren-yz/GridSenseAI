"""Model construction, required families, and prediction-validity tests."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier

from gridsense.config import FEATURE_COLUMNS, RANDOM_STATE
from gridsense.data import encode_classification_target, extract_features
from gridsense.models import (
    build_classifier,
    build_regressor,
    classification_grid,
    regression_grid,
)

EXPECTED_CLASSIFIERS = {
    "dummy_classifier",
    "logistic_regression",
    "decision_tree",
    "knn",
    "random_forest",
}
EXPECTED_REGRESSORS = {"dummy_regressor", "linear_regression", "random_forest_regressor"}


@pytest.fixture(scope="module")
def fitted_small_models(train_frame):
    sample = train_frame.head(320).reset_index(drop=True)
    X = extract_features(sample)
    y_class = encode_classification_target(sample["stabf"])
    y_regression = sample["stab"].copy()

    classifiers = {
        name: build_classifier(name, configurations[0]).fit(X, y_class)
        for name, configurations in classification_grid().items()
    }
    regressors = {
        name: build_regressor(name, configurations[0]).fit(X, y_regression)
        for name, configurations in regression_grid().items()
    }
    return {"X": X, "classifiers": classifiers, "regressors": regressors}


def test_required_model_families_and_compact_grids():
    assert set(classification_grid()) == EXPECTED_CLASSIFIERS
    assert set(regression_grid()) == EXPECTED_REGRESSORS
    assert sum(len(values) for values in classification_grid().values()) == 13
    assert sum(len(values) for values in regression_grid().values()) == 4
    assert all(len(values) <= 3 for values in classification_grid().values())
    assert all(len(values) <= 2 for values in regression_grid().values())


def test_pipeline_estimators_and_fixed_parameters():
    expected_classes = {
        "dummy_classifier": DummyClassifier,
        "logistic_regression": LogisticRegression,
        "decision_tree": DecisionTreeClassifier,
        "knn": KNeighborsClassifier,
        "random_forest": RandomForestClassifier,
    }
    for name, expected_class in expected_classes.items():
        pipeline = build_classifier(name, classification_grid()[name][0])
        assert isinstance(pipeline.named_steps["model"], expected_class)
        if name == "dummy_classifier":
            assert pipeline.named_steps["model"].strategy == "prior"
        if name == "random_forest":
            assert pipeline.named_steps["model"].n_estimators == 200
        if name in {"logistic_regression", "decision_tree", "random_forest"}:
            assert pipeline.named_steps["model"].random_state == RANDOM_STATE

    expected_regressors = {
        "dummy_regressor": DummyRegressor,
        "linear_regression": LinearRegression,
        "random_forest_regressor": RandomForestRegressor,
    }
    for name, expected_class in expected_regressors.items():
        pipeline = build_regressor(name, regression_grid()[name][0])
        assert isinstance(pipeline.named_steps["model"], expected_class)
        if name == "dummy_regressor":
            assert pipeline.named_steps["model"].strategy == "mean"
        if name == "random_forest_regressor":
            assert pipeline.named_steps["model"].n_estimators == 200
            assert pipeline.named_steps["model"].random_state == RANDOM_STATE


def test_unknown_model_names_are_rejected():
    with pytest.raises(ValueError, match="Unknown classification model"):
        build_classifier("not_a_model")
    with pytest.raises(ValueError, match="Unknown regression model"):
        build_regressor("not_a_model")


def test_classifiers_make_valid_probability_predictions(fitted_small_models):
    X = fitted_small_models["X"]
    for name, pipeline in fitted_small_models["classifiers"].items():
        assert list(pipeline.feature_names_in_) == FEATURE_COLUMNS, name
        labels = pipeline.predict(X)
        probabilities = pipeline.predict_proba(X)
        assert labels.shape == (len(X),), name
        assert set(np.unique(labels)) <= {0, 1}, name
        assert list(pipeline.named_steps["model"].classes_) == [0, 1], name
        assert probabilities.shape == (len(X), 2), name
        assert np.isfinite(probabilities).all(), name
        assert ((probabilities >= 0.0) & (probabilities <= 1.0)).all(), name
        np.testing.assert_allclose(probabilities.sum(axis=1), 1.0, atol=1e-9)


def test_regressors_make_valid_finite_predictions(fitted_small_models):
    X = fitted_small_models["X"]
    for name, pipeline in fitted_small_models["regressors"].items():
        assert list(pipeline.feature_names_in_) == FEATURE_COLUMNS, name
        predictions = pipeline.predict(X)
        assert predictions.shape == (len(X),), name
        assert np.isfinite(predictions).all(), name
