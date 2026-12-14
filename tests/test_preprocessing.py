"""Training-only preprocessing and pipeline-scaling tests."""

from __future__ import annotations

import numpy as np
from sklearn.preprocessing import StandardScaler

from gridsense.models import (
    SCALED_CLASSIFIERS,
    build_classifier,
    build_regressor,
    classification_grid,
    regression_grid,
)
from gridsense.preprocessing import build_pipeline
from gridsense.splitting import make_cv_folds


def test_scaling_steps_are_inside_required_pipelines():
    for name, configurations in classification_grid().items():
        pipeline = build_classifier(name, configurations[0])
        if name in SCALED_CLASSIFIERS:
            assert "scaler" in pipeline.named_steps
            assert isinstance(pipeline.named_steps["scaler"], StandardScaler)
        else:
            assert "scaler" not in pipeline.named_steps

    for name, configurations in regression_grid().items():
        pipeline = build_regressor(name, configurations[0])
        assert "scaler" not in pipeline.named_steps


def test_build_pipeline_only_adds_scaler_when_requested():
    from sklearn.linear_model import LinearRegression

    unscaled = build_pipeline(LinearRegression(), scale=False)
    scaled = build_pipeline(LinearRegression(), scale=True)
    assert list(unscaled.named_steps) == ["model"]
    assert list(scaled.named_steps) == ["scaler", "model"]


def test_pipeline_scaler_is_fitted_on_training_rows_only(train_frame, train_xy):
    X = train_xy["X"]
    y_class = train_xy["y_class"]
    folds, _ = make_cv_folds(train_frame)
    fit_rows, validation_rows = folds[0]

    for name, params in (
        ("logistic_regression", {"alpha": 1.0}),
        ("knn", {"n_neighbors": 5}),
    ):
        pipeline = build_classifier(name, params)
        pipeline.fit(X.iloc[fit_rows], y_class.iloc[fit_rows])
        scaler = pipeline.named_steps["scaler"]

        assert scaler.n_samples_seen_ == len(fit_rows)
        np.testing.assert_allclose(
            scaler.mean_, X.iloc[fit_rows].mean().to_numpy(), rtol=1e-12, atol=1e-12
        )
        assert not np.allclose(
            scaler.mean_, X.iloc[validation_rows].mean().to_numpy(), rtol=1e-8, atol=1e-9
        )
        assert not np.allclose(
            scaler.mean_, X.mean().to_numpy(), rtol=1e-8, atol=1e-9
        )
