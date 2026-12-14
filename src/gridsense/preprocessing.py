"""Learned preprocessing kept inside each model pipeline."""

from __future__ import annotations

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def build_pipeline(estimator, *, scale: bool) -> Pipeline:
    """Attach an unfitted StandardScaler to the pipeline when scaling is required.

    The transformer is never fitted outside the pipeline, so it only sees the
    current training fold or the complete training partition at final refit.
    """
    steps = []
    if scale:
        steps.append(("scaler", StandardScaler()))
    steps.append(("model", estimator))
    return Pipeline(steps)
