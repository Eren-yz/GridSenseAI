"""Model pipelines and small, reproducible hyperparameter grids."""

from __future__ import annotations

from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.dummy import DummyClassifier, DummyRegressor

from .config import RANDOM_STATE
from .preprocessing import build_pipeline

SCALED_CLASSIFIERS = frozenset({"logistic_regression", "knn"})

CLASSIFICATION_GRID: dict[str, list[dict]] = {
    "dummy_classifier": [{}],
    "logistic_regression": [{"alpha": 0.1}, {"alpha": 1.0}, {"alpha": 10.0}],
    "decision_tree": [{"max_depth": 6}, {"max_depth": 12}, {"max_depth": None}],
    "knn": [{"n_neighbors": 5}, {"n_neighbors": 15}, {"n_neighbors": 31}],
    "random_forest": [{"max_depth": None}, {"max_depth": 12}, {"max_depth": 20}],
}

REGRESSION_GRID: dict[str, list[dict]] = {
    "dummy_regressor": [{}],
    "linear_regression": [{}],
    "random_forest_regressor": [{"max_depth": None}, {"max_depth": 12}],
}

CLASSIFICATION_FIXED_PARAMS: dict[str, dict] = {
    "dummy_classifier": {"strategy": "prior"},
    "logistic_regression": {"max_iter": 5000, "random_state": RANDOM_STATE},
    "decision_tree": {"random_state": RANDOM_STATE},
    "knn": {},
    "random_forest": {
        "n_estimators": 200,
        "random_state": RANDOM_STATE,
        "n_jobs": -1,
    },
}

REGRESSION_FIXED_PARAMS: dict[str, dict] = {
    "dummy_regressor": {"strategy": "mean"},
    "linear_regression": {},
    "random_forest_regressor": {
        "n_estimators": 200,
        "random_state": RANDOM_STATE,
        "n_jobs": -1,
    },
}


def build_classifier(
    name: str,
    params: dict | None = None,
    *,
    random_state: int = RANDOM_STATE,
) -> Pipeline:
    """Build an unfitted classification pipeline from a named configuration."""
    params = dict(params or {})
    if name == "dummy_classifier":
        estimator = DummyClassifier(strategy="prior")
    elif name == "logistic_regression":
        estimator = LogisticRegression(
            max_iter=5000, random_state=random_state, **params
        )
    elif name == "decision_tree":
        estimator = DecisionTreeClassifier(random_state=random_state, **params)
    elif name == "knn":
        estimator = KNeighborsClassifier(**params)
    elif name == "random_forest":
        estimator = RandomForestClassifier(
            n_estimators=200,
            random_state=random_state,
            n_jobs=-1,
            **params,
        )
    else:
        raise ValueError(f"Unknown classification model: {name!r}")
    return build_pipeline(estimator, scale=name in SCALED_CLASSIFIERS)


def build_regressor(
    name: str,
    params: dict | None = None,
    *,
    random_state: int = RANDOM_STATE,
) -> Pipeline:
    """Build an unfitted regression pipeline from a named configuration."""
    params = dict(params or {})
    if name == "dummy_regressor":
        estimator = DummyRegressor(strategy="mean")
    elif name == "linear_regression":
        estimator = LinearRegression(**params)
    elif name == "random_forest_regressor":
        estimator = RandomForestRegressor(
            n_estimators=200,
            random_state=random_state,
            n_jobs=-1,
            **params,
        )
    else:
        raise ValueError(f"Unknown regression model: {name!r}")
    return build_pipeline(estimator, scale=False)


def classification_grid() -> dict[str, list[dict]]:
    """Return a fresh copy of the classification candidate grid."""
    return {name: [dict(params) for params in configs] for name, configs in CLASSIFICATION_GRID.items()}


def regression_grid() -> dict[str, list[dict]]:
    """Return a fresh copy of the regression candidate grid."""
    return {name: [dict(params) for params in configs] for name, configs in REGRESSION_GRID.items()}
