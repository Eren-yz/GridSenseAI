"""Shared fixtures for the Stage 1 test suite."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_PATH = PROJECT_ROOT / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

from gridsense.data import (  # noqa: E402
    encode_classification_target,
    extract_features,
    load_raw_dataset,
)
from gridsense.splitting import load_split_artifacts  # noqa: E402


@pytest.fixture(scope="session")
def dataset():
    return load_raw_dataset()


@pytest.fixture(scope="session")
def split_data():
    train_idx, test_idx, metadata = load_split_artifacts()
    return train_idx, test_idx, metadata


@pytest.fixture(scope="session")
def train_frame(dataset, split_data):
    train_idx = split_data[0]
    return dataset.iloc[train_idx].reset_index(drop=True)


@pytest.fixture(scope="session")
def train_xy(train_frame):
    return {
        "X": extract_features(train_frame),
        "y_class": encode_classification_target(train_frame["stabf"]),
        "y_regression": train_frame["stab"].copy(),
    }
