"""Dashboard inference, parameter validation, and batch scoring helpers.

These helpers only call the pipelines saved in Stage 1. No model is retrained,
no threshold is tuned, and all values are simulated-domain diagnostics.
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .config import (
    BOUNDARY_BAND,
    FEATURE_COLUMNS,
    MODEL_METADATA_PATH,
)
from .data import sha256_file

ZERO_TOLERANCE = 1e-12
POWER_BALANCE_TOLERANCE = 1e-9
MAX_BATCH_ROWS = 5_000
REQUIRED_BATCH_COLUMNS = list(FEATURE_COLUMNS)

# Documented UCI ranges for the free inputs. p1 is derived, not entered.
PARAMETER_RANGES: dict[str, tuple[float, float]] = {
    "tau1": (0.5, 10.0),
    "tau2": (0.5, 10.0),
    "tau3": (0.5, 10.0),
    "tau4": (0.5, 10.0),
    "p2": (-2.0, -0.5),
    "p3": (-2.0, -0.5),
    "p4": (-2.0, -0.5),
    "g1": (0.05, 1.0),
    "g2": (0.05, 1.0),
    "g3": (0.05, 1.0),
    "g4": (0.05, 1.0),
}
FREE_PARAMETERS = tuple(PARAMETER_RANGES)

# Midpoints of the documented ranges; p1 follows from the power identity.
DEFAULT_FREE_VALUES: dict[str, float] = {
    "tau1": 5.25,
    "tau2": 5.25,
    "tau3": 5.25,
    "tau4": 5.25,
    "p2": -1.25,
    "p3": -1.25,
    "p4": -1.25,
    "g1": 0.525,
    "g2": 0.525,
    "g3": 0.525,
    "g4": 0.525,
}

EXAMPLE_SCENARIOS: dict[str, dict[str, float]] = {
    "Stable - heavy damping": {
        "tau1": 9.0,
        "tau2": 9.0,
        "tau3": 9.0,
        "tau4": 9.0,
        "p2": -2.0,
        "p3": -2.0,
        "p4": -2.0,
        "g1": 0.1,
        "g2": 0.1,
        "g3": 0.1,
        "g4": 0.1,
    },
    "Unstable - light damping": {
        "tau1": 5.0,
        "tau2": 5.0,
        "tau3": 5.0,
        "tau4": 5.0,
        "p2": -0.5,
        "p3": -0.5,
        "p4": -0.5,
        "g1": 1.0,
        "g2": 1.0,
        "g3": 1.0,
        "g4": 1.0,
    },
    "Near boundary - mixed signals": {
        "tau1": 7.0,
        "tau2": 7.0,
        "tau3": 7.0,
        "tau4": 7.0,
        "p2": -1.6,
        "p3": -1.6,
        "p4": -1.6,
        "g1": 0.3,
        "g2": 0.3,
        "g3": 0.3,
        "g4": 0.3,
    },
}


def derive_p1(p2: float, p3: float, p4: float) -> float:
    """Return p1 from the documented power identity p1 + p2 + p3 + p4 = 0."""
    return float(-(p2 + p3 + p4))


def complete_feature_values(free_values: dict[str, float]) -> dict[str, float]:
    """Add the derived p1 and return all 12 inputs in documented order."""
    values = {name: float(free_values[name]) for name in FREE_PARAMETERS}
    values["p1"] = derive_p1(values["p2"], values["p3"], values["p4"])
    return {name: values[name] for name in FEATURE_COLUMNS}


def default_feature_values() -> dict[str, float]:
    """Return the midpoint defaults with a derived p1."""
    return complete_feature_values(DEFAULT_FREE_VALUES)


def scenario_feature_values(name: str) -> dict[str, float]:
    """Return the completed feature values for one documented scenario."""
    return complete_feature_values(EXAMPLE_SCENARIOS[name])


def power_balance_residual(values: dict[str, float]) -> float:
    """Return |p1 + p2 + p3 + p4| for a complete feature mapping."""
    return float(
        abs(values["p1"] + values["p2"] + values["p3"] + values["p4"])
    )


def validate_features(values: dict[str, float]) -> list[str]:
    """Validate schema, ranges, signs, and the power balance.

    Returns human-readable errors; an empty list means the record is valid.
    """
    errors: list[str] = []
    missing = [name for name in FEATURE_COLUMNS if name not in values]
    extra = [name for name in values if name not in FEATURE_COLUMNS]
    if missing:
        errors.append(f"Missing required features: {', '.join(missing)}.")
    if extra:
        errors.append(f"Unsupported features: {', '.join(sorted(extra))}.")
    if missing or extra:
        return errors

    numeric: dict[str, float] = {}
    for name in FEATURE_COLUMNS:
        try:
            numeric[name] = float(values[name])
        except (TypeError, ValueError):
            errors.append(f"{name} must be numeric.")
            continue
        if not np.isfinite(numeric[name]):
            errors.append(f"{name} must be finite (received {values[name]!r}).")
    if errors:
        return errors

    for name, (low, high) in PARAMETER_RANGES.items():
        value = numeric[name]
        if value < low or value > high:
            errors.append(
                f"{name} must be between {low} and {high} (received {value:g})."
            )

    for name in ("p2", "p3", "p4"):
        if numeric[name] >= 0:
            errors.append(f"{name} must be negative (received {numeric[name]:g}).")
    if numeric["p1"] <= 0:
        errors.append(f"p1 must be positive (received {numeric['p1']:g}).")

    expected_p1 = abs(numeric["p2"] + numeric["p3"] + numeric["p4"])
    if abs(numeric["p1"] - expected_p1) > POWER_BALANCE_TOLERANCE:
        errors.append(
            "Power balance violated: p1 must equal abs(p2 + p3 + p4) = "
            f"{expected_p1:.6f} (received {numeric['p1']:.6f})."
        )
    return errors


def build_feature_frame(values: dict[str, float]) -> pd.DataFrame:
    """Validate one record and return a one-row frame in documented order."""
    errors = validate_features(values)
    if errors:
        raise ValueError(" ".join(errors))
    row = {name: float(values[name]) for name in FEATURE_COLUMNS}
    return pd.DataFrame([row], columns=FEATURE_COLUMNS)


def classify_from_stab(predicted_stab: float) -> str:
    """Apply the documented sign rule, flagging an exact zero as boundary."""
    if abs(float(predicted_stab)) <= ZERO_TOLERANCE:
        return "boundary"
    return "unstable" if float(predicted_stab) > 0 else "stable"


def agreement_state(predicted_class: str, predicted_stab: float) -> str:
    """Compare the classifier label with the class implied by the regressor."""
    if predicted_class == "boundary" or abs(float(predicted_stab)) <= ZERO_TOLERANCE:
        return "boundary"
    implied = "unstable" if float(predicted_stab) > 0 else "stable"
    return "agree" if implied == predicted_class else "disagree"


def predict_record(
    classifier, regressor, values: dict[str, float]
) -> dict[str, float | str | bool]:
    """Score one validated record with the saved classifier and regressor."""
    frame = build_feature_frame(values)
    probabilities = np.asarray(classifier.predict_proba(frame), dtype=float)[0]
    unstable_score = float(probabilities[1])
    predicted_stab = float(np.asarray(regressor.predict(frame), dtype=float)[0])
    predicted_class = "unstable" if unstable_score >= 0.5 else "stable"
    return {
        "predicted_class": predicted_class,
        "unstable_score": unstable_score,
        "predicted_stab": predicted_stab,
        "sign_implied_class": classify_from_stab(predicted_stab),
        "agreement": agreement_state(predicted_class, predicted_stab),
        "at_boundary": abs(predicted_stab) <= ZERO_TOLERANCE,
        "near_boundary": abs(predicted_stab) <= BOUNDARY_BAND,
        "p1": float(values["p1"]),
    }


def validate_batch_frame(df: pd.DataFrame) -> list[str]:
    """Validate an uploaded batch against the required 12-feature schema."""
    errors: list[str] = []
    if df.empty:
        return ["The uploaded file contains no data rows."]
    if len(df) > MAX_BATCH_ROWS:
        errors.append(
            f"The uploaded file has {len(df):,} rows; the limit is "
            f"{MAX_BATCH_ROWS:,} rows."
        )

    missing = [name for name in REQUIRED_BATCH_COLUMNS if name not in df.columns]
    unsupported = [name for name in df.columns if name not in REQUIRED_BATCH_COLUMNS]
    if missing:
        errors.append(f"Missing required columns: {', '.join(missing)}.")
    if unsupported:
        errors.append(
            "Unsupported columns (target columns and unknown extras are not "
            f"allowed): {', '.join(sorted(unsupported))}."
        )
    if missing:
        return errors

    frame = df.loc[:, REQUIRED_BATCH_COLUMNS]
    for name in REQUIRED_BATCH_COLUMNS:
        converted = pd.to_numeric(frame[name], errors="coerce")
        if converted.isna().any():
            errors.append(f"Column {name} must contain numeric values only.")
            continue
        values = converted.to_numpy(dtype=float)
        if not np.isfinite(values).all():
            errors.append(f"Column {name} must be finite.")
            continue
        if name in PARAMETER_RANGES:
            low, high = PARAMETER_RANGES[name]
            outside = np.flatnonzero((values < low) | (values > high))
            if outside.size:
                errors.append(
                    f"Column {name} has {outside.size} value(s) outside "
                    f"[{low}, {high}], first at data row {int(outside[0]) + 1}."
                )
        if name in ("p2", "p3", "p4") and (values >= 0).any():
            errors.append(f"Column {name} must contain negative values.")
        if name == "p1" and (values <= 0).any():
            errors.append("Column p1 must contain positive values.")

    if errors:
        return errors

    numeric = frame.apply(pd.to_numeric, errors="coerce")
    residual = (numeric["p1"] + numeric["p2"] + numeric["p3"] + numeric["p4"]).abs()
    broken = np.flatnonzero(residual.to_numpy(dtype=float) > POWER_BALANCE_TOLERANCE)
    if broken.size:
        errors.append(
            f"Power balance violated in {broken.size} row(s); first at data row "
            f"{int(broken[0]) + 1}. p1 must equal abs(p2 + p3 + p4)."
        )
    return errors


def predict_batch(classifier, regressor, df: pd.DataFrame) -> pd.DataFrame:
    """Score a validated batch and append prediction columns.

    Input columns are preserved. Predictions use the classifier's default 0.5
    probability decision rule; no threshold is tuned here.
    """
    errors = validate_batch_frame(df)
    if errors:
        raise ValueError(" ".join(errors))

    features = df.loc[:, REQUIRED_BATCH_COLUMNS].copy()
    probabilities = np.asarray(classifier.predict_proba(features), dtype=float)[:, 1]
    predicted_stab = np.asarray(regressor.predict(features), dtype=float)

    results = df.copy()
    results["predicted_class"] = np.where(probabilities >= 0.5, "unstable", "stable")
    results["unstable_score"] = probabilities
    results["predicted_stab"] = predicted_stab
    results["sign_implied_class"] = [
        classify_from_stab(value) for value in predicted_stab
    ]
    results["agreement"] = [
        agreement_state(label, value)
        for label, value in zip(results["predicted_class"], predicted_stab)
    ]
    results["near_boundary"] = np.abs(predicted_stab) <= BOUNDARY_BAND
    return results


def results_to_csv_bytes(results: pd.DataFrame) -> bytes:
    """Serialize scored results as UTF-8 CSV bytes for download."""
    return results.to_csv(index=False).encode("utf-8")


def load_trusted_pipelines(
    metadata_path: Path | str = MODEL_METADATA_PATH,
) -> dict[str, dict[str, object]]:
    """Load the saved pipelines after verifying every recorded checksum."""
    metadata_path = Path(metadata_path)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata.get("stage") != "stage_1":
        raise ValueError("Expected Stage 1 model metadata for inference.")
    project_root = metadata_path.resolve().parents[1]
    pipelines: dict[str, dict[str, object]] = {"classification": {}, "regression": {}}
    for task in ("classification", "regression"):
        for entry in metadata[task]["selected_by_model"]:
            artifact_path = project_root / entry["artifact"]["path"]
            if not artifact_path.is_file():
                raise FileNotFoundError(f"Missing model artifact: {artifact_path}")
            if sha256_file(artifact_path) != entry["artifact"]["sha256"]:
                raise ValueError(f"Checksum mismatch for {artifact_path.name}.")
            pipelines[task][entry["model"]] = joblib.load(artifact_path)
    return pipelines


__all__ = [
    "DEFAULT_FREE_VALUES",
    "EXAMPLE_SCENARIOS",
    "FREE_PARAMETERS",
    "MAX_BATCH_ROWS",
    "PARAMETER_RANGES",
    "POWER_BALANCE_TOLERANCE",
    "REQUIRED_BATCH_COLUMNS",
    "ZERO_TOLERANCE",
    "agreement_state",
    "build_feature_frame",
    "classify_from_stab",
    "complete_feature_values",
    "default_feature_values",
    "derive_p1",
    "load_trusted_pipelines",
    "power_balance_residual",
    "predict_batch",
    "predict_record",
    "results_to_csv_bytes",
    "scenario_feature_values",
    "validate_batch_frame",
    "validate_features",
]
