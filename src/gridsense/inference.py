"""Dashboard inference, parameter validation, and batch scoring helpers.

These helpers only call the pipelines saved in Stage 1. No model is retrained,
no threshold is tuned, and all values are simulated-domain diagnostics.
"""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .config import (
    BOUNDARY_BAND,
    FEATURE_COLUMNS,
    MODEL_METADATA_PATH,
    MODELS_DIR,
    PROJECT_ROOT,
)
from .data import sha256_file

ZERO_TOLERANCE = 1e-12
POWER_BALANCE_TOLERANCE = 1e-9
MAX_BATCH_ROWS = 5_000
REQUIRED_BATCH_COLUMNS = list(FEATURE_COLUMNS)
CSV_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")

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

# Illustrative input settings, not physical simulation results. The g inputs
# are coefficients proportional to price elasticity (higher g = more elastic
# response); damping and coupling are fixed simulation constants and are not
# input features. p values are nominal powers in s^-2.
EXAMPLE_SCENARIOS: dict[str, dict[str, float]] = {
    "Illustrative A: high reaction times, low price elasticity": {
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
    "Illustrative B: low reaction times, high price elasticity": {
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
    "Illustrative C: intermediate settings, mixed signals": {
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


class ModelArtifactError(ValueError):
    """Recorded metadata or a saved model artifact failed integrity checks."""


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
    """Return the completed feature values for one illustrative scenario."""
    return complete_feature_values(EXAMPLE_SCENARIOS[name])


def power_balance_residual(values: dict[str, float]) -> float:
    """Return |p1 + p2 + p3 + p4| for a complete feature mapping."""
    return float(
        abs(values["p1"] + values["p2"] + values["p3"] + values["p4"])
    )


def validate_features(values: dict[str, float]) -> list[str]:
    """Validate schema, ranges, signs, and the power balance.

    Returns human-readable errors; an empty list means the record is valid.
    Boolean inputs are rejected rather than silently converted to 0/1.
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
        raw = values[name]
        if isinstance(raw, (bool, np.bool_)):
            errors.append(f"{name} must be numeric, not boolean.")
            continue
        try:
            numeric[name] = float(raw)
        except (TypeError, ValueError):
            errors.append(f"{name} must be numeric.")
            continue
        if not np.isfinite(numeric[name]):
            errors.append(f"{name} must be finite (received {raw!r}).")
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


def _labels_from_classifier_predict(classifier, frame: pd.DataFrame) -> list[str]:
    """Return string labels from the classifier's own predict() output."""
    raw = np.asarray(classifier.predict(frame)).ravel()
    labels: list[str] = []
    for value in raw:
        if isinstance(value, (str, np.str_)):
            label = str(value)
            if label not in {"stable", "unstable"}:
                raise ValueError(f"Unsupported classifier label: {label!r}.")
            labels.append(label)
            continue
        if isinstance(value, (bool, np.bool_)):
            raise ValueError("Unsupported boolean classifier label.")
        try:
            encoded = int(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Unsupported classifier label: {value!r}.") from exc
        if encoded == 0:
            labels.append("stable")
        elif encoded == 1:
            labels.append("unstable")
        else:
            raise ValueError(f"Unsupported encoded classifier label: {value!r}.")
    return labels


def predict_record(
    classifier, regressor, values: dict[str, float]
) -> dict[str, float | str | bool]:
    """Score one validated record with the saved classifier and regressor.

    The class label is taken from ``classifier.predict`` so that exact 0.5
    probability ties follow the estimator's own rule instead of a separate
    threshold comparison.
    """
    frame = build_feature_frame(values)
    probabilities = np.asarray(classifier.predict_proba(frame), dtype=float)[0]
    unstable_score = float(probabilities[1])
    predicted_stab = float(np.asarray(regressor.predict(frame), dtype=float)[0])
    predicted_class = _labels_from_classifier_predict(classifier, frame)[0]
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
    """Validate an uploaded batch against the required 12-feature schema.

    Duplicate columns, duplicate/empty header labels, boolean data, non-numeric
    or non-finite values, range/sign violations, and power-balance violations
    are reported as errors rather than silently coerced.
    """
    errors: list[str] = []
    if not isinstance(df, pd.DataFrame):
        return ["The uploaded batch must be a table of columns and rows."]
    if df.empty:
        return ["The uploaded file contains no data rows."]
    if len(df) > MAX_BATCH_ROWS:
        errors.append(
            f"The uploaded file has {len(df):,} rows; the limit is "
            f"{MAX_BATCH_ROWS:,} rows."
        )
    duplicated = [
        str(name)
        for name in pd.Index(df.columns)[pd.Index(df.columns).duplicated()].unique()
    ]
    if duplicated:
        errors.append(
            "Duplicate columns are not allowed: "
            f"{', '.join(sorted(duplicated))}."
        )

    column_names = [str(name) for name in df.columns]
    missing = [name for name in REQUIRED_BATCH_COLUMNS if name not in column_names]
    unsupported = [name for name in column_names if name not in REQUIRED_BATCH_COLUMNS]
    if missing:
        errors.append(f"Missing required columns: {', '.join(missing)}.")
    if unsupported:
        errors.append(
            "Unsupported columns (target columns and unknown extras are not "
            f"allowed): {', '.join(sorted(unsupported))}."
        )
    if missing or unsupported or duplicated:
        return errors

    converted_columns: dict[str, np.ndarray] = {}
    for name in REQUIRED_BATCH_COLUMNS:
        series = df[name]
        if pd.api.types.is_bool_dtype(series.dtype):
            errors.append(f"Column {name} must contain numeric values, not booleans.")
            continue
        if pd.api.types.is_complex_dtype(series.dtype):
            errors.append(f"Column {name} must contain real numeric values.")
            continue
        if series.dtype == object or pd.api.types.is_string_dtype(series.dtype):
            if series.map(lambda item: isinstance(item, (bool, np.bool_))).any():
                errors.append(
                    f"Column {name} must contain numeric values, not booleans."
                )
                continue
        try:
            converted = pd.to_numeric(series, errors="coerce")
        except (TypeError, ValueError):
            errors.append(f"Column {name} must contain numeric values only.")
            continue
        if converted.isna().any():
            errors.append(f"Column {name} must contain numeric values only.")
            continue
        values = converted.to_numpy(dtype=float)
        if not np.isfinite(values).all():
            errors.append(f"Column {name} must be finite.")
            continue
        converted_columns[name] = values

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

    residual = np.abs(
        converted_columns["p1"]
        + converted_columns["p2"]
        + converted_columns["p3"]
        + converted_columns["p4"]
    )
    broken = np.flatnonzero(residual > POWER_BALANCE_TOLERANCE)
    if broken.size:
        errors.append(
            f"Power balance violated in {broken.size} row(s); first at data row "
            f"{int(broken[0]) + 1}. p1 must equal abs(p2 + p3 + p4)."
        )
    return errors


def canonicalize_batch_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Validate a batch and return canonical float64 feature columns."""
    errors = validate_batch_frame(df)
    if errors:
        raise ValueError(" ".join(errors))
    frame = pd.DataFrame(index=df.index)
    for name in REQUIRED_BATCH_COLUMNS:
        frame[name] = pd.to_numeric(df[name], errors="raise").to_numpy(dtype=float)
    return frame


def _sanitize_csv_cell(value: object) -> object:
    """Neutralize text cells that spreadsheet applications may treat as formulas."""
    if not isinstance(value, str):
        return value
    if value.startswith(CSV_FORMULA_PREFIXES) or value.lstrip(
        " \t\r\n"
    ).startswith(("=", "+", "-", "@")):
        return "'" + value
    return value


def results_to_csv_bytes(results: pd.DataFrame) -> bytes:
    """Serialize scored results as UTF-8 CSV bytes with formula-safe text."""
    export = results.copy()
    for column in export.columns:
        series = export[column]
        if pd.api.types.is_bool_dtype(series.dtype):
            continue
        if not pd.api.types.is_numeric_dtype(series.dtype):
            export[column] = series.map(_sanitize_csv_cell)
    return export.to_csv(index=False).encode("utf-8")


def read_batch_csv(source) -> pd.DataFrame:
    """Read a batch CSV, rejecting duplicate or empty header labels first.

    ``source`` may be a path or a file-like object. The header line is inspected
    before pandas parses the table because pandas silently renames duplicate
    headers (for example ``tau1.1``).
    """
    if hasattr(source, "read"):
        payload = source.read()
        if isinstance(payload, bytes):
            text = payload.decode("utf-8-sig")
        else:
            text = str(payload).lstrip("\ufeff")
    else:
        text = Path(source).read_text(encoding="utf-8-sig")
    try:
        header = next(csv.reader(io.StringIO(text)))
    except StopIteration as exc:
        raise ValueError("The uploaded CSV file is empty.") from exc
    names = [name.strip() for name in header]
    if any(name == "" for name in names):
        raise ValueError("The CSV header contains an empty column name.")
    duplicates = sorted({name for name in names if names.count(name) > 1})
    if duplicates:
        raise ValueError(
            f"Duplicate CSV header names are not allowed: {', '.join(duplicates)}."
        )
    return pd.read_csv(io.StringIO(text))


def predict_batch(classifier, regressor, df: pd.DataFrame) -> pd.DataFrame:
    """Score a validated batch and append prediction columns.

    Feature columns are canonicalized to float64 before scoring and export.
    Predictions use the classifier's own ``predict`` rule; no threshold is
    tuned here.
    """
    features = canonicalize_batch_frame(df)
    probabilities = np.asarray(classifier.predict_proba(features), dtype=float)[:, 1]
    predicted_stab = np.asarray(regressor.predict(features), dtype=float)
    predicted_labels = _labels_from_classifier_predict(classifier, features)

    results = df.copy()
    for name in REQUIRED_BATCH_COLUMNS:
        results[name] = features[name].to_numpy(dtype=float)
    results["predicted_class"] = predicted_labels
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


def load_trusted_pipelines(
    metadata_path: Path | str = MODEL_METADATA_PATH,
    *,
    models_dir: Path | str = MODELS_DIR,
    only: dict[str, set[str] | None] | None = None,
) -> dict[str, dict[str, object]]:
    """Load checksum-verified pipelines whose paths stay in the model directory.

    ``only`` optionally restricts loading to selected tasks/models, for example
    ``{"classification": {"random_forest"}}``. Missing or corrupted metadata or
    artifacts raise ``ModelArtifactError`` instead of leaking raw loader errors.
    """
    metadata_path = Path(metadata_path)
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ModelArtifactError(f"Could not read model metadata: {exc}") from exc
    if metadata.get("stage") != "stage_1":
        raise ModelArtifactError("Expected Stage 1 model metadata for inference.")
    trusted_root = Path(models_dir).resolve()
    pipelines: dict[str, dict[str, object]] = {"classification": {}, "regression": {}}
    for task in ("classification", "regression"):
        if only is not None and task not in only:
            continue
        entries = metadata.get(task, {}).get("selected_by_model")
        if not isinstance(entries, list) or not entries:
            raise ModelArtifactError(f"Model metadata has no entries for {task}.")
        wanted = only.get(task) if only is not None else None
        for entry in entries:
            if not isinstance(entry, dict):
                raise ModelArtifactError(f"Malformed model metadata entry in {task}.")
            name = entry.get("model")
            if not isinstance(name, str) or not name:
                raise ModelArtifactError(f"Model metadata entry in {task} lacks a name.")
            if wanted is not None and name not in wanted:
                continue
            artifact = entry.get("artifact")
            if not isinstance(artifact, dict):
                raise ModelArtifactError(f"Missing artifact metadata for {task}/{name}.")
            relative = artifact.get("path")
            expected = artifact.get("sha256")
            if (
                not isinstance(relative, str)
                or not relative
                or not isinstance(expected, str)
                or len(expected) != 64
            ):
                raise ModelArtifactError(
                    f"Incomplete artifact metadata for {task}/{name}."
                )
            relative_path = Path(relative)
            if relative_path.is_absolute():
                raise ModelArtifactError(
                    f"Model artifact path must be relative: {relative!r}."
                )
            artifact_path = (PROJECT_ROOT / relative_path).resolve()
            if not artifact_path.is_relative_to(trusted_root):
                raise ModelArtifactError(
                    "Model artifact path escapes the trusted model directory: "
                    f"{relative!r}."
                )
            if not artifact_path.is_file():
                raise ModelArtifactError(f"Missing model artifact: {artifact_path}.")
            try:
                actual = sha256_file(artifact_path)
            except OSError as exc:
                raise ModelArtifactError(
                    f"Could not verify model artifact {artifact_path.name}: {exc}"
                ) from exc
            if actual != expected:
                raise ModelArtifactError(f"Checksum mismatch for {artifact_path.name}.")
            try:
                pipeline = joblib.load(artifact_path)
            except Exception as exc:  # noqa: BLE001 - surface a clear integrity error
                raise ModelArtifactError(
                    f"Could not load model artifact {artifact_path.name}: {exc}"
                ) from exc
            pipelines[task][name] = pipeline
    return pipelines


__all__ = [
    "CSV_FORMULA_PREFIXES",
    "DEFAULT_FREE_VALUES",
    "EXAMPLE_SCENARIOS",
    "FREE_PARAMETERS",
    "MAX_BATCH_ROWS",
    "ModelArtifactError",
    "PARAMETER_RANGES",
    "POWER_BALANCE_TOLERANCE",
    "REQUIRED_BATCH_COLUMNS",
    "ZERO_TOLERANCE",
    "agreement_state",
    "build_feature_frame",
    "canonicalize_batch_frame",
    "classify_from_stab",
    "complete_feature_values",
    "default_feature_values",
    "derive_p1",
    "load_trusted_pipelines",
    "power_balance_residual",
    "predict_batch",
    "predict_record",
    "read_batch_csv",
    "results_to_csv_bytes",
    "scenario_feature_values",
    "validate_batch_frame",
    "validate_features",
]
