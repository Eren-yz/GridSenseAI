"""Project-wide constants, paths, and dataset documentation facts."""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
MODELS_DIR = PROJECT_ROOT / "models"

RAW_ZIP_PATH = RAW_DIR / "electrical_grid_stability_simulated_data.zip"
RAW_CSV_PATH = RAW_DIR / "Data_for_UCI_named.csv"
SPLIT_INDICES_PATH = PROCESSED_DIR / "split_indices.json"
SPLIT_METADATA_PATH = PROCESSED_DIR / "split_metadata.json"
DATASET_METADATA_PATH = REPORTS_DIR / "dataset_metadata.json"
MODEL_METADATA_PATH = MODELS_DIR / "model_metadata.json"

RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_FOLDS = 5

# Stage 2A analysis-only definition: a record is near the stability boundary
# when the continuous target is within this absolute distance of the zero
# decision boundary (unstable iff stab > 0). It is not a model threshold.
BOUNDARY_BAND = 0.02

FEATURE_COLUMNS = [
    "tau1",
    "tau2",
    "tau3",
    "tau4",
    "p1",
    "p2",
    "p3",
    "p4",
    "g1",
    "g2",
    "g3",
    "g4",
]
CLASSIFICATION_TARGET = "stabf"
REGRESSION_TARGET = "stab"
TARGET_COLUMNS = [REGRESSION_TARGET, CLASSIFICATION_TARGET]
CLASS_ENCODING = {"stable": 0, "unstable": 1}
CLASS_NAMES = {0: "stable", 1: "unstable"}
POSITIVE_CLASS = 1  # unstable

# Official UCI Machine Learning Repository source (dataset ID 471).
DATASET_TITLE = "Electrical Grid Stability Simulated Data"
DATASET_UCI_ID = 471
DATASET_AUTHORS = ("Vadim Arzamasov",)
DATASET_PUBLICATION_YEAR = 2018
DATASET_DOI = "10.24432/C5PG66"
DATASET_LICENSE = "Creative Commons Attribution 4.0 International (CC BY 4.0)"
DATASET_LICENSE_URL = "https://creativecommons.org/licenses/by/4.0/"
DATASET_SOURCE_URL = (
    "https://archive.ics.uci.edu/dataset/471/"
    "electrical+grid+stability+simulated+data"
)
DATASET_DOWNLOAD_URL = (
    "https://archive.ics.uci.edu/static/public/471/"
    "electrical+grid+stability+simulated+data.zip"
)
DATASET_CITATION = (
    "Arzamasov, V. (2018). Electrical Grid Stability Simulated Data [Dataset]. "
    "UCI Machine Learning Repository. https://doi.org/10.24432/C5PG66"
)
METHODOLOGY_REFERENCE = (
    "Schaefer, B., et al. (2016). Taming instabilities in power grid networks "
    "by decentralized control. The European Physical Journal Special Topics, "
    "225(3), 569-582."
)
FIXED_SIMULATION_PARAMETERS = {
    "averaging_time": "2 s",
    "coupling_strength": "8 s^-2",
    "damping": "0.1 s^-1",
}

EXPECTED_ROWS = 10_000
EXPECTED_RAW_ZIP_SIZE_BYTES = 2_418_013
EXPECTED_RAW_CSV_SIZE_BYTES = 2_417_871
EXPECTED_RAW_ZIP_SHA256 = (
    "32eeb20cf1877127aade7c9a76a6ab6f2ff1fdd05270bc591d549f26c7402cad"
)
EXPECTED_RAW_CSV_SHA256 = (
    "7afc3154fed9cd65258b3403b60381fe6b0d832bf817a1ea4866395d05a84a83"
)

# Feature definitions, units, and documented ranges transcribed from the UCI
# dataset page. The UCI variable table leaves some unit cells blank; those
# cases are recorded explicitly rather than inferred.
FEATURE_METADATA = {
    "tau1": {
        "definition": "Reaction time of the participant; the value for the electricity producer.",
        "unit": "s",
        "documented_range": "[0.5, 10] s",
        "role": "input feature",
    },
    "tau2": {
        "definition": "Reaction time of the participant (consumer node 2).",
        "unit": "s",
        "documented_range": "[0.5, 10] s",
        "role": "input feature",
    },
    "tau3": {
        "definition": "Reaction time of the participant (consumer node 3).",
        "unit": "s",
        "documented_range": "[0.5, 10] s",
        "role": "input feature",
    },
    "tau4": {
        "definition": "Reaction time of the participant (consumer node 4).",
        "unit": "s",
        "documented_range": "[0.5, 10] s",
        "role": "input feature",
    },
    "p1": {
        "definition": (
            "Nominal power produced at the central producer; defined as "
            "p1 = abs(p2 + p3 + p4). UCI describes p1 as non-predictive, "
            "but it is retained in the 12-feature representation."
        ),
        "unit": "s^-2 (implied by the UCI p1 formula; variable table lists no unit)",
        "documented_range": "Derived from p2, p3, p4; not separately bounded",
        "role": "input feature (documented as non-predictive; retained)",
    },
    "p2": {
        "definition": "Nominal power consumed at consumer node 2.",
        "unit": "s^-2 (UCI additional information; variable table lists no unit)",
        "documented_range": "[-0.5, -2] s^-2 (as written in UCI notes)",
        "role": "input feature",
    },
    "p3": {
        "definition": "Nominal power consumed at consumer node 3.",
        "unit": "s^-2 (UCI additional information; variable table lists no unit)",
        "documented_range": "[-0.5, -2] s^-2 (as written in UCI notes)",
        "role": "input feature",
    },
    "p4": {
        "definition": "Nominal power consumed at consumer node 4.",
        "unit": "s^-2 (UCI additional information; variable table lists no unit)",
        "documented_range": "[-0.5, -2] s^-2 (as written in UCI notes)",
        "role": "input feature",
    },
    "g1": {
        "definition": (
            "Coefficient gamma proportional to price elasticity; the value for "
            "the electricity producer."
        ),
        "unit": "s^-1",
        "documented_range": "[0.05, 1] s^-1",
        "role": "input feature",
    },
    "g2": {
        "definition": "Coefficient gamma proportional to price elasticity (consumer node 2).",
        "unit": "s^-1",
        "documented_range": "[0.05, 1] s^-1",
        "role": "input feature",
    },
    "g3": {
        "definition": "Coefficient gamma proportional to price elasticity (consumer node 3).",
        "unit": "s^-1",
        "documented_range": "[0.05, 1] s^-1",
        "role": "input feature",
    },
    "g4": {
        "definition": "Coefficient gamma proportional to price elasticity (consumer node 4).",
        "unit": "s^-1",
        "documented_range": "[0.05, 1] s^-1",
        "role": "input feature",
    },
}

TARGET_METADATA = {
    "stab": {
        "definition": (
            "Continuous stability target: maximal real part of the "
            "characteristic-equation root. A positive value denotes linear "
            "instability according to the UCI documentation."
        ),
        "unit": "Not stated in the UCI variable table",
        "role": "regression target; forbidden as a classification input",
    },
    "stabf": {
        "definition": (
            "Categorical stability label (stable/unstable) derived from the sign "
            "of stab; unstable is the positive classification class."
        ),
        "unit": "categorical",
        "role": "classification target; forbidden as a regression input",
    },
}
