# GridSense AI

A compact, reproducible data-mining project for **electrical grid stability analysis**
on the UCI *Electrical Grid Stability Simulated Data* set, built as a university
data-mining project and portfolio piece. The project audits the data, freezes a
leakage-safe split, trains eight CPU-only scikit-learn pipelines, evaluates them
once on held-out rows, and serves the saved models through a small Streamlit
dashboard.

**Status:** v1.0.0 — final development stage. 65 tests passing. CPU only.

> **Simulation notice:** every number here comes from a four-node star-system
> simulation with fixed coupling and damping. It is not a sample of real grid
> measurements. These results do **not** establish real-world grid reliability,
> and the dashboard output is not operational guidance.

## Dashboard

| Overview | Stability Analyzer |
| --- | --- |
| ![Overview](reports/screenshots/overview.png) | ![Analyzer](reports/screenshots/stability_analyzer.png) |

| Batch inference | Model analysis |
| --- | --- |
| ![Batch](reports/screenshots/batch_inference.png) | ![Model analysis](reports/screenshots/model_analysis.png) |

The app has three pages:

- **Overview** — provenance, stable/unstable distribution, saved held-out metrics,
  comparison charts, a schematic four-node diagram, and limitations.
- **Stability Analyzer** — `tau1`–`tau4`, `p2`–`p4`, `g1`–`g4` controls with the
  documented ranges and units; automatic `p1 = -(p2 + p3 + p4)`; predicted class,
  **uncalibrated unstable score**, predicted `stab`, and classifier–regressor
  agreement; explicit zero/boundary handling; presets and reset; validated CSV
  batch scoring (1–5,000 rows) with CSV export.
- **Model Analysis** — training-CV and held-out metrics, confusion matrices,
  ROC/precision–recall curves, regression residuals, feature importance,
  boundary-band diagnostics, and an explanation of the higher error near the
  stability boundary.

The app reads saved metrics from `reports/*.csv`/`*.json`, verifies each model's
SHA-256 before loading, caches trusted pipelines, and never trains, tunes, or
simulates. See [reports/dashboard_report.md](reports/dashboard_report.md).

## Dataset and attribution

**Electrical Grid Stability Simulated Data**, UCI Machine Learning Repository,
dataset ID 471.

- **Author:** Vadim Arzamasov (2018)
- **DOI:** [10.24432/C5PG66](https://doi.org/10.24432/C5PG66)
- **Source:** <https://archive.ics.uci.edu/dataset/471/electrical+grid+stability+simulated+data>
- **License:** [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/)
- **Methodology:** Schaefer, B., et al. (2016), *Taming instabilities in power
  grid networks by decentralized control* — the four-node star-system model.
- **Inputs:** `tau1`–`tau4` (reaction times, s), `p1`–`p4` (nominal powers, s⁻²),
  `g1`–`g4` (price-elasticity coefficients, s⁻¹)
- **Targets:** `stab` (maximal real part of the characteristic root) and `stabf`
  (stable/unstable, unstable iff `stab > 0`)

The raw archive and CSV are preserved under [`data/raw/`](data/raw/) with SHA-256
checksums verified by the loader and acquisition script. Feature dictionary,
documented ranges, checksums, and audit statistics live in
[dataset_metadata.json](reports/dataset_metadata.json); the narrative is in
[dataset_audit.md](reports/dataset_audit.md).

Audit findings: no missing or non-finite values; no duplicate rows or input
vectors; no conflicting labels; exact agreement between `stabf` and the sign rule;
3,620 stable and 6,380 unstable records; the power-balance identity holds to
floating-point precision.

## Results

### Training-side cross-validation (Stage 1)

| Task | Selected model | Settings | Primary CV metric |
| --- | --- | --- | --- |
| Classification | Random Forest | `max_depth=None`, 200 trees | Macro F1 **0.9099 ± 0.0058** |
| Regression | Random Forest Regressor | `max_depth=None`, 200 trees | RMSE **0.0121 ± 0.0002** |

The same 5-fold stratified assignments are used for every family, with scalers
fitted inside pipelines. Selection uses training-only CV; the frozen test set was
untouched. Full candidate results: [model_training_report.md](reports/model_training_report.md).

### Final held-out evaluation (Stage 2A)

All eight pipelines were evaluated exactly once on the frozen 2,000-record test
partition (724 stable, 1,276 unstable). Nothing was retrained, retuned, or
re-thresholded.

| Task | Model | Held-out result |
| --- | --- | --- |
| Classification | Random Forest | Macro F1 **0.9252**, balanced accuracy 0.9215, ROC-AUC 0.9823 |
| Regression | Random Forest Regressor | RMSE **0.01171**, MAE 0.00901, R² 0.9014 |

Diagnostics cover permutation/native importance, residual bias, errors inside the
diagnostic boundary band `|stab| <= 0.02` (30.9% of test rows), and
classifier–regressor agreement under the sign rule. Classification error is much
higher inside the band (Random Forest 0.2023 vs 0.0087 outside) because a tiny
regression difference can cross the zero sign boundary. Details:
[model_evaluation_report.md](reports/model_evaluation_report.md),
[evaluation_metadata.json](reports/evaluation_metadata.json).

![Held-out classification metrics](reports/figures/test_classification_metrics.png)

## Architecture

```
                 data/raw (UCI archive + CSV)
                            |
                    gridsense.data / splitting
                            |
        +-------------------+-------------------+
        |                                       |
  preprocessing + models                  reports/*.json (audit)
        |                                       |
  training.py (5-fold CV, refit)         evaluation.py (held-out)
        |                                       |
  models/*.joblib + model_metadata.json   reports/*.csv, figures, metadata
        |                                       |
        +----------> inference.py <-------------+
                         |
              app.py (Streamlit, 3 pages)
```

| Module | Responsibility |
| --- | --- |
| `src/gridsense/config.py` | Paths, feature order, targets, seeds, boundary band |
| `src/gridsense/data.py` | Raw loading, checksum verification, feature/target extraction |
| `src/gridsense/splitting.py` | Frozen stratified split, duplicate-group safety, artifacts |
| `src/gridsense/preprocessing.py` | Pipeline construction (scaling only where required) |
| `src/gridsense/models.py` | Candidate estimators and grids |
| `src/gridsense/training.py` | Training-only CV, selection, refit, persistence |
| `src/gridsense/evaluation.py` | Metrics, importance, residuals, boundary, agreement |
| `src/gridsense/inference.py` | Validation, `p1` derivation, single/batch scoring, checksums |
| `scripts/*.py` | Acquire → audit → train → evaluate pipeline |
| `app.py` | Streamlit dashboard (Overview, Stability Analyzer, Model Analysis) |

## Installation

Python **3.12**, CPU only. Pinned versions are in
[requirements.txt](requirements.txt) (analysis) and
[requirements-app.txt](requirements-app.txt) (dashboard).

```powershell
uv venv --python 3.12 .venv
uv pip install --python .venv\Scripts\python.exe -r requirements.txt -r requirements-app.txt
```

If a certificate validation error appears, use uv's platform store
(`--system-certs`) instead of disabling TLS verification:

```powershell
uv pip install --system-certs --python .venv\Scripts\python.exe -r requirements.txt -r requirements-app.txt
```

The same steps work in a clean temporary environment; Stage 3 verified the suite
there (65 passed) and confirmed model checksums and app startup.

## Reproducibility

```powershell
.venv\Scripts\python.exe scripts\acquire_dataset.py
.venv\Scripts\python.exe scripts\audit_dataset.py
.venv\Scripts\python.exe scripts\train_models.py
.venv\Scripts\python.exe scripts\evaluate_models.py
.venv\Scripts\python.exe -m pytest
.venv\Scripts\streamlit.exe run app.py
```

Open <http://localhost:8501>; deep links accept `?page=Overview`,
`?page=Stability%20Analyzer`, and `?page=Model%20Analysis`.

- `acquire_dataset.py` downloads the official archive only when needed and
  verifies both source checksums.
- `audit_dataset.py` writes dataset metadata, EDA figures, frozen split indices,
  and the audit report.
- `train_models.py` runs training-only CV, refits the selected configuration per
  family, and writes reports, CV CSVs, figures, pipelines, and metadata.
- `evaluate_models.py` loads the eight saved pipelines, verifies checksums,
  evaluates once on frozen test rows, and writes the evaluation report, CSVs,
  figures, and metadata.

Frozen split: 8,000 train / 2,000 test, `random_state=42`, stratified by class,
shared by both tasks; indices SHA-256 `0c83b02b…d8119a`. Dataset, split, eight
model artifacts, CV files, evaluation CSVs, figures, and metadata were re-verified
in Stage 3 (38/38 checksums).

## Method and leakage controls

- Model inputs are exactly the 12 physical features in a fixed order. `stab`
  never enters classification and `stabf` never enters regression.
- Tests pass frames containing both targets to fitted pipelines and verify that
  extra columns are rejected.
- The split was frozen only after a duplicate audit. The official data contain no
  duplicate feature vectors; a duplicate-aware group fallback exists for safety.
- Hyperparameters come from small grids and training-only CV; mean macro F1 and
  mean RMSE select configurations, and spread is the sample standard deviation
  across folds.
- Selection CV can be mildly optimistic because the same folds choose and report.
  The single final held-out evaluation in Stage 2A is therefore reported
  separately and never used for selection.
- CPU only. No neural networks, custom simulator, external APIs, or additional
  datasets.

## Repository layout

```text
GridSenseAI/
├── .github/workflows/tests.yml  # Minimal CI: install + pytest
├── .streamlit/config.toml       # Dark navy / amber dashboard theme
├── app.py                       # Streamlit dashboard (3 pages)
├── CHANGELOG.md
├── docs/release_notes_v1.0.0.md
├── data/
│   ├── raw/                     # Preserved official archive and CSV
│   └── processed/               # Frozen split indices and split metadata
├── models/                      # Eight joblib pipelines and metadata
├── reports/
│   ├── figures/                 # EDA, comparison, and evaluation figures
│   ├── screenshots/             # Dashboard captures (desktop + 1024 px)
│   ├── dataset_audit.md
│   ├── dashboard_report.md
│   ├── model_training_report.md
│   ├── model_evaluation_report.md
│   ├── dataset_metadata.json
│   ├── evaluation_metadata.json
│   └── *_cv_results.csv, *_cv_folds.csv, test_*metrics/analysis*.csv
├── scripts/                     # acquire → audit → train → evaluate
├── src/gridsense/               # Library modules (see Architecture)
├── tests/                       # 65 focused pytest tests
├── requirements.txt             # Analysis dependencies (pinned)
├── requirements-app.txt         # Streamlit dependency (pinned)
└── pytest.ini
```

## Tests and CI

The suite covers dataset schema and integrity, target encoding, explicit target
exclusion, split reproducibility and duplicate-group safety, training-only
preprocessing, model construction, prediction validity, saved-artifact integrity,
metadata consistency, joblib roundtrip consistency, Stage 2A evaluation
consistency, dashboard inference (ranges, power balance, zero boundary, batch
validation, CSV export, checksum verification), and page rendering through
Streamlit's `AppTest`.

```powershell
.venv\Scripts\python.exe -m pytest -q   # 65 passed
```

[`.github/workflows/tests.yml`](.github/workflows/tests.yml) runs the suite on
Ubuntu with Python 3.12 for pushes and pull requests. It is a test workflow only;
it does not publish anything.

## Licensing

- **Dataset:** CC BY 4.0. Attribution is required and provided under
  [Dataset and attribution](#dataset-and-attribution) and in
  [reports/dataset_metadata.json](reports/dataset_metadata.json). The dataset is
  redistributed here under the same licence; no ownership is claimed.
- **Source code:** no licence has been selected yet. The maintainer recommends
  **MIT** for the source code, pending owner approval. Until a `LICENSE` file is
  approved and added, the code carries no grant of rights. No copyright holder
  name is invented in this repository.

## Limitations

- Simulated data only. The four-node star-system model is not a physical
  simulator and the dashboard is not a reliability or planning tool.
- Held-out scores describe this simulated distribution; they do not transfer to
  real grids, other topologies, or other operating conditions.
- The unstable score is **uncalibrated**; 0.5 is the pipeline's default decision
  rule and is not tuned or presented as a calibrated probability.
- Classifier–regressor agreement is a sign-rule diagnostic, not ground truth.
- `p1` is algebraically redundant and retained to preserve the documented
  representation.
- Batch inference is synchronous and capped at 5,000 rows.

## Documentation

- [Dataset audit](reports/dataset_audit.md)
- [Training report](reports/model_training_report.md)
- [Evaluation report](reports/model_evaluation_report.md)
- [Dashboard report](reports/dashboard_report.md)
- [Changelog](CHANGELOG.md)
- [v1.0.0 release notes](docs/release_notes_v1.0.0.md)

## Attribution

Dataset citation: Arzamasov, V. (2018). *Electrical Grid Stability Simulated
Data* [Dataset]. UCI Machine Learning Repository.
<https://doi.org/10.24432/C5PG66>. Licensed under CC BY 4.0.
