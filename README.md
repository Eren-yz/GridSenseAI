# GridSense AI

A reproducible, CPU-only data-mining project for **electrical grid stability
analysis** on the UCI *Electrical Grid Stability Simulated Data* set. It audits
the data, freezes a leakage-safe split, trains eight scikit-learn pipelines,
evaluates them on held-out rows, and serves the saved models through a compact
Streamlit dashboard.

**Status:** v1.0.0 post-audit corrective revision. 85 tests passing. CPU only.

> **Simulation notice:** every number comes from a four-node star-system
> simulation with fixed averaging time, coupling strength, and damping. It is
> not a sample of real grid measurements. Results do not establish real-world
> grid reliability, and dashboard output is not operational guidance.

## Dashboard

| Overview | Stability Analyzer |
| --- | --- |
| ![Overview](reports/screenshots/overview.png) | ![Analyzer](reports/screenshots/stability_analyzer.png) |

| Batch inference | Model analysis |
| --- | --- |
| ![Batch](reports/screenshots/batch_inference.png) | ![Model analysis](reports/screenshots/model_analysis.png) |

The app has three pages:

- **Overview** — provenance, simulated class distribution, held-out metrics and
  comparison charts, topology schematic, and limitations.
- **Stability Analyzer** — validated controls for `tau1`–`tau4`, `p2`–`p4`, and
  `g1`–`g4` with documented ranges; derived `p1 = -(p2 + p3 + p4)`; labels from
  the classifier's own `predict()` rule; uncalibrated unstable score; predicted
  `stab`; sign-rule agreement; illustrative presets; and checksum-verified CSV
  batch inference/export. `g` is a coefficient proportional to price elasticity
  (damping and coupling are fixed simulation constants, not input features).
- **Model Analysis** — training-only CV metrics, held-out metrics, confusion
  matrices, ROC/precision–recall curves, post-hoc calibration/Brier diagnostics
  and bootstrap confidence intervals, conditional residuals, regression error
  location, raw vs standardized linear coefficients, feature-importance
  caveats, boundary diagnostics, disagreement performance, and consumer
  permutation sensitivity.

The app reads stored reports and metrics from `reports/*.csv`/`*.json`, verifies
each model's SHA-256 before loading, loads pipelines only for the page or
section that needs them, and never trains, tunes, or simulates. See
[reports/dashboard_report.md](reports/dashboard_report.md).

## Dataset and attribution

**Electrical Grid Stability Simulated Data**, UCI Machine Learning Repository,
dataset ID 471.

- **Author:** Vadim Arzamasov (2018)
- **DOI:** [10.24432/C5PG66](https://doi.org/10.24432/C5PG66)
- **Source:** <https://archive.ics.uci.edu/dataset/471/electrical+grid+stability+simulated+data>
- **License:** [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
- **Methodology:** Schaefer et al. (2016), four-node star-system model
- **Inputs:** `tau1`–`tau4` (reaction times, s), `p1`–`p4` (nominal powers, s⁻²),
  `g1`–`g4` (price-elasticity coefficients, s⁻¹)
- **Targets:** `stab` (maximal real part of the characteristic root) and `stabf`
  (stable/unstable; unstable iff `stab > 0`)

The archive and CSV are preserved in [`data/raw/`](data/raw/) with SHA-256
checksums. Audit details are in
[reports/dataset_metadata.json](reports/dataset_metadata.json) and
[reports/dataset_audit.md](reports/dataset_audit.md). The data have no missing
or non-finite values, duplicate rows/input vectors, or label conflicts; 3,620
records are stable and 6,380 unstable. The 11 free inputs follow a stratified
uniform design (one value per 1/10,000 range stratum), not simple i.i.d. random
draws; pairwise correlations and lag-1 autocorrelations are below 0.02 in
magnitude.

## Results

### Training-only cross-validation (Stage 1)

| Task | Selected model | Settings | Primary CV metric |
| --- | --- | --- | --- |
| Classification | Random Forest | `max_depth=None`, 200 trees | Macro F1 **0.9099 ± 0.0058** |
| Regression | Random Forest Regressor | `max_depth=None`, 200 trees | RMSE **0.0121 ± 0.0002** |

All candidates use the same stratified 5-fold training-only split with scalers
fitted inside pipelines. Selection never uses test rows. Full candidate results:
[reports/model_training_report.md](reports/model_training_report.md).

### Held-out evaluation (Stage 2A)

All eight frozen pipelines were evaluated once on the 2,000-record test
partition (724 stable, 1,276 unstable) without retraining, retuning, or
changing features/splits.

| Task | Model | Held-out result |
| --- | --- | --- |
| Classification | Random Forest | Macro F1 **0.9252**, balanced accuracy 0.9215, ROC-AUC 0.9823 |
| Regression | Random Forest Regressor | RMSE **0.01171**, MAE 0.00901, R² 0.9014 |

Post-hoc diagnostics computed from the same frozen predictions are descriptive
only. They include Brier scores, calibration bins/ECE, percentile bootstrap 95%
intervals, classifier–regressor disagreement performance, conditional residual
diagnostics, regression error location, standardized linear coefficients, and
consumer-column permutation sensitivity. Classification error concentrates in
the diagnostic band `|stab| <= 0.02` (30.9% of rows), whereas regression MAE is
lower inside the band than outside. Details:
[reports/model_evaluation_report.md](reports/model_evaluation_report.md) and
[reports/evaluation_metadata.json](reports/evaluation_metadata.json).

## Architecture

```text
data/raw -> audit/split -> training/CV -> models/*.joblib + metadata
                              |                    |
                              v                    v
              reports/* metrics, figures, diagnostics
                              |
                    reports + inference.py
                              |
                    app.py (Streamlit, 3 pages)
```

| Module | Responsibility |
| --- | --- |
| `src/gridsense/config.py` | Paths, feature order, targets, seeds, boundary band |
| `src/gridsense/data.py` | Raw loading, checksum verification, feature/target extraction |
| `src/gridsense/splitting.py` | Frozen stratified split and duplicate-group safety |
| `src/gridsense/preprocessing.py` | Pipeline construction |
| `src/gridsense/models.py` | Candidate estimators and grids |
| `src/gridsense/training.py` | Training-only CV, selection, refit, persistence |
| `src/gridsense/evaluation.py` | Held-out metrics and post-hoc diagnostics |
| `src/gridsense/inference.py` | Validation, `p1` derivation, scoring, CSV import/export, checksum-verified loading |
| `scripts/*.py` | Acquire, audit, train, evaluate |
| `app.py` | Streamlit dashboard |

## Installation and reproduction

Python **3.12**, CPU only. Pinned dependencies are in
[requirements.txt](requirements.txt) (analysis) and
[requirements-app.txt](requirements-app.txt) (dashboard).

```powershell
uv venv --python 3.12 .venv
uv pip install --python .venv\Scripts\python.exe -r requirements.txt -r requirements-app.txt
.venv\Scripts\python.exe scripts\audit_dataset.py
.venv\Scripts\python.exe scripts\train_models.py
.venv\Scripts\python.exe scripts\evaluate_models.py
.venv\Scripts\python.exe -m pytest -q
.venv\Scripts\streamlit.exe run app.py
```

Open <http://localhost:8501>; deep links accept `?page=Overview`,
`?page=Stability%20Analyzer`, and `?page=Model%20Analysis`. Dataset acquisition script: `scripts/acquire_dataset.py`.

`evaluate_models.py` loads the eight saved pipelines, verifies checksums,
reproduces the single held-out evaluation, writes the report/metadata, and
writes all diagnostic CSVs. The frozen split is 8,000 train / 2,000 test
(`random_state=42`), shared by both tasks; split index SHA-256 starts
`0c83b02b`.

## Method and leakage controls

- Model inputs are exactly the 12 features in fixed order. `stab` never enters
  classification and `stabf` never enters regression; tests verify extra target
  columns are rejected.
- The split was frozen after a duplicate audit; a duplicate-aware group fallback
  exists for safety.
- Hyperparameters come from training-only CV using small grids; the test set is
  used once for the final report and post-hoc diagnostics.
- CPU only; no external APIs, neural networks, or additional datasets.

## Tests and CI

The suite covers data/schema integrity, target exclusion, split reproducibility,
training-only preprocessing, model construction, artifact integrity, evaluation
reproducibility, post-hoc diagnostics, dashboard inference/validation/CSV
exports, checksum/path/error handling, lazy loading, and page rendering via
Streamlit `AppTest`.

```powershell
.venv\Scripts\python.exe -m pytest -q   # 85 passed
```

[`.github/workflows/tests.yml`](.github/workflows/tests.yml) runs tests on
Ubuntu with Python 3.12; it only tests and publishes nothing.

## Limitations

- Simulated data only; the four-node star-system model is not a physical
  simulator and results do not transfer to real grids.
- The unstable score is **uncalibrated**; 0.5 is the pipeline's default decision
  rule, and Brier/ECE diagnostics are descriptive.
- A near-zero mean residual does not establish absence of conditional bias; the
  Random Forest Regressor shows clear conditional bias by prediction quintile.
- Classification error is higher near `stab = 0`; regression errors do not
  concentrate there.
- Raw linear coefficients are unit-dependent; standardized coefficients are
  reported separately. `p1 = -(p2 + p3 + p4)` is an exact linear combination of
  the negative power inputs, so the 12 features have rank 11 and power
  coefficients/permutation importance are unstable.
- Consumers 2–4 are exchangeable in the simulation, but fitted models are not
  permutation invariant; arbitrary consumer indexing affects predictions.
- The 11 free inputs follow a stratified uniform design, not simple i.i.d.
  sampling; naive percentile bootstrap intervals are descriptive approximations.
- Batch inference is synchronous and capped at 5,000 rows.

## Documentation

- [Dataset audit](reports/dataset_audit.md)
- [Training report](reports/model_training_report.md)
- [Evaluation report](reports/model_evaluation_report.md)
- [Dashboard report](reports/dashboard_report.md)
- [Changelog](CHANGELOG.md)
- [v1.0.0 release notes](docs/release_notes_v1.0.0.md)

## Licensing

- **Dataset:** CC BY 4.0; attribution to Vadim Arzamasov (2018) is provided
  above and in `reports/dataset_metadata.json`. No ownership is claimed.
- **Source code:** no licence selected yet. The maintainer recommends MIT
  pending owner approval. Until a `LICENSE` file is approved, no licence rights
  are granted. No copyright holder is invented.

## Attribution

Arzamasov, V. (2018). *Electrical Grid Stability Simulated Data* [Dataset]. UCI
Machine Learning Repository. <https://doi.org/10.24432/C5PG66>. CC BY 4.0.
