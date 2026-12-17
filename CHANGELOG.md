# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project intends
to use [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.0.0] - 2026-12-15

First complete, locally verified release. Simulated-data project; not validated
for real-world grid operations.

### Added

- **Stage 1 — data audit and training.** Reproducible acquisition with checksum
  verification, dataset audit, frozen stratified 80/20 split shared by both tasks,
  leakage-safe preprocessing, training-only 5-fold CV, and eight saved pipelines
  (five classifiers, three regressors) with full metadata and figures.
- **Stage 2A — held-out evaluation.** One-time evaluation of all eight pipelines
  on the 2,000-record frozen test set, plus permutation/native feature importance,
  residual diagnostics, stability-boundary analysis (`|stab| <= 0.02`), and
  classifier–regressor agreement.
- **Stage 2B — Streamlit dashboard.** Overview, Stability Analyzer, and Model
  Analysis pages; documented parameter ranges; derived `p1`; uncalibrated
  unstable score; predicted `stab`; explicit zero/boundary handling; presets;
  validated CSV batch inference with export; checksum-verified model loading.
- **Stage 3 — release preparation.** Repository audit, isolated-environment test
  run, small-viewport and CSV-download verification, final README, this changelog,
  v1.0.0 release notes, and a minimal GitHub Actions test workflow.
- Focused tests for evaluation consistency, dashboard inference, batch validation,
  CSV roundtrip, checksum rejection, and page rendering (`AppTest`).

### Changed

- Dashboard dependency pinned separately in `requirements-app.txt` so the Stage 1
  analysis environment in `requirements.txt` stays unchanged.
- README rewritten around installation, architecture, results, reproducibility,
  licensing, and limitations.

### Corrected in the post-audit revision (2026-12-17)

- Inference labels now come from the classifier's own `predict()` rule so exact
  0.5 probability ties are handled consistently.
- Batch CSV import rejects duplicate/empty headers, duplicate columns, booleans,
  and invalid numeric values; validated feature columns are canonicalized to
  float64; CSV text exports neutralize spreadsheet formula prefixes.
- Artifact loading restricts paths to the trusted model directory, requires
  checksum verification, and reports missing/corrupted artifacts as clear
  errors without crashing pages. Startup inference computations were removed;
  pipelines and report tables load only for the page/section that needs them.
- Scenario names now describe illustrative price-elasticity settings instead of
  implying physical damping simulations; `g` is documented as a coefficient
  proportional to price elasticity.
- Evaluation report and dashboard now distinguish conditional residuals from
  mean bias, correct the claim that regression errors concentrate near the
  boundary, separate raw vs standardized linear coefficients, document
  collinearity/importance limitations, and add clearly labeled post-hoc
  diagnostics (Brier/calibration, bootstrap CIs, disagreement performance,
  sampling structure, consumer permutation sensitivity).
- README simplified; screenshots and reports updated. Focused behavioral
  regression tests replaced tautological checks.

### Verified

- 85 tests pass in the project environment.
- 38/38 original artifact checksums match recorded SHA-256 values; original
  dataset, split, models, and metric CSVs were not changed by the revision.
- All three dashboard pages render without console errors at 1440 px and 1024 px.
- Batch CSV scoring and both CSV downloads work in a real browser.
- No machine-specific paths, credentials, or secret values are tracked.

### Known limitations

- All data are simulated; scores do not transfer to real grids.
- The unstable score is uncalibrated; Brier/ECE diagnostics describe this and
  are post-hoc only.
- A near-zero mean residual does not prove the absence of conditional bias;
  classification error concentrates near `stab = 0`, regression errors do not.
- `p1` is redundant by construction (`rank 11` for 12 features) and retained
  intentionally; power coefficients/importance are unstable. Fitted models are
  also sensitive to permuting exchangeable consumers 2–4.
- The 11 free inputs use a stratified uniform design (one value per 1/10,000
  range stratum), not simple i.i.d. sampling.
- Source-code licensing is pending owner approval (MIT recommended); the dataset
  remains CC BY 4.0.
