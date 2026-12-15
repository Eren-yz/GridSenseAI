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

### Verified

- 65 tests pass in the project environment and in a clean temporary environment.
- 38/38 artifact checksums match recorded SHA-256 values (dataset, split, eight
  models, CV files, evaluation CSVs, figures).
- All three dashboard pages render without console errors at 1440 px and 1024 px.
- Batch CSV scoring and both CSV downloads work in a real browser.
- No machine-specific paths, credentials, or secret values are tracked.

### Known limitations

- All data are simulated; scores do not transfer to real grids.
- The unstable score is uncalibrated and must not be read as a probability.
- `p1` is redundant by construction and retained intentionally.
- Source-code licensing is pending owner approval (MIT recommended); the dataset
  remains CC BY 4.0.
