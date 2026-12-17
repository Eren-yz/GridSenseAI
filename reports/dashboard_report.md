# GridSense AI — Dashboard Application Report (Stage 2B, post-audit)

## Purpose and scope

The dashboard is a lightweight Streamlit layer over the Stage 1 pipelines and
Stage 2A evaluation artifacts. It only performs inference with the eight saved
joblib pipelines on the fixed 12-feature schema. It never trains, tunes
thresholds, simulates physics, calls external services, or produces operational
recommendations. All data are from the simulated UCI four-node star-system
dataset.

## Stack and artifacts

- Python 3.12.13, scikit-learn 1.10.0, pandas 3.1.2, matplotlib 3.11.2.
- Streamlit 1.68.0, pinned in `requirements-app.txt` (the Stage 1
  `requirements.txt` is intentionally unchanged).
- Dark navy/amber theme via `.streamlit/config.toml` and a small CSS layer in
  `app.py`.
- `src/gridsense/inference.py` handles validation, `p1` derivation, scoring,
  batch CSV import/export, and checksum-verified loading.
- Every model load verifies SHA-256 from `models/model_metadata.json` and
  restricts artifact paths to the trusted `models/` directory. Missing or
  corrupted artifacts raise a clear `ModelArtifactError` handled by the page.
- Startup performs no inference and loads no models; metadata only is read. Each
  page/section reads only the report CSV it needs and loads only the pipelines it
  uses: the analyzer loads Random Forest classifier/regressor, and Model Analysis
  loads classification pipelines only for its curves.

## Pages

### Overview

Dataset provenance table, simulated record/class counts, best held-out macro F1
and RMSE, held-out metric tables and comparison charts, topology schematic, and
limitations. The limitations note that the simulation uses fixed averaging time,
coupling strength, and damping; `g` is a coefficient proportional to price
elasticity; the free inputs follow a stratified uniform design rather than
simple i.i.d. sampling; `p1` is redundant/collinear; and fitted models are
sensitive to permuting exchangeable consumers.

### Stability Analyzer

Eleven numeric controls (`tau1`–`tau4` in s, `p2`–`p4` in s⁻², `g1`–`g4` in s⁻¹)
bounded by documented ranges. `p1 = -(p2 + p3 + p4)` is derived and displayed.

- Class labels follow the saved classifier's own `predict()` rule, including
  exact 0.5 probability ties; no separate `>= 0.5` rule is applied.
- The uncalibrated unstable score, predicted `stab`, and sign-rule agreement are
  shown with explicit zero/boundary handling.
- Three clearly labeled **illustrative** presets describe price-elasticity/
  reaction-time settings (not physical simulator runs): Illustrative A (high
  reaction times, low price elasticity) → Stable, score 0.465, `stab -0.0281`,
  Agree; Illustrative B (low reaction times, high price elasticity) → Unstable,
  score 0.880, `stab +0.0983`, Agree; Illustrative C (intermediate, mixed
  signals) → Unstable, score 0.550, `stab -0.0004`, Disagree. Reset restores the
  documented midpoints.

Batch CSV inference accepts 1–5,000 rows with exactly the 12 features in any
order. Duplicate or empty headers, duplicate DataFrame columns, target/unknown
or missing columns, booleans, non-numeric/non-finite values, range/sign errors,
and power-balance violations are rejected with clear messages. Validated numeric
columns are canonicalized to float64 before scoring/export; CSV text cells are
neutralized against spreadsheet formula injection. Results show stable/unstable/
near-boundary counts and are downloadable.

### Model Analysis

- Training-CV and held-out classification metrics, confusion matrices, and
  frozen-model ROC/precision–recall curves.
- Post-hoc Brier score, 10-bin calibration/ECE, and percentile bootstrap 95%
  confidence intervals (labeled as post-hoc; not used for selection).
- Regression metrics, residual summary, conditional residuals by prediction
  quintile (correcting the claim that a near-zero mean residual proves no
  conditional bias), and regression error-location diagnostics (correcting the
  claim that regression errors concentrate near the boundary).
- Feature importance with collinearity/permutation caveats and a raw vs
  standardized Linear Regression coefficient table (`p1` redundancy gives rank
  11 for 12 features).
- Boundary-band classification vs regression comparison, classifier–regressor
  agreement with post-hoc disagreement accuracy on disagreements, and consumer
  2–4 permutation sensitivity averaged over all six permutations.

## Tests

Focused behavioral regression tests:

- `tests/test_inference.py` (22): `p1` derivation, ranges/sign/power-balance,
  boolean/invalid numeric rejection, duplicate columns/CSV headers, exact 0.5
  classifier ties, canonical float64 outputs, CSV formula sanitization, batch
  path/upload parsing, zero-boundary semantics, checksum/path/missing/corrupted
  artifact rejection, lazy model selection, and unknown-scenario handling.
- `tests/test_dashboard.py` (6): Overview rendering, analyzer controls and
  predictions, parameter updates, illustrative presets/reset, Model Analysis
  tables/curves/corrected explanations, and graceful handling of missing/
  corrupted artifacts without breaking Overview.
- `tests/test_evaluation.py` (17): frozen-metric reproduction, calibration/Brier,
  confidence intervals, disagreement performance, conditional residuals, error
  location, raw vs standardized coefficients/rank, consumer permutation,
  independent simulation-sampling verification, and corrected report wording.

Full suite: **85 passed** (`.venv\Scripts\python.exe -m pytest -q`).

## Browser verification

Served with
`.venv\Scripts\streamlit.exe run app.py --server.port 8501 --server.headless true`
and verified in headless Chrome via CDP:

- All three pages rendered at 1440 px; the 1024 px overview has no horizontal
  overflow (`scrollWidth == innerWidth`).
- Analyzer defaults: `Derived p1 3.7500`, `Unstable`, score `1.000`, `+0.0475`,
  `Agree`.
- Batch CSV scoring and both template/scored CSV downloads produce expected
  files; invalid batches are rejected by validation tests.
- Model Analysis exposes held-out metrics, post-hoc diagnostics, 7 images, and
  corrected boundary/importance/permutation text.

## Screenshots

| File | Content |
| --- | --- |
| `reports/screenshots/overview.png` | Overview page, full height (1440 px) |
| `reports/screenshots/stability_analyzer.png` | Analyzer defaults and controls (1440 px) |
| `reports/screenshots/batch_inference.png` | Valid batch scored, export available (1440 px) |
| `reports/screenshots/model_analysis.png` | Model Analysis, full height (1440 px) |
| `reports/screenshots/responsive_1024.png` | Overview at 1024 px, no horizontal overflow |

## Limitations

- Simulated data only; the four-node star-system model is not a physical
  simulator and the dashboard is not a grid-reliability tool.
- The unstable score is uncalibrated; Brier/ECE and confidence intervals are
  descriptive post-hoc diagnostics computed from frozen predictions.
- A near-zero mean residual does not establish absence of conditional bias;
  classification error concentrates near `stab = 0`, regression errors do not.
- Raw linear coefficients are unit-dependent; `p1` is exactly collinear with
  negative `p2`–`p4`, and feature importance is unstable under correlated inputs.
- The 11 free inputs use a stratified uniform design, not simple i.i.d. sampling;
  fitted models are not invariant to permuting exchangeable consumers 2–4.
- Batch scoring is synchronous and capped at 5,000 rows.
