# GridSense AI — Dashboard Application Report (Stage 2B)

## Purpose and scope

Stage 2B adds a lightweight Streamlit dashboard on top of the Stage 1 pipelines
and the Stage 2A evaluation artifacts. The app only performs inference with the
eight saved joblib pipelines on the fixed 12-feature schema. It does not train,
tune thresholds, simulate physics, call external services, or produce operational
recommendations. All displayed data comes from the simulated UCI four-node
star-system dataset.

## Stack and artifacts

- Python 3.12.13, scikit-learn 1.10.0, pandas 3.1.2, matplotlib 3.11.2.
- Streamlit 1.68.0, pinned in `requirements-app.txt` (the Stage 1
  `requirements.txt` is intentionally unchanged).
- Dark navy theme with amber accents via `.streamlit/config.toml` plus a small
  CSS layer in `app.py`.
- `src/gridsense/inference.py` holds validation, derivation, prediction, batch,
  and checksum-verification helpers.
- Every model load verifies the SHA-256 recorded in `models/model_metadata.json`;
  a mismatch aborts startup. Pipelines and test-set predictions are cached per
  server process. Metrics, CV results, figures, boundary diagnostics, and
  agreement come from `reports/*.csv`, `reports/*.json`, and `reports/figures/`.

## Pages

### Overview

Dataset provenance table (UCI ID 471, DOI, licence, source, SHA-256), record and
feature counts, stable/unstable distribution, best held-out macro F1 and RMSE,
full classifier and regressor metric tables, themed held-out comparison charts,
a schematic four-node star diagram, and an explicit simulated-data warning plus
limitations list.

### Stability Analyzer

Eleven numeric controls (`tau1`–`tau4` in s, `p2`–`p4` in s⁻², `g1`–`g4` in s⁻¹)
bounded by the documented ranges. `p1 = -(p2 + p3 + p4)` is derived, displayed,
and not editable. The page shows:

- predicted class from the saved Random Forest classifier (`p >= 0.5`);
- the uncalibrated unstable score;
- predicted `stab` from the saved Random Forest regressor;
- classifier–regressor agreement under the sign rule (`stab > 0` is unstable);
- an explicit boundary state when `|stab|` is numerically zero and a warning
  when `|stab| <= 0.02`.

Presets load a stable, an unstable, and a near-boundary configuration; reset
restores the documented midpoints. Every submitted record is validated for
schema, feature order, numeric finiteness, documented ranges, negative
`p2`–`p4`, positive `p1`, and the power-balance identity before scoring.

Batch CSV inference accepts 1–5,000 rows with exactly the 12 feature columns in
any order. Target columns, unknown columns, missing columns, non-numeric values,
out-of-range values, wrong signs, and power-balance violations are rejected with
row-level messages. Valid batches are scored, summarised (stable / unstable /
near boundary), previewed, and exportable as CSV. A one-row CSV template is
available for download.

### Model Analysis

Stage 1 training-CV metrics, Stage 2A held-out classification and regression
tables, confusion matrices, interactive ROC and precision–recall curves rebuilt
from saved-model test predictions, residual plots, permutation-importance charts,
the boundary-band diagnostic table and figure, the classifier–regressor agreement
heatmap, and a written explanation of why classification error concentrates near
the stability boundary.

## Tests

New focused tests:

- `tests/test_inference.py` (11): `p1` derivation and feature order, documented
  ranges, sign/range/power-balance rejections, zero-boundary semantics,
  prediction bounds and consistency, batch schema/target/limit rejection, batch
  scoring and CSV roundtrip, checksum-verified loading of all eight pipelines,
  tampered-checksum rejection, unknown-scenario handling.
- `tests/test_dashboard.py` (5): app boot and Overview rendering, analyzer
  controls/predictions/batch tools, parameter-driven prediction change,
  scenario and reset buttons, and Model Analysis tables, curves, and boundary
  explanation.

Full suite: **65 passed** (`.venv\Scripts\python.exe -m pytest -q`).

## Browser verification

The app was served with
`.venv\Scripts\streamlit.exe run app.py --server.port 8501 --server.headless true`
and exercised through the in-app Chromium session plus headless Chrome:

- All three pages rendered with zero console errors and zero Streamlit
  exceptions.
- Analyzer defaults produced `Unstable`, score `1.000`, `stab +0.0475`, `Agree`.
- "Stable - heavy damping" preset switched to `Stable`, `stab -0.0281`,
  `Agree`; reset restored the defaults.
- A 3-row valid CSV was scored (`1` stable, `2` unstable, `1` near boundary) and
  the export button appeared.
- A batch with `tau1 = 12` was rejected with
  `Column tau1 has 1 value(s) outside [0.5, 10.0], first at data row 1.`
- Model Analysis exposed 2,000 frozen test records, the split hash prefix,
  4 metric tables, 7 stored/derived charts, and the boundary explanation.

## Screenshots

| File | Content |
| --- | --- |
| `reports/screenshots/overview.png` | Overview page, full height |
| `reports/screenshots/stability_analyzer.png` | Analyzer defaults and controls |
| `reports/screenshots/batch_inference.png` | Valid batch scored, export available |
| `reports/screenshots/model_analysis.png` | Model Analysis, full height |

Screenshots were captured at 1440 px width through Chrome DevTools Protocol after
waiting for render completion; the batch screenshot was taken after injecting a
CSV through the page's file input.

## Limitations

- Simulated data only; the four-node star-system model is not a physical
  simulator and the dashboard is not a grid-reliability tool.
- The unstable score is uncalibrated; 0.5 is the model's default rule and is not
  tuned in the app.
- Agreement is a sign-rule diagnostic, not ground truth.
- CSV batches are capped at 5,000 rows and processed synchronously.

## Reproduction

```powershell
.venv\Scripts\python.exe scripts\evaluate_models.py
.venv\Scripts\python.exe -m pytest -q
.venv\Scripts\streamlit.exe run app.py
```

No Stage 1 or Stage 2A artifact was modified.
