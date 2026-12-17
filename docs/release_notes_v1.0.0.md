# GridSense AI v1.0.0 — Release Notes

**Release date:** 2026-12-15
**Status:** local release; not published to GitHub.

GridSense AI is a reproducible, CPU-only data-mining project on the UCI
*Electrical Grid Stability Simulated Data* set. Version 1.0.0 packages the full
pipeline from raw-data audit through a validated Streamlit dashboard.

## Highlights

- **Frozen, leakage-safe protocol.** 10,000 simulated records, 12 physical
  features, stratified 80/20 split (`random_state=42`) shared by classification
  and regression. Targets never enter the feature pipeline.
- **Eight saved pipelines.** Five classifiers (Dummy, Logistic Regression,
  Decision Tree, k-NN, Random Forest) and three regressors (Dummy, Linear,
  Random Forest), selected by training-only 5-fold CV.
- **Single held-out evaluation.** Random Forest reached macro F1 **0.9252**,
  balanced accuracy 0.9215, and ROC-AUC 0.9823; the Random Forest Regressor
  reached RMSE **0.01171**, MAE 0.00901, and R² 0.9014 on the 2,000 test rows.
- **Boundary diagnostics.** 30.9% of held-out rows fall inside `|stab| <= 0.02`,
  where a few thousandths of a `stab` unit can flip the class; Random Forest
  classification error is 0.2023 inside the band versus 0.0087 outside.
- **Dashboard.** Overview, Stability Analyzer, and Model Analysis pages with
  documented parameter ranges, derived `p1`, uncalibrated unstable score,
  predicted `stab`, agreement state, presets, and validated CSV batch inference
  with export. Models are checksum-verified before loading and cached.

## Verification

- 85 tests pass in the project environment.
- 38/38 original artifact checksums match recorded values (dataset, split,
  eight models, CV files, original evaluation CSVs and figures); the post-audit
  revision adds post-hoc diagnostic CSVs without modifying the frozen models,
  dataset, split, or original metric CSVs.
- Dashboard verified in a real browser at 1440 px and 1024 px: all pages render
  without console errors, presets/reset work, a valid batch scores correctly, an
  out-of-range batch is rejected, and both CSV downloads produce the expected
  files. No horizontal page overflow at 1024 px.
- Example inference on saved pipelines (illustrative settings, not simulator
  runs): Illustrative A (high reaction times, low price elasticity) → stable
  (`stab -0.0281`, classifier agrees); Illustrative B (low reaction times, high
  price elasticity) → unstable (`stab +0.0983`, agrees).

## Installation

```powershell
uv venv --python 3.12 .venv
uv pip install --python .venv\Scripts\python.exe -r requirements.txt -r requirements-app.txt
.venv\Scripts\streamlit.exe run app.py
```

Open <http://localhost:8501>. Run the suite with
`.venv\Scripts\python.exe -m pytest -q`.

## Compatibility

- Python 3.12 (verified 3.12.13), scikit-learn 1.10.0, pandas 3.1.2,
  numpy 2.5.5, matplotlib 3.11.2, Streamlit 1.68.0, joblib 1.6.0, pytest 9.2.0.
- CPU only; no GPU, external services, or credentials required.

## Known limitations

- **Simulated data only.** The four-node star-system model is not a physical
  simulator. Results do not establish real-world grid reliability and must not be
  used for operational decisions. The 11 free inputs use a stratified uniform
  design (one value per 1/10,000 range stratum), not simple i.i.d. sampling.
- The unstable score is **uncalibrated**; 0.5 is the pipeline default and is not
  presented as a calibrated probability. Brier, ECE, and bootstrap confidence
  intervals are post-hoc descriptive diagnostics.
- Classifier–regressor agreement is a sign-rule diagnostic, not ground truth;
  performance on disagreements is reported post-hoc.
- `p1` is redundant (`p1 = -(p2 + p3 + p4)` with negative power inputs), so the
  12 features have rank 11; raw vs standardized linear coefficients and feature
  importance are reported separately with collinearity caveats. Fitted models
  are not invariant to permuting consumers 2–4.
- Near-zero mean residual does not prove absence of conditional bias; the Random
  Forest Regressor shows conditional residual structure. Classification error
  concentrates near `stab = 0`; regression errors do not.
- Batch scoring is synchronous and capped at 5,000 rows.

## Licensing

- Dataset: CC BY 4.0, attributed to Vadim Arzamasov (2018); redistributed under
  the same licence with no ownership claim.
- Source code: no licence selected yet. The maintainer recommends MIT, pending
  owner approval. No `LICENSE` file or copyright holder is asserted in this
  release.

## Not included

GitHub publication, deployment, retraining, threshold tuning, new datasets, and
any real-world operational use.
