# GridSense AI - Stage 1 Model Training Report

## Scope

This report covers CPU-only model training for the simulation-based UCI
Electrical Grid Stability dataset (DOI `10.24432/C5PG66`, license Creative Commons Attribution 4.0 International (CC BY 4.0)).
All metrics below are **training-side cross-validation** results. The frozen
held-out test set was not used for fitting, preprocessing, selection, or
evaluation.

## Leakage controls

- Inputs are exactly the original 12 physical features in fixed order:
  `tau1, tau2, tau3, tau4, p1, p2, p3, p4, g1, g2, g3, g4`.
- Classification uses only `stabf` as the target and never includes `stab`.
- Regression uses only `stab` as the target and never includes `stabf`.
- Target columns are excluded from extraction and never enter preprocessing.
- `stable = 0`, `unstable = 1`; unstable is the positive classification class.
- Raw CSV SHA-256: `7afc3154fed9cd65258b3403b60381fe6b0d832bf817a1ea4866395d05a84a83`; the loader verifies it.
- `p1` is retained even though it is algebraically redundant (`p1 + p2 + p3 + p4 = 0`).

## Validation protocol

- Model selection uses only the 8,000 training rows.
- The identical 5-fold StratifiedKFold split assignments are reused for
  every classification and regression candidate. Folds are stratified by `stabf`
  and generated with `random_state=42`.
- Small hyperparameter grids are evaluated with the same folds. StandardScaler
  is fitted **inside** the Logistic Regression and KNN pipelines; it is never
  fitted on validation folds or on the held-out test rows.
- Per-model configuration selection and the overall model-family comparison use
  mean macro F1 for classification (higher is better) and mean RMSE for regression
  (lower is better). Ties are broken by lower fold standard deviation and then
  candidate order.
- Reported spread is the sample standard deviation across 5 folds (`ddof=1`).
- Full candidate-level results are in:
  [classification_cv_results.csv](classification_cv_results.csv),
  [classification_cv_folds.csv](classification_cv_folds.csv),
  [regression_cv_results.csv](regression_cv_results.csv), and
  [regression_cv_folds.csv](regression_cv_folds.csv).

## Classification results (training CV only)

| Model | Tuned hyperparameters | Accuracy | Balanced accuracy | Macro F1 | Unstable precision | Unstable recall | ROC-AUC | Average precision |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Dummy Classifier | defaults | 0.6380 ± 0.0003 | 0.5000 ± 0.0000 | 0.3895 ± 0.0001 | 0.6380 ± 0.0003 | 1.0000 ± 0.0000 | 0.5000 ± 0.0000 | 0.6380 ± 0.0003 |
| Logistic Regression | alpha=1.0 | 0.8144 ± 0.0069 | 0.7903 ± 0.0044 | 0.7952 ± 0.0056 | 0.8391 ± 0.0065 | 0.8775 ± 0.0198 | 0.8904 ± 0.0074 | 0.9327 ± 0.0048 |
| Decision Tree | max_depth=12 | 0.8389 ± 0.0131 | 0.8248 ± 0.0118 | 0.8253 ± 0.0131 | 0.8723 ± 0.0096 | 0.8758 ± 0.0227 | 0.8246 ± 0.0098 | 0.8439 ± 0.0067 |
| K-Nearest Neighbors | n_neighbors=15 | 0.8581 ± 0.0100 | 0.8176 ± 0.0136 | 0.8352 ± 0.0130 | 0.8379 ± 0.0112 | 0.9643 ± 0.0027 | 0.9460 ± 0.0033 | 0.9618 ± 0.0023 |
| Random Forest | max_depth=None | 0.9180 ± 0.0050 | 0.9042 ± 0.0075 | 0.9099 ± 0.0058 | 0.9204 ± 0.0097 | 0.9542 ± 0.0089 | 0.9782 ± 0.0032 | 0.9877 ± 0.0019 |

**Best classifier by mean CV macro F1:** **Random Forest**
(max_depth=None; macro F1
0.9099 ± 0.0058).

![Classification model comparison](figures/classification_model_comparison.png)

## Regression results (training CV only)

| Model | Tuned hyperparameters | MAE | RMSE | R² |
| --- | --- | ---: | ---: | ---: |
| Dummy Regressor | defaults | 0.0312 ± 0.0005 | 0.0368 ± 0.0005 | -0.0001 ± 0.0002 |
| Linear Regression | defaults | 0.0174 ± 0.0001 | 0.0219 ± 0.0002 | 0.6476 ± 0.0098 |
| Random Forest Regressor | max_depth=None | 0.0093 ± 0.0003 | 0.0121 ± 0.0002 | 0.8916 ± 0.0031 |

**Best regressor by mean CV RMSE:** **Random Forest Regressor**
(max_depth=None; RMSE 0.0121 ± 0.0002).

![Regression model comparison](figures/regression_model_comparison.png)

## Selected models and persistence

The best configuration for each model family was refit on all training rows and
saved as a complete pipeline. All 8 artifacts use joblib and retain their
preprocessing steps.

| Artifact | Model family | Pipeline steps | SHA-256 |
| --- | --- | --- | --- |
| `models/dummy_classifier.joblib` | Dummy Classifier | model | `05ce0c3f28832d955667e947768b347c81d2bedc7023b755b125d121758852cc` |
| `models/logistic_regression.joblib` | Logistic Regression | scaler -> model | `5d14938714614ae486f63b1619024e8cf8c73f3ca008061f66f8ec4503c9a267` |
| `models/decision_tree.joblib` | Decision Tree | model | `c26eb08d70bd1150419073953b2cc74802f10637765056b2842b9a0d5eedb0c2` |
| `models/knn.joblib` | K-Nearest Neighbors | scaler -> model | `68f6ea5f4df58716fef4db690b2012603293bb70f0288ed8e6f4e645c230214b` |
| `models/random_forest.joblib` | Random Forest | model | `48edf84b4124c6929ca5699a401a589fea14832eca5274a55306515f81645270` |
| `models/dummy_regressor.joblib` | Dummy Regressor | model | `d3d202853284cf7b80bcff1067820b58e8e9819e209ff7fdd4e1fd6ac9f54c1a` |
| `models/linear_regression.joblib` | Linear Regression | model | `4d0d01b35d89d55594a26f0597cf16843f74a55203f32261264e2a9ba913fbd0` |
| `models/random_forest_regressor.joblib` | Random Forest Regressor | model | `54c12f24935aff9d0a82adc0484d886e549ee3bf9a0f1e9a6b7fbf1084fae824` |

Feature schema, feature order, fixed and tuned hyperparameters, dataset
checksums, split metadata, random seeds, dependency versions, execution times,
CV summaries, and artifact checksums are recorded in
[model_metadata.json](../models/model_metadata.json).

## Execution times

| Model family | CV sum of fold fit times (s) | Full-train refit (s) |
| --- | ---: | ---: |
| Dummy Classifier | 0.011 | 0.002 |
| Logistic Regression | 0.024 | 0.014 |
| Decision Tree | 0.258 | 0.128 |
| K-Nearest Neighbors | 0.027 | 0.008 |
| Random Forest | 2.822 | 0.800 |
| Dummy Regressor | 0.013 | 0.001 |
| Linear Regression | 0.046 | 0.003 |
| Random Forest Regressor | 9.576 | 2.216 |

Wall-clock classification CV search: **17.24 s**
(13 candidates x 5 folds).
Wall-clock regression CV search: **19.36 s**
(4 candidates x 5 folds). The
full-train refit times are listed in the table above and are not part of the
CV-search wall-clock times. Total script runtime is recorded in the metadata.

## Reproducibility

Random seeds: split `42`, CV `42`, and estimators
`42`. The retained dataset, pinned dependencies, frozen split
indices, and saved pipelines make the workflow reproducible on CPU. Run:

```powershell
.venv\Scripts\python.exe scripts\acquire_dataset.py
.venv\Scripts\python.exe scripts\audit_dataset.py
.venv\Scripts\python.exe scripts\train_models.py
.venv\Scripts\python.exe -m pytest
```

## Limitations

The dataset is generated by a four-node star-system simulation with fixed
parameters, not by measurements from a real power grid. These results do not
establish real-world stability prediction or deployment reliability. The
reported CV scores are selection CV scores: choosing hyperparameters and
model families on the same folds can make them mildly optimistic. A future stage
should perform one final evaluation on the frozen test set. No neural networks,
custom simulators, external APIs, or new datasets were used. Stage 1 ends here;
no Streamlit interface or GitHub publication is included.
