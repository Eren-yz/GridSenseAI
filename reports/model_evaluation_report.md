# GridSense AI - Stage 2A Held-Out Evaluation Report

## Scope

This report is the single final evaluation of the eight pipelines saved in
Stage 1 on the frozen, previously untouched 2,000-record test partition. No
model was retrained, no hyperparameter or decision threshold was changed, and
the dataset, features, and split were not modified. The test rows were used
only for the measurements in this report.

- Test records: **2,000** (stable 724, unstable 1,276)
- Split method: StratifiedShuffleSplit, `random_state=42`
- Test indices SHA-256: `0c83b02b115a6b10ec86a0aab47442754f189ad4e43a3c0dcac50e0926d8119a`
- Boundary band used for diagnostics only: `|stab| <= 0.02` (618 test records)
- Unstable remains the positive class; the class rule is unstable iff `stab > 0`.

## Classification metrics

| Model | Accuracy | Balanced accuracy | Macro F1 | ROC-AUC | Average precision | Predicted unstable rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Dummy Classifier | 0.6380 | 0.5000 | 0.3895 | 0.5000 | 0.6380 | 1.0000 |
| Logistic Regression | 0.8200 | 0.7950 | 0.8009 | 0.8920 | 0.9345 | 0.6720 |
| Decision Tree | 0.8500 | 0.8376 | 0.8376 | 0.8345 | 0.8522 | 0.6380 |
| K-Nearest Neighbors | 0.8620 | 0.8213 | 0.8396 | 0.9526 | 0.9669 | 0.7360 |
| Random Forest | 0.9315 | 0.9215 | 0.9252 | 0.9823 | 0.9900 | 0.6525 |

### Per-class metrics and confusion counts

| Model | Stable P | Stable R | Stable F1 | Unstable P | Unstable R | Unstable F1 | TN | FP | FN | TP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Dummy Classifier | 0.0000 | 0.0000 | 0.0000 | 0.6380 | 1.0000 | 0.7790 | 0 | 724 | 0 | 1276 |
| Logistic Regression | 0.7774 | 0.7044 | 0.7391 | 0.8408 | 0.8856 | 0.8626 | 510 | 214 | 146 | 1130 |
| Decision Tree | 0.7928 | 0.7928 | 0.7928 | 0.8824 | 0.8824 | 0.8824 | 574 | 150 | 150 | 1126 |
| K-Nearest Neighbors | 0.9242 | 0.6740 | 0.7796 | 0.8397 | 0.9687 | 0.8996 | 488 | 236 | 40 | 1236 |
| Random Forest | 0.9223 | 0.8854 | 0.9035 | 0.9364 | 0.9577 | 0.9469 | 641 | 83 | 54 | 1222 |

**Best classifier:** Random Forest with macro F1 0.9252, balanced accuracy 0.9215, and ROC-AUC 0.9823. It misclassified 137 of 2,000 records.

![Classification metrics](figures/test_classification_metrics.png)

![Confusion matrices](figures/classification_confusion_matrices.png)

## Regression metrics

| Model | MAE | RMSE | R² | Median AE | Max AE | Mean residual | Residual std |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Dummy Regressor | 0.03151 | 0.03730 | -0.0000 | 0.03029 | 0.09372 | +0.00023 | 0.03731 |
| Linear Regression | 0.01775 | 0.02241 | 0.6389 | 0.01477 | 0.09154 | -0.00026 | 0.02242 |
| Random Forest Regressor | 0.00901 | 0.01171 | 0.9014 | 0.00720 | 0.04962 | -0.00002 | 0.01172 |

**Best regressor:** Random Forest Regressor with RMSE 0.01171, MAE 0.00901, and R² 0.9014. The continuous target spans roughly
[-0.075, 0.109] on the test rows, so these errors are small relative to the
target range.

![Regression metrics](figures/test_regression_metrics.png)

## Regression residual analysis

| Model | Bias | Residual std | 5th pct | Median | 95th pct | Share abs > 0.05 | Share abs > 0.10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Dummy Regressor | +0.00023 | 0.03731 | -0.05751 | +0.00148 | +0.06132 | 0.195 | 0.000 |
| Linear Regression | -0.00026 | 0.02242 | -0.04046 | +0.00132 | +0.03325 | 0.027 | 0.000 |
| Random Forest Regressor | -0.00002 | 0.01172 | -0.01999 | +0.00088 | +0.01767 | 0.000 | 0.000 |

Residuals are reported as actual minus predicted. A near-zero mean residual
indicates no systematic over- or under-prediction. The largest absolute errors
concentrate near the zero stability boundary, where a small continuous error
can also flip the implied class.

![Regression residuals](figures/regression_residuals.png)

## Stability boundary errors

Records with `|stab| <= 0.02` sit within measurement of the decision
boundary, so they are the hardest cases for both tasks. The band is an
analysis-only diagnostic and is not used for training, selection, or
thresholding. Because the simulated target distribution is concentrated near
zero, the band covers 30.9% of the test records.

| Task | Model | Boundary records | Inside value | Outside value | Ratio |
| --- | --- | ---: | ---: | ---: | ---: |
| Classification | Dummy Classifier | 618 | 0.4806 | 0.3090 | 1.56 |
| Classification | Logistic Regression | 618 | 0.3706 | 0.0948 | 3.91 |
| Classification | Decision Tree | 618 | 0.3285 | 0.0702 | 4.68 |
| Classification | K-Nearest Neighbors | 618 | 0.3220 | 0.0557 | 5.78 |
| Classification | Random Forest | 618 | 0.2023 | 0.0087 | 23.29 |
| Regression | Dummy Regressor | 618 | 0.0160 | 0.0384 | 0.42 |
| Regression | Linear Regression | 618 | 0.0155 | 0.0188 | 0.82 |
| Regression | Random Forest Regressor | 618 | 0.0081 | 0.0094 | 0.86 |

Inside/outside values are error rate for classification and MAE for regression.
A ratio above 1 means the model performs worse near the boundary.

![Stability boundary errors](figures/stability_boundary_errors.png)

## Classifier-regressor agreement

Agreement compares the predicted label of each classifier with the class implied
by each regressor's sign rule (unstable iff predicted `stab > 0`). The dummy
baseline models agree trivially because they predict a single class or the
global mean, so they are excluded from the aggregate summary but kept in the
table.

Across the 8 non-dummy classifier-regressor pairs the mean agreement is 0.8644 (range 0.7800-0.9610).

| Classifier | Regressor | Disagreements | Agreement rate |
| --- | --- | ---: | ---: |
| Decision Tree | Dummy Regressor | 724 | 0.6380 |
| Dummy Classifier | Random Forest Regressor | 703 | 0.6485 |
| Random Forest | Dummy Regressor | 695 | 0.6525 |
| Logistic Regression | Dummy Regressor | 656 | 0.6720 |
| Dummy Classifier | Linear Regression | 584 | 0.7080 |
| K-Nearest Neighbors | Dummy Regressor | 528 | 0.7360 |
| Decision Tree | Linear Regression | 440 | 0.7800 |
| Random Forest | Linear Regression | 365 | 0.8175 |
| Logistic Regression | Random Forest Regressor | 345 | 0.8275 |
| K-Nearest Neighbors | Linear Regression | 290 | 0.8550 |
| K-Nearest Neighbors | Random Forest Regressor | 283 | 0.8585 |
| Decision Tree | Random Forest Regressor | 271 | 0.8645 |
| Random Forest | Random Forest Regressor | 98 | 0.9510 |
| Logistic Regression | Linear Regression | 78 | 0.9610 |
| Dummy Classifier | Dummy Regressor | 0 | 1.0000 |

![Classifier-regressor agreement](figures/classifier_regressor_agreement.png)

## Feature importance

Permutation importance is measured on the held-out records with
`10` repeats and `random_state=42`. Native impurity importance
(tree and forest models) and absolute linear coefficients (linear models) are
also recorded. Importance is interpretative only: no feature was removed,
reweighted, or selected from these values.

| Task | Top features by mean permutation importance (non-dummy models) |
| --- | --- |
| Classification | `tau1` (+0.0858), `tau4` (+0.0855), `tau2` (+0.0769), `tau3` (+0.0760), `g3` (+0.0683) |
| Regression | `tau4` (+0.0079), `tau3` (+0.0076), `tau1` (+0.0076), `tau2` (+0.0074), `g3` (+0.0071) |

`p1` is retained in the 12-feature representation even though it is
algebraically redundant with `p2`, `p3`, and `p4`.

![Feature importance](figures/test_feature_importance.png)

## Interpretation and limitations

- The dataset is generated by a four-node star-system simulation with fixed
  parameters, not by measurements from a real power grid.
- This is a single evaluation of already-selected pipelines. Selection happened
  on training-only CV in Stage 1, so the test numbers are not used to choose
  anything here.
- The boundary band is a fixed analysis definition; moving it changes the size
  of the diagnostic groups but not the model outputs.
- Ranking metrics assume the saved pipelines and pinned dependency versions in
  `requirements.txt`. Regenerating artifacts with a different environment can
  change the last digits.

## Reproduction

```powershell
.venv\Scripts\python.exe scripts\evaluate_models.py
.venv\Scripts\python.exe -m pytest
```

Numerical results are stored in
`test_classification_metrics.csv`, `test_regression_metrics.csv`,
`test_feature_importance.csv`, `test_residual_summary.csv`,
`test_boundary_analysis.csv`, and `test_agreement_matrix.csv`. Machine-readable
metadata, including artifact and result checksums, is in
[`evaluation_metadata.json`](evaluation_metadata.json).
