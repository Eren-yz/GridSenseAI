# GridSense AI - Stage 2A Held-Out Evaluation Report

## Scope

This report is the single final evaluation of the eight pipelines saved in
Stage 1 on the frozen, previously untouched 2,000-record test partition. No
model was retrained, no hyperparameter or decision threshold was changed, and
the dataset, features, and split were not modified. The test rows were used
only for the measurements in this report.

Post-audit corrections added descriptive **post-hoc test-set diagnostics**
(conditional residuals, error location, calibration, confidence intervals,
linear coefficient scaling, consumer-permutation sensitivity) computed from the
same frozen models and predictions. None of these diagnostics was used to
select, retrain, or tune anything.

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

## Calibration and Brier diagnostics (post-hoc)

Brier score is the mean squared error of the predicted unstable probability.
The binned components use ten equal-width probability bins; expected
calibration error (ECE) is the count-weighted absolute gap between mean
predicted probability and observed unstable rate. These are descriptive
diagnostics for the stored classifiers, not calibrated probabilities.

| Model | Brier score | Brier reliability | Brier resolution | Brier uncertainty | ECE (10 bins) | Mean predicted |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Dummy Classifier | 0.23096 | 0.00000 | 0.00000 | 0.23096 | 0.0000 | 0.6380 |
| Logistic Regression | 0.12585 | 0.00070 | 0.10493 | 0.23096 | 0.0210 | 0.6413 |
| Decision Tree | 0.14797 | 0.02287 | 0.10601 | 0.23096 | 0.1446 | 0.6392 |
| K-Nearest Neighbors | 0.10133 | 0.01834 | 0.14739 | 0.23096 | 0.1012 | 0.6826 |
| Random Forest | 0.07288 | 0.02203 | 0.18004 | 0.23096 | 0.1286 | 0.6354 |

Random Forest reliability bins (`test_calibration_bins.csv` has all models):

| Bin | Range | Count | Mean predicted | Observed unstable rate | Abs gap |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1 | [0.0, 0.1) | 106 | 0.0647 | 0.0000 | 0.0647 |
| 2 | [0.1, 0.2) | 164 | 0.1469 | 0.0000 | 0.1469 |
| 3 | [0.2, 0.3) | 151 | 0.2468 | 0.0199 | 0.2269 |
| 4 | [0.3, 0.4) | 126 | 0.3483 | 0.1032 | 0.2452 |
| 5 | [0.4, 0.5) | 138 | 0.4482 | 0.2319 | 0.2163 |
| 6 | [0.5, 0.6) | 125 | 0.5515 | 0.6320 | 0.0805 |
| 7 | [0.6, 0.7) | 146 | 0.6492 | 0.7808 | 0.1316 |
| 8 | [0.7, 0.8) | 203 | 0.7510 | 0.9557 | 0.2047 |
| 9 | [0.8, 0.9) | 251 | 0.8518 | 1.0000 | 0.1482 |
| 10 | [0.9, 1.0) | 590 | 0.9608 | 1.0000 | 0.0392 |

## Confidence intervals (post-hoc)

Percentile bootstrap 95% intervals use 1000 resamples of the
2,000 frozen test records with `random_state=42`. The point estimate is the
reported held-out metric; intervals describe test-set sampling variability only.

| Task | Model | Metric | Estimate | 95% CI |
| --- | --- | --- | ---: | --- |
| Classification | Dummy Classifier | accuracy | 0.6380 | [0.6165, 0.6600] |
| Classification | Dummy Classifier | balanced_accuracy | 0.5000 | [0.5000, 0.5000] |
| Classification | Dummy Classifier | macro_f1 | 0.3895 | [0.3814, 0.3976] |
| Classification | Dummy Classifier | roc_auc | 0.5000 | [0.5000, 0.5000] |
| Classification | Dummy Classifier | average_precision | 0.6380 | [0.6165, 0.6600] |
| Classification | Dummy Classifier | brier_score | 0.2310 | [0.2249, 0.2369] |
| Classification | Logistic Regression | accuracy | 0.8200 | [0.8035, 0.8365] |
| Classification | Logistic Regression | balanced_accuracy | 0.7950 | [0.7757, 0.8137] |
| Classification | Logistic Regression | macro_f1 | 0.8009 | [0.7819, 0.8192] |
| Classification | Logistic Regression | roc_auc | 0.8920 | [0.8787, 0.9046] |
| Classification | Logistic Regression | average_precision | 0.9345 | [0.9242, 0.9440] |
| Classification | Logistic Regression | brier_score | 0.1258 | [0.1177, 0.1341] |
| Classification | Decision Tree | accuracy | 0.8500 | [0.8355, 0.8655] |
| Classification | Decision Tree | balanced_accuracy | 0.8376 | [0.8213, 0.8544] |
| Classification | Decision Tree | macro_f1 | 0.8376 | [0.8215, 0.8534] |
| Classification | Decision Tree | roc_auc | 0.8345 | [0.8165, 0.8510] |
| Classification | Decision Tree | average_precision | 0.8522 | [0.8337, 0.8709] |
| Classification | Decision Tree | brier_score | 0.1480 | [0.1333, 0.1621] |
| Classification | K-Nearest Neighbors | accuracy | 0.8620 | [0.8465, 0.8770] |
| Classification | K-Nearest Neighbors | balanced_accuracy | 0.8213 | [0.8034, 0.8392] |
| Classification | K-Nearest Neighbors | macro_f1 | 0.8396 | [0.8215, 0.8572] |
| Classification | K-Nearest Neighbors | roc_auc | 0.9526 | [0.9441, 0.9605] |
| Classification | K-Nearest Neighbors | average_precision | 0.9669 | [0.9601, 0.9727] |
| Classification | K-Nearest Neighbors | brier_score | 0.1013 | [0.0951, 0.1078] |
| Classification | Random Forest | accuracy | 0.9315 | [0.9195, 0.9425] |
| Classification | Random Forest | balanced_accuracy | 0.9215 | [0.9087, 0.9342] |
| Classification | Random Forest | macro_f1 | 0.9252 | [0.9124, 0.9370] |
| Classification | Random Forest | roc_auc | 0.9823 | [0.9778, 0.9864] |
| Classification | Random Forest | average_precision | 0.9900 | [0.9874, 0.9926] |
| Classification | Random Forest | brier_score | 0.0729 | [0.0684, 0.0771] |
| Regression | Dummy Regressor | mae | 0.0315 | [0.0306, 0.0324] |
| Regression | Dummy Regressor | rmse | 0.0373 | [0.0364, 0.0382] |
| Regression | Dummy Regressor | r2 | -0.0000 | [-0.0027, -0.0000] |
| Regression | Linear Regression | mae | 0.0177 | [0.0171, 0.0183] |
| Regression | Linear Regression | rmse | 0.0224 | [0.0217, 0.0231] |
| Regression | Linear Regression | r2 | 0.6389 | [0.6150, 0.6602] |
| Regression | Random Forest Regressor | mae | 0.0090 | [0.0087, 0.0093] |
| Regression | Random Forest Regressor | rmse | 0.0117 | [0.0113, 0.0122] |
| Regression | Random Forest Regressor | r2 | 0.9014 | [0.8930, 0.9085] |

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
only means the average signed error is close to zero; it does **not** establish
the absence of conditional bias. Recomputing conditional residual statistics
from the frozen predictions groups records into equal-count prediction
quintiles (Q1 lowest predicted `stab`, Q5 highest):

| Model | Mean residual | Corr(resid, pred) | Slope resid~pred | Mean resid Q1 | Q2 | Q3 | Q4 | Q5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Dummy Regressor | +0.00023 | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| Linear Regression | -0.00026 | 0.0333 | 0.0257 | -0.00144 | -0.00265 | 0.00082 | 0.00044 | 0.00153 |
| Random Forest Regressor | -0.00002 | 0.3269 | 0.1204 | -0.00575 | -0.00339 | 0.00139 | 0.00314 | 0.00452 |

For the Random Forest Regressor the mean residual is
-0.00002, yet mean residual rises from
-0.00575 in Q1 to +0.00452 in
Q5 (correlation +0.3269, slope
+0.1204). It systematically
over-predicts low predicted values and under-predicts high predicted values.
Linear Regression has a near-zero mean residual with correlation
+0.0333 and slope
+0.0257. The Dummy Regressor predicts a
constant, so its residual correlation is undefined.

![Regression residuals](figures/regression_residuals.png)

## Stability boundary errors

Records with `|stab| <= 0.02` sit within measurement of the decision
boundary. The band is an analysis-only diagnostic and is not used for training,
selection, or thresholding. Because the simulated target distribution is
concentrated near zero, the band covers 30.9% of the test records.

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

Inside/outside values are classification error rate and regression MAE. A
ratio above 1 means the model performs worse near the boundary.

Classification error is much higher inside the band because a small continuous
difference can flip the sign-implied class. **Regression errors do not
concentrate near the boundary**: every regression MAE ratio is below 1. The
largest regression errors are located as follows (top 10% = 200 largest
absolute residuals; band share = 0.309 of all test records):

| Model | MAE inside | MAE outside | Max abs error inside | Max abs error outside | Top 10% errors inside band | Band share | Largest error abs stab | Largest inside band? |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Dummy Regressor | 0.01600 | 0.03844 | 0.03567 | 0.09372 | 0.000 | 0.309 | 0.1094 | no |
| Linear Regression | 0.01546 | 0.01877 | 0.06169 | 0.09154 | 0.215 | 0.309 | 0.0687 | no |
| Random Forest Regressor | 0.00809 | 0.00942 | 0.03392 | 0.04962 | 0.205 | 0.309 | 0.0860 | no |

For the Random Forest Regressor, MAE is 0.00809 inside the
band versus 0.00942 outside, only
20.5% of its top 10% errors fall inside the
band (versus 30.9% of records), and the largest
absolute error has `|stab| = 0.0860`. The
earlier claim that the largest regression errors concentrate near the boundary
was incorrect; only classification error concentrates there.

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

### Disagreement performance (post-hoc)

On records where the classifier label and the regressor sign rule disagree,
both accuracies are reported against the held-out `stabf` label. Since the two
predictions are opposite on those records, the two correct counts sum to the
number of disagreements.

| Classifier | Regressor | Disagreements | Classifier accuracy | Regressor accuracy |
| --- | --- | ---: | ---: | ---: |
| Decision Tree | Dummy Regressor | 724 | 0.7928 | 0.2072 |
| Dummy Classifier | Random Forest Regressor | 703 | 0.0896 | 0.9104 |
| Random Forest | Dummy Regressor | 695 | 0.9223 | 0.0777 |
| Logistic Regression | Dummy Regressor | 656 | 0.7774 | 0.2226 |
| Dummy Classifier | Linear Regression | 584 | 0.1969 | 0.8031 |
| K-Nearest Neighbors | Dummy Regressor | 528 | 0.9242 | 0.0758 |
| Decision Tree | Linear Regression | 440 | 0.5795 | 0.4205 |
| Random Forest | Linear Regression | 365 | 0.8192 | 0.1808 |
| Logistic Regression | Random Forest Regressor | 345 | 0.1913 | 0.8087 |
| K-Nearest Neighbors | Linear Regression | 290 | 0.6621 | 0.3379 |
| K-Nearest Neighbors | Random Forest Regressor | 283 | 0.2721 | 0.7279 |
| Decision Tree | Random Forest Regressor | 271 | 0.2177 | 0.7823 |
| Random Forest | Random Forest Regressor | 98 | 0.5510 | 0.4490 |
| Logistic Regression | Linear Regression | 78 | 0.5641 | 0.4359 |
| Dummy Classifier | Dummy Regressor | 0 | n/a | n/a |

For the Random Forest pair, disagreements number 98:
the classifier is correct on 0.5510
of them and the regressor sign rule on
0.4490. This is a diagnostic
description, not a reason to prefer either output as ground truth.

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
algebraically redundant with `p2`, `p3`, and `p4`. Because all `p2`-`p4` are
negative, `p1 = -(p2 + p3 + p4)` is an exact linear combination: the 12 feature
columns have rank 11 (rank 12 for the 13-column design including an
intercept, condition number 9.385e+15). Individual power
coefficients are therefore not separately identifiable. Correlated power
features share permutation-importance credit, permutation can create
unrealistic feature combinations, and impurity importance favours
high-cardinality continuous features. Native `absolute_coefficient` values in
`test_feature_importance.csv` mix scales: the logistic regression coefficients
are on the pipeline's standardized scale while linear regression coefficients
are raw input-unit coefficients.

Linear Regression coefficients, raw versus standardized (standardized = raw
coefficient × feature SD / target SD):

| Feature | Raw coefficient (stab per input unit) | Feature SD | Standardized coefficient |
| --- | ---: | ---: | ---: |
| tau1 | +0.003593 | 2.7379 | +0.2636 |
| tau2 | +0.003762 | 2.7188 | +0.2742 |
| tau3 | +0.003759 | 2.7543 | +0.2775 |
| tau4 | +0.003685 | 2.7991 | +0.2764 |
| p1 | -0.000074 | 0.7439 | -0.0015 |
| p2 | -0.000188 | 0.4385 | -0.0022 |
| p3 | +0.000665 | 0.4324 | +0.0077 |
| p4 | -0.000402 | 0.4302 | -0.0046 |
| g1 | +0.037759 | 0.2765 | +0.2798 |
| g2 | +0.037742 | 0.2726 | +0.2758 |
| g3 | +0.040595 | 0.2773 | +0.3017 |
| g4 | +0.038310 | 0.2752 | +0.2825 |

![Feature importance](figures/test_feature_importance.png)

## Simulation sampling structure and consumer permutation sensitivity (post-hoc verification)

The 2,000 held-out rows are drawn from the 10,000-row simulated
dataset generated with fixed simulation constants (2 s averaging time,
8 s^-2 coupling strength, 0.1 s^-1 damping). The sampling design is stratified
rather than simple i.i.d. random sampling: for each of the 11 free inputs,
binning the 10,000 values into 10,000 equal-width strata over the documented
range gives one value in every stratum (minimum 10,000 covered
strata; at most 1 row(s) per stratum), with maximum
one-sample Kolmogorov-Smirnov distance from Uniform(low, high) of
0.0001. Pairwise correlations between the free inputs are small (maximum
absolute Pearson 0.0198, Spearman
0.0198), and lag-1 autocorrelations are at most
0.0171 in magnitude, so rows have no serial ordering. Consumer 2-4
marginal means are nearly identical (tau means
5.249997 to 5.250004, p means
-1.250000 to -1.250000, g means
0.525000 to 0.525000). The simulation's four-node star
treats consumers 2-4 symmetrically, so permuting consumer labels (tau, p, g
jointly) should not change the underlying physical stability. Because each
free input is stratified, the naive i.i.d. percentile bootstrap confidence
intervals above are descriptive approximations rather than exact sampling
intervals.

Frozen-model sensitivity to all six consumer-column permutations:

| Task | Model | Mean abs change | Max abs change | Mean label flip rate | Mean sign flip rate |
| --- | --- | ---: | ---: | ---: | ---: |
| Classification | Decision Tree | 0.16439 | 0.83333 | 0.1628 | n/a |
| Classification | Dummy Classifier | 0.00000 | 0.00000 | 0.0000 | n/a |
| Classification | K-Nearest Neighbors | 0.08054 | 0.47778 | 0.0937 | n/a |
| Classification | Logistic Regression | 0.01103 | 0.06971 | 0.0135 | n/a |
| Classification | Random Forest | 0.04313 | 0.30333 | 0.0462 | n/a |
| Regression | Dummy Regressor | 0.00000 | 0.00000 | n/a | 0.0000 |
| Regression | Linear Regression | 0.00070 | 0.00256 | n/a | 0.0100 |
| Regression | Random Forest Regressor | 0.00370 | 0.02143 | n/a | 0.0398 |

For the Random Forest classifier the mean label flip rate across permutations is
0.0462 (mean probability shift
0.0431); for the Random Forest Regressor the mean
absolute `stab` change is 0.00370 (max
0.02143, sign flip rate
0.0398). The fitted models are not permutation
invariant, so individual consumer indices should not be given physical
interpretation; this is a documented limitation of a coordinate-wise model on
exchangeable simulated consumers.

## Interpretation and limitations

- The dataset is generated by a four-node star-system simulation with fixed
  parameters, not by measurements from a real power grid. The target and
  features are simulated; results do not transfer to real grid operations.
- This is a single evaluation of already-selected pipelines. Selection happened
  on training-only CV in Stage 1; all additional diagnostics here are post-hoc
  descriptions of the frozen test predictions and were not used to choose
  anything.
- A near-zero mean residual is not evidence of unbiased conditional prediction;
  the conditional diagnostics show systematic bias for the Random Forest
  Regressor and near-zero linear correlation for Linear Regression.
- The boundary band is a fixed analysis definition; moving it changes the size
  of the diagnostic groups but not the model outputs. Classification error is
  concentrated inside the band; regression MAE is not.
- Raw linear coefficients are unit-dependent; standardized coefficients are
  reported separately. Power features are exactly collinear (`p1` is redundant)
  and correlated, so individual power coefficients and feature-importance
  rankings are unstable and should not be read as physical effects.
- The simulated consumers are exchangeable, but the fitted models are sensitive
  to permuting consumer columns; predictions depend on arbitrary consumer
  indexing.
- The 11 free inputs follow a stratified uniform design (one value per 1/10,000
  range stratum) rather than simple i.i.d. random sampling; naive percentile
  bootstrap intervals resample rows as i.i.d. and are descriptive only.
- Uncalibrated unstable scores mean the classifier probabilities are not
  presented as calibrated risks; Brier/ECE diagnostics describe this limitation.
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
`test_boundary_analysis.csv`, `test_agreement_matrix.csv`,
`test_classification_diagnostics.csv`, `test_calibration_bins.csv`,
`test_metric_confidence_intervals.csv`, `test_disagreement_performance.csv`,
`test_residual_conditional.csv`, `test_regression_error_location.csv`,
`test_linear_coefficients.csv`, `test_consumer_permutation.csv`, and
`test_simulation_structure.csv`. Machine-readable metadata, including artifact
and result checksums, is in [`evaluation_metadata.json`](evaluation_metadata.json).
