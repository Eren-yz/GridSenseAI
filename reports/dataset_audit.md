# GridSense AI - Stage 1 Dataset Audit

## Scope and provenance

This audit covers the original **Electrical Grid Stability Simulated Data** dataset from the UCI Machine
Learning Repository (dataset ID 471). The data are simulation-based;
they do not represent measurements from a real power grid.

- **Author:** Vadim Arzamasov
- **Published:** 2018
- **Source:** https://archive.ics.uci.edu/dataset/471/electrical+grid+stability+simulated+data
- **Download:** https://archive.ics.uci.edu/static/public/471/electrical+grid+stability+simulated+data.zip
- **DOI:** 10.24432/C5PG66
- **License:** Creative Commons Attribution 4.0 International (CC BY 4.0)
- **Citation:** Arzamasov, V. (2018). Electrical Grid Stability Simulated Data [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5PG66
- **Methodological reference:** Schaefer, B., et al. (2016). Taming instabilities in power grid networks by decentralized control. The European Physical Journal Special Topics, 225(3), 569-582.

The preserved raw files and their verified checksums:

| File | Size (bytes) | SHA-256 |
| --- | ---: | --- |
| `data/raw/electrical_grid_stability_simulated_data.zip` | 2,418,013 | `32eeb20cf1877127aade7c9a76a6ab6f2ff1fdd05270bc591d549f26c7402cad` |
| `data/raw/Data_for_UCI_named.csv` | 2,417,871 | `7afc3154fed9cd65258b3403b60381fe6b0d832bf817a1ea4866395d05a84a83` |

The complete machine-readable dataset record, including feature definitions,
units, and checksums, is in [dataset_metadata.json](dataset_metadata.json).

## Schema and integrity

- Shape: **10,000 rows x 14 columns**:
  12 numerical input features and 2 target columns.
- Input feature order: `tau1, tau2, tau3, tau4, p1, p2, p3, p4, g1, g2, g3, g4`.
- Targets: `stab` (continuous) and `stabf` (categorical).
- Missing values: **0**.
- Non-finite input/target values: **0**.
- Exact duplicate rows across all columns: **0**.
- Repeated input feature vectors: **0** extra rows,
  **0** duplicate groups.
- Conflicting class or regression labels within repeated-input groups:
  **0**.
- Duplicate-input groups crossing the frozen train/test boundary:
  **0**.
- The `p1` power-balance identity holds to floating-point precision:
  `max |p1 - abs(p2 + p3 + p4)| = 6.217e-15`.
- Observed documented ranges are consistent: tau values inside [0.5, 10] s,
  consumer p values inside [-2, -0.5] s^-2, and g values
  inside [0.05, 1] s^-1.

No missing-value imputation, outlier removal, row deletion, feature removal, or
label repair was performed. The raw sources remain unchanged.

## Feature dictionary (UCI documentation)

| Feature | Definition | Documented unit | Documented range |
| --- | --- | --- | --- |
| `tau1` | Reaction time of the participant; the value for the electricity producer. | s | [0.5, 10] s |
| `tau2` | Reaction time of the participant (consumer node 2). | s | [0.5, 10] s |
| `tau3` | Reaction time of the participant (consumer node 3). | s | [0.5, 10] s |
| `tau4` | Reaction time of the participant (consumer node 4). | s | [0.5, 10] s |
| `p1` | Nominal power produced at the central producer; defined as p1 = abs(p2 + p3 + p4). UCI describes p1 as non-predictive, but it is retained in the 12-feature representation. | s^-2 (implied by the UCI p1 formula; variable table lists no unit) | Derived from p2, p3, p4; not separately bounded |
| `p2` | Nominal power consumed at consumer node 2. | s^-2 (UCI additional information; variable table lists no unit) | [-0.5, -2] s^-2 (as written in UCI notes) |
| `p3` | Nominal power consumed at consumer node 3. | s^-2 (UCI additional information; variable table lists no unit) | [-0.5, -2] s^-2 (as written in UCI notes) |
| `p4` | Nominal power consumed at consumer node 4. | s^-2 (UCI additional information; variable table lists no unit) | [-0.5, -2] s^-2 (as written in UCI notes) |
| `g1` | Coefficient gamma proportional to price elasticity; the value for the electricity producer. | s^-1 | [0.05, 1] s^-1 |
| `g2` | Coefficient gamma proportional to price elasticity (consumer node 2). | s^-1 | [0.05, 1] s^-1 |
| `g3` | Coefficient gamma proportional to price elasticity (consumer node 3). | s^-1 | [0.05, 1] s^-1 |
| `g4` | Coefficient gamma proportional to price elasticity (consumer node 4). | s^-1 | [0.05, 1] s^-1 |

The UCI variable table leaves the unit cells for p1-p4 and stab blank. Units
for tau and g and the consumer-p range are quoted from the additional variable
information. The s^-2 unit shown for p1 is implied by the UCI p1 formula and is
not separately stated; stab has no documented unit. Fixed simulation settings
reported by UCI: averaging time 2 s,
coupling strength 8 s^-2, damping
0.1 s^-1.

## Target audit

The documented convention is **unstable if and only if `stab > 0`**; non-positive
`stab` is stable. In this source, `stab` is positive for
**6,380** rows and
non-positive for **3,620**
rows, with **0**
exact zeros. The `stabf` labels disagree with this sign rule in
**0** rows.

| Class | Count | Share | stab mean | stab std | stab min | stab max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| stable | 3,620 | 36.20% | -0.024798 | 0.014770 | -0.080760 | -0.000002 |
| unstable | 6,380 | 63.80% | 0.038727 | 0.023488 | 0.000000 | 0.109403 |

The classification encoding is `stable = 0` and `unstable = 1`; **unstable is the
positive class**. The moderate class imbalance is 63.8%
unstable versus 36.2% stable. Because `stabf` is an exact sign transform of `stab`, using either target
as an input would create direct target leakage. Models use only the 12 physical
inputs.

## Physical parameter ranges

| Feature | Observed min | Observed max | Observed mean | Observed std |
| --- | ---: | ---: | ---: | ---: |
| `tau1` | 0.500793 | 9.999469 | 5.250000 | 2.742548 |
| `tau2` | 0.500141 | 9.999837 | 5.250001 | 2.742549 |
| `tau3` | 0.500788 | 9.999450 | 5.250004 | 2.742549 |
| `tau4` | 0.500473 | 9.999443 | 5.249997 | 2.742556 |
| `p1` | 1.582590 | 5.864418 | 3.750000 | 0.752160 |
| `p2` | -1.999891 | -0.500108 | -1.250000 | 0.433035 |
| `p3` | -1.999945 | -0.500072 | -1.250000 | 0.433035 |
| `p4` | -1.999926 | -0.500025 | -1.250000 | 0.433035 |
| `g1` | 0.050009 | 0.999937 | 0.525000 | 0.274256 |
| `g2` | 0.050053 | 0.999944 | 0.525000 | 0.274255 |
| `g3` | 0.050054 | 0.999982 | 0.525000 | 0.274255 |
| `g4` | 0.050028 | 0.999930 | 0.525000 | 0.274255 |

All 12 original inputs are retained. The redundancy audit found that `p1` is
algebraically determined by the other consumer powers:
`p1 + p2 + p3 + p4 = 0`. The 12-feature matrix has rank
**11**, not 12. The UCI
documentation itself describes `p1` as non-predictive. Removing it would change
the requested input representation, so it remains a feature; downstream models
and interpreters should expect this exact multicollinearity.

## Feature correlations and class differences

- Strongest absolute input-target correlations: `g3` (+0.308), `g2` (+0.294), `tau2` (+0.291), `g1` (+0.283), `tau3` (+0.281).
- Strongest absolute feature-feature pairs: `p1`-`p3` (-0.585), `p1`-`p4` (-0.579), `p1`-`p2` (-0.573), `tau1`-`p1` (+0.027), `p2`-`g4` (+0.020).

Individual Pearson correlations with `stab` are weak-to-moderate (maximum absolute
value 0.308); their absolute ranking does not establish
that the other features are uninformative, because stability can depend on
nonlinear interactions.

| Feature | Stable mean | Unstable mean | Difference (unstable - stable) |
| --- | ---: | ---: | ---: |
| `tau1` | 4.394799 | 5.735239 | +1.340440 |
| `tau2` | 4.353362 | 5.758752 | +1.405391 |
| `tau3` | 4.385360 | 5.740601 | +1.355241 |
| `tau4` | 4.378495 | 5.744485 | +1.365990 |
| `p1` | 3.740077 | 3.755630 | +0.015553 |
| `p2` | -1.253549 | -1.247987 | +0.005562 |
| `p3` | -1.249626 | -1.250212 | -0.000585 |
| `p4` | -1.236902 | -1.257431 | -0.020530 |
| `g1` | 0.453035 | 0.565832 | +0.112797 |
| `g2` | 0.445872 | 0.569897 | +0.124025 |
| `g3` | 0.440618 | 0.572879 | +0.132261 |
| `g4` | 0.450390 | 0.567334 | +0.116943 |

The largest mean shifts occur in the `g` coefficients and the reaction times
`tau`. The mean shift in the consumer powers is small. Correlation and mean
differences describe this simulated sample and are not causal claims.

## Duplicate and split integrity

- Duplicate audit before freezing the split: **0**
  extra feature rows, **0** groups, and
  **0** conflicting-label groups.
- Split method: **StratifiedShuffleSplit**, stratified by `stabf`, with
  `random_state=42` and test fraction
  20%.
- Training rows: **8,000**
  (2,896 stable,
  5,104 unstable).
- Held-out rows: **2,000**
  (724 stable,
  1,276 unstable).
- The same row indices are used for classification and regression.
- Every duplicate-input group would stay within one partition; the official data
  contain no such groups.

The split is recorded in `data/processed/split_indices.json` with metadata in
`data/processed/split_metadata.json`. The test rows are frozen and are not used
for training, preprocessing, or model selection in Stage 1.

## Visual summary

![Target distribution](figures/target_structure.png)

![Feature distributions by class](figures/feature_distributions.png)

![Correlation heatmap](figures/correlation_heatmap.png)

![Feature box plots by class](figures/feature_class_boxplots.png)

![Power-balance identity](figures/power_balance.png)

## Limitations

This dataset comes from a four-node star-system simulation with fixed averaging,
coupling, and damping settings. Its observations are synthetic and cannot
establish behavior or deployment reliability on a real electrical grid. The
dataset is also not a random sample of real grid conditions. Stage 1 reports
internal training-side cross-validation only; no held-out test evaluation has
been performed.
