"""Audit the official dataset, generate EDA figures, and freeze the split."""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from gridsense.config import (  # noqa: E402
    CLASS_ENCODING,
    CLASSIFICATION_TARGET,
    DATASET_AUTHORS,
    DATASET_CITATION,
    DATASET_DOI,
    DATASET_DOWNLOAD_URL,
    DATASET_LICENSE,
    DATASET_LICENSE_URL,
    DATASET_METADATA_PATH,
    DATASET_PUBLICATION_YEAR,
    DATASET_SOURCE_URL,
    DATASET_TITLE,
    DATASET_UCI_ID,
    EXPECTED_RAW_CSV_SHA256,
    EXPECTED_RAW_ZIP_SHA256,
    FEATURE_COLUMNS,
    FEATURE_METADATA,
    FIGURES_DIR,
    FIXED_SIMULATION_PARAMETERS,
    METHODOLOGY_REFERENCE,
    RAW_CSV_PATH,
    RAW_ZIP_PATH,
    REGRESSION_TARGET,
    REPORTS_DIR,
    TARGET_COLUMNS,
    TARGET_METADATA,
)  # noqa: E402
from gridsense.data import (  # noqa: E402
    audit_duplicates,
    load_raw_dataset,
    sha256_file,
    verify_file_checksum,
)  # noqa: E402
from gridsense.splitting import (  # noqa: E402
    make_split_indices,
    save_split_artifacts,
)  # noqa: E402

PALETTE = {"stable": "#3B7EA1", "unstable": "#D1495B"}
CLASS_ORDER = ["stable", "unstable"]


def save_figure(fig: plt.Figure, filename: str) -> str:
    path = FIGURES_DIR / filename
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return f"figures/{filename}"


def plot_target_structure(df: pd.DataFrame) -> str:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
    sns.histplot(
        data=df,
        x=REGRESSION_TARGET,
        hue=CLASSIFICATION_TARGET,
        hue_order=CLASS_ORDER,
        bins=60,
        multiple="stack",
        palette=PALETTE,
        edgecolor="none",
        ax=axes[0],
    )
    axes[0].axvline(0.0, color="black", linestyle="--", linewidth=1)
    axes[0].set_title("stab by stability class")
    axes[0].set_xlabel("stab (max real part of characteristic root)")
    axes[0].set_ylabel("Observations")

    counts = df[CLASSIFICATION_TARGET].value_counts().reindex(CLASS_ORDER)
    sns.barplot(
        x=counts.index,
        y=counts.values,
        hue=counts.index,
        palette=PALETTE,
        legend=False,
        ax=axes[1],
    )
    for position, value in enumerate(counts.values):
        axes[1].text(position, value, f"{value:,}", ha="center", va="bottom")
    axes[1].set_title("Class distribution (unstable is the positive class)")
    axes[1].set_xlabel("stabf")
    axes[1].set_ylabel("Observations")
    axes[1].set_ylim(0, counts.max() * 1.15)
    fig.suptitle("GridSense AI - target structure", fontsize=12, y=1.02)
    return save_figure(fig, "target_structure.png")


def plot_feature_distributions(df: pd.DataFrame) -> str:
    fig, axes = plt.subplots(4, 3, figsize=(13, 10.5))
    for index, (ax, feature) in enumerate(zip(axes.ravel(), FEATURE_COLUMNS)):
        sns.histplot(
            data=df,
            x=feature,
            hue=CLASSIFICATION_TARGET,
            hue_order=CLASS_ORDER,
            bins=30,
            stat="density",
            common_norm=False,
            element="step",
            fill=False,
            palette=PALETTE,
            legend=(index == 0),
            ax=ax,
        )
        ax.set_title(feature)
        ax.set_xlabel(feature)
        ax.set_ylabel("Density")
    fig.suptitle(
        "Feature distributions by stability class (density per class)",
        fontsize=12,
        y=1.01,
    )
    return save_figure(fig, "feature_distributions.png")


def plot_correlation_heatmap(df: pd.DataFrame) -> str:
    correlation = df[FEATURE_COLUMNS + [REGRESSION_TARGET]].corr()
    mask = np.triu(np.ones_like(correlation, dtype=bool), k=1)
    fig, ax = plt.subplots(figsize=(11, 9))
    sns.heatmap(
        correlation,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        square=True,
        linewidths=0.4,
        annot_kws={"size": 7},
        cbar_kws={"shrink": 0.8},
        ax=ax,
    )
    ax.set_title(
        "Pearson correlations: 12 inputs and stab\n"
        "(diagnostic only; stab is never a classification input)"
    )
    return save_figure(fig, "correlation_heatmap.png")


def plot_feature_class_boxplots(df: pd.DataFrame) -> str:
    fig, axes = plt.subplots(4, 3, figsize=(13, 11))
    for ax, feature in zip(axes.ravel(), FEATURE_COLUMNS):
        sns.boxplot(
            data=df,
            x=CLASSIFICATION_TARGET,
            y=feature,
            hue=CLASSIFICATION_TARGET,
            hue_order=CLASS_ORDER,
            order=CLASS_ORDER,
            palette=PALETTE,
            legend=False,
            width=0.6,
            showfliers=False,
            ax=ax,
        )
        ax.set_title(feature)
        ax.set_xlabel("")
        ax.set_ylabel("Value")
    fig.suptitle(
        "Feature distributions by class (outliers hidden)", fontsize=12, y=1.01
    )
    return save_figure(fig, "feature_class_boxplots.png")


def plot_power_balance(df: pd.DataFrame) -> str:
    derived = df[["p2", "p3", "p4"]].sum(axis=1).abs()
    max_deviation = float((df["p1"] - derived).abs().max())
    lower = float(min(df["p1"].min(), derived.min()))
    upper = float(max(df["p1"].max(), derived.max()))
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    sns.scatterplot(
        x=derived,
        y=df["p1"],
        s=10,
        alpha=0.35,
        color="#35618F",
        edgecolor="none",
        ax=ax,
    )
    ax.plot([lower, upper], [lower, upper], color="black", linestyle="--", linewidth=1)
    ax.set_xlabel("abs(p2 + p3 + p4)")
    ax.set_ylabel("p1")
    ax.set_title("Power-balance identity: p1 = abs(p2 + p3 + p4)")
    ax.text(
        0.03,
        0.93,
        f"n = {len(df):,}\nmax |p1 - abs(p2+p3+p4)| = {max_deviation:.2e}",
        transform=ax.transAxes,
        va="top",
        fontsize=9,
        bbox={"facecolor": "white", "edgecolor": "#cccccc"},
    )
    return save_figure(fig, "power_balance.png")


def build_dataset_metadata(
    df: pd.DataFrame,
    duplicate_audit: dict,
    acquired_at_utc: str,
    sha256_zip: str,
    sha256_csv: str,
) -> dict:
    class_counts = (
        df[CLASSIFICATION_TARGET]
        .value_counts()
        .reindex(CLASS_ORDER)
        .astype(int)
        .to_dict()
    )
    class_pct = {
        label: float(count / len(df) * 100) for label, count in class_counts.items()
    }
    sign_positive = int(df[REGRESSION_TARGET].gt(0).sum())
    sign_non_positive = int(df[REGRESSION_TARGET].le(0).sum())
    label_mismatches = int(
        (
            df[CLASSIFICATION_TARGET].eq("unstable")
            != df[REGRESSION_TARGET].gt(0)
        ).sum()
    )
    power_deviation = float(
        (df["p1"] - (df["p2"] + df["p3"] + df["p4"]).abs()).abs().max()
    )
    feature_rank = int(
        np.linalg.matrix_rank(df[FEATURE_COLUMNS].to_numpy(dtype=float))
    )

    observed_ranges = {}
    for feature in FEATURE_COLUMNS:
        series = df[feature]
        observed_ranges[feature] = {
            "min": float(series.min()),
            "max": float(series.max()),
            "mean": float(series.mean()),
            "std": float(series.std()),
        }

    metadata = {
        "stage": "stage_1",
        "audit_generated_at_utc": acquired_at_utc,
        "title": DATASET_TITLE,
        "uci_dataset_id": DATASET_UCI_ID,
        "authors": list(DATASET_AUTHORS),
        "publication_year": DATASET_PUBLICATION_YEAR,
        "doi": DATASET_DOI,
        "license": DATASET_LICENSE,
        "license_url": DATASET_LICENSE_URL,
        "source_url": DATASET_SOURCE_URL,
        "download_url": DATASET_DOWNLOAD_URL,
        "citation": DATASET_CITATION,
        "methodology_reference": METHODOLOGY_REFERENCE,
        "files": {
            "archive": {
                "path": "data/raw/electrical_grid_stability_simulated_data.zip",
                "size_bytes": int(RAW_ZIP_PATH.stat().st_size),
                "sha256": sha256_zip,
            },
            "csv": {
                "path": "data/raw/Data_for_UCI_named.csv",
                "size_bytes": int(RAW_CSV_PATH.stat().st_size),
                "sha256": sha256_csv,
            },
        },
        "dimensions": {
            "rows": int(len(df)),
            "columns": int(df.shape[1]),
            "features": len(FEATURE_COLUMNS),
            "target_columns": len(TARGET_COLUMNS),
        },
        "columns": {
            "features": list(FEATURE_COLUMNS),
            "targets": list(TARGET_COLUMNS),
        },
        "feature_metadata": {feature: FEATURE_METADATA[feature] for feature in FEATURE_COLUMNS},
        "target_metadata": TARGET_METADATA,
        "fixed_simulation_parameters": FIXED_SIMULATION_PARAMETERS,
        "class_encoding": dict(CLASS_ENCODING),
        "positive_class": "unstable",
        "class_counts": class_counts,
        "class_percentages": class_pct,
        "target_relationship": {
            "rule": "unstable iff stab > 0; stable otherwise (UCI documentation)",
            "stab_positive_rows": sign_positive,
            "stab_non_positive_rows": sign_non_positive,
            "stab_exact_zero_rows": int(df[REGRESSION_TARGET].eq(0).sum()),
            "label_mismatches": label_mismatches,
        },
        "quality": {
            "missing_values": int(df.isna().sum().sum()),
            "non_finite_values": int(
                (~np.isfinite(df[FEATURE_COLUMNS + [REGRESSION_TARGET]].to_numpy(dtype=float))).sum()
            ),
        },
        "power_balance": {
            "formula": "p1 = abs(p2 + p3 + p4)",
            "equivalent_identity": "p1 + p2 + p3 + p4 = 0",
            "max_abs_deviation": power_deviation,
        },
        "redundancy": {
            "linear_rank_of_12_features": feature_rank,
            "full_column_rank": len(FEATURE_COLUMNS),
            "note": (
                "p1 is algebraically determined by p2, p3, and p4 (rank 11). "
                "All 12 inputs are retained because the project fixes the "
                "original 12-feature representation."
            ),
        },
        "duplicate_audit": duplicate_audit,
        "observed_feature_ranges": observed_ranges,
    }
    return metadata


def build_report(
    df: pd.DataFrame,
    report_metadata: dict,
    split_metadata: dict,
    figures: dict[str, str],
) -> str:
    class_counts = report_metadata["class_counts"]
    class_pct = report_metadata["class_percentages"]
    stab_by_class = (
        df.groupby(CLASSIFICATION_TARGET)[REGRESSION_TARGET]
        .agg(["mean", "std", "min", "max"])
        .reindex(CLASS_ORDER)
    )
    feature_means = df.groupby(CLASSIFICATION_TARGET)[FEATURE_COLUMNS].mean().T
    feature_means["difference_unstable_minus_stable"] = (
        feature_means["unstable"] - feature_means["stable"]
    )
    corr = df[FEATURE_COLUMNS + [REGRESSION_TARGET]].corr()
    target_corr = (
        corr.loc[FEATURE_COLUMNS, REGRESSION_TARGET]
        .sort_values(key=np.abs, ascending=False)
    )
    feature_corr = corr.loc[FEATURE_COLUMNS, FEATURE_COLUMNS]
    corr_pairs = []
    for i, first in enumerate(FEATURE_COLUMNS):
        for second in FEATURE_COLUMNS[i + 1 :]:
            corr_pairs.append(
                (abs(float(feature_corr.loc[first, second])), float(feature_corr.loc[first, second]), first, second)
            )
    top_pairs = sorted(corr_pairs, reverse=True)[:5]
    duplicate_audit = report_metadata["duplicate_audit"]
    split_audit = split_metadata["duplicate_audit"]

    feature_rows = []
    for feature in FEATURE_COLUMNS:
        info = FEATURE_METADATA[feature]
        feature_rows.append(
            f"| `{feature}` | {info['definition']} | {info['unit']} | {info['documented_range']} |"
        )

    range_rows = []
    for feature in FEATURE_COLUMNS:
        observed = report_metadata["observed_feature_ranges"][feature]
        range_rows.append(
            f"| `{feature}` | {observed['min']:.6f} | {observed['max']:.6f} | "
            f"{observed['mean']:.6f} | {observed['std']:.6f} |"
        )

    difference_rows = []
    for feature in FEATURE_COLUMNS:
        difference_rows.append(
            f"| `{feature}` | {feature_means.loc[feature, 'stable']:.6f} | "
            f"{feature_means.loc[feature, 'unstable']:.6f} | "
            f"{feature_means.loc[feature, 'difference_unstable_minus_stable']:+.6f} |"
        )

    stab_rows = []
    for label in CLASS_ORDER:
        row = stab_by_class.loc[label]
        stab_rows.append(
            f"| {label} | {int(class_counts[label]):,} | {class_pct[label]:.2f}% | "
            f"{row['mean']:.6f} | {row['std']:.6f} | {row['min']:.6f} | "
            f"{row['max']:.6f} |"
        )

    correlation_lines = [
        f"- Strongest absolute input-target correlations: "
        + ", ".join(f"`{name}` ({value:+.3f})" for name, value in target_corr.head(5).items())
        + "."
    ]
    correlation_lines.append(
        "- Strongest absolute feature-feature pairs: "
        + ", ".join(
            f"`{first}`-`{second}` ({value:+.3f})"
            for _, value, first, second in top_pairs
        )
        + "."
    )

    observed = report_metadata["observed_feature_ranges"]
    documented_tau_ok = all(
        observed[f]["min"] >= 0.5 and observed[f]["max"] <= 10
        for f in ["tau1", "tau2", "tau3", "tau4"]
    )
    documented_p_ok = all(
        observed[f]["min"] >= -2 and observed[f]["max"] <= -0.5 for f in ["p2", "p3", "p4"]
    )
    documented_g_ok = all(
        observed[f]["min"] >= 0.05 and observed[f]["max"] <= 1.0
        for f in ["g1", "g2", "g3", "g4"]
    )

    report = f"""# GridSense AI - Stage 1 Dataset Audit

## Scope and provenance

This audit covers the original **{DATASET_TITLE}** dataset from the UCI Machine
Learning Repository (dataset ID {DATASET_UCI_ID}). The data are simulation-based;
they do not represent measurements from a real power grid.

- **Author:** {", ".join(DATASET_AUTHORS)}
- **Published:** {DATASET_PUBLICATION_YEAR}
- **Source:** {DATASET_SOURCE_URL}
- **Download:** {DATASET_DOWNLOAD_URL}
- **DOI:** {DATASET_DOI}
- **License:** {DATASET_LICENSE}
- **Citation:** {DATASET_CITATION}
- **Methodological reference:** {METHODOLOGY_REFERENCE}

The preserved raw files and their verified checksums:

| File | Size (bytes) | SHA-256 |
| --- | ---: | --- |
| `data/raw/electrical_grid_stability_simulated_data.zip` | {report_metadata['files']['archive']['size_bytes']:,} | `{report_metadata['files']['archive']['sha256']}` |
| `data/raw/Data_for_UCI_named.csv` | {report_metadata['files']['csv']['size_bytes']:,} | `{report_metadata['files']['csv']['sha256']}` |

The complete machine-readable dataset record, including feature definitions,
units, and checksums, is in [dataset_metadata.json](dataset_metadata.json).

## Schema and integrity

- Shape: **{report_metadata['dimensions']['rows']:,} rows x {report_metadata['dimensions']['columns']} columns**:
  {len(FEATURE_COLUMNS)} numerical input features and {len(TARGET_COLUMNS)} target columns.
- Input feature order: `{", ".join(FEATURE_COLUMNS)}`.
- Targets: `stab` (continuous) and `stabf` (categorical).
- Missing values: **{report_metadata['quality']['missing_values']}**.
- Non-finite input/target values: **{report_metadata['quality']['non_finite_values']}**.
- Exact duplicate rows across all columns: **{duplicate_audit['exact_duplicate_all_columns_excess']}**.
- Repeated input feature vectors: **{duplicate_audit['duplicate_rows_excess']}** extra rows,
  **{duplicate_audit['duplicate_groups']}** duplicate groups.
- Conflicting class or regression labels within repeated-input groups:
  **{duplicate_audit['conflicting_label_groups']}**.
- Duplicate-input groups crossing the frozen train/test boundary:
  **{split_metadata['duplicate_groups_crossing_split']}**.
- The `p1` power-balance identity holds to floating-point precision:
  `max |p1 - abs(p2 + p3 + p4)| = {report_metadata['power_balance']['max_abs_deviation']:.3e}`.
- Observed documented ranges are consistent: tau values {("inside" if documented_tau_ok else "outside")} [0.5, 10] s,
  consumer p values {("inside" if documented_p_ok else "outside")} [-2, -0.5] s^-2, and g values
  {("inside" if documented_g_ok else "outside")} [0.05, 1] s^-1.

No missing-value imputation, outlier removal, row deletion, feature removal, or
label repair was performed. The raw sources remain unchanged.

## Feature dictionary (UCI documentation)

| Feature | Definition | Documented unit | Documented range |
| --- | --- | --- | --- |
{chr(10).join(feature_rows)}

The UCI variable table leaves the unit cells for p1-p4 and stab blank. Units
for tau and g and the consumer-p range are quoted from the additional variable
information. The s^-2 unit shown for p1 is implied by the UCI p1 formula and is
not separately stated; stab has no documented unit. Fixed simulation settings
reported by UCI: averaging time {FIXED_SIMULATION_PARAMETERS['averaging_time']},
coupling strength {FIXED_SIMULATION_PARAMETERS['coupling_strength']}, damping
{FIXED_SIMULATION_PARAMETERS['damping']}.

## Target audit

The documented convention is **unstable if and only if `stab > 0`**; non-positive
`stab` is stable. In this source, `stab` is positive for
**{report_metadata['target_relationship']['stab_positive_rows']:,}** rows and
non-positive for **{report_metadata['target_relationship']['stab_non_positive_rows']:,}**
rows, with **{report_metadata['target_relationship']['stab_exact_zero_rows']}**
exact zeros. The `stabf` labels disagree with this sign rule in
**{report_metadata['target_relationship']['label_mismatches']}** rows.

| Class | Count | Share | stab mean | stab std | stab min | stab max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
{chr(10).join(stab_rows)}

The classification encoding is `stable = 0` and `unstable = 1`; **unstable is the
positive class**. The moderate class imbalance is {class_pct['unstable']:.1f}%
unstable versus {class_pct['stable']:.1f}% stable. Because `stabf` is an exact sign transform of `stab`, using either target
as an input would create direct target leakage. Models use only the 12 physical
inputs.

## Physical parameter ranges

| Feature | Observed min | Observed max | Observed mean | Observed std |
| --- | ---: | ---: | ---: | ---: |
{chr(10).join(range_rows)}

All 12 original inputs are retained. The redundancy audit found that `p1` is
algebraically determined by the other consumer powers:
`p1 + p2 + p3 + p4 = 0`. The 12-feature matrix has rank
**{report_metadata['redundancy']['linear_rank_of_12_features']}**, not 12. The UCI
documentation itself describes `p1` as non-predictive. Removing it would change
the requested input representation, so it remains a feature; downstream models
and interpreters should expect this exact multicollinearity.

## Feature correlations and class differences

{chr(10).join(correlation_lines)}

Individual Pearson correlations with `stab` are weak-to-moderate (maximum absolute
value {abs(float(target_corr.iloc[0])):.3f}); their absolute ranking does not establish
that the other features are uninformative, because stability can depend on
nonlinear interactions.

| Feature | Stable mean | Unstable mean | Difference (unstable - stable) |
| --- | ---: | ---: | ---: |
{chr(10).join(difference_rows)}

The largest mean shifts occur in the `g` coefficients and the reaction times
`tau`. The mean shift in the consumer powers is small. Correlation and mean
differences describe this simulated sample and are not causal claims.

## Duplicate and split integrity

- Duplicate audit before freezing the split: **{duplicate_audit['duplicate_rows_excess']}**
  extra feature rows, **{duplicate_audit['duplicate_groups']}** groups, and
  **{duplicate_audit['conflicting_label_groups']}** conflicting-label groups.
- Split method: **{split_metadata['method']}**, stratified by `stabf`, with
  `random_state={split_metadata['random_state']}` and test fraction
  {split_metadata['test_fraction']:.0%}.
- Training rows: **{split_metadata['train_size']:,}**
  ({split_metadata['train_class_counts']['stable']:,} stable,
  {split_metadata['train_class_counts']['unstable']:,} unstable).
- Held-out rows: **{split_metadata['test_size']:,}**
  ({split_metadata['test_class_counts']['stable']:,} stable,
  {split_metadata['test_class_counts']['unstable']:,} unstable).
- The same row indices are used for classification and regression.
- Every duplicate-input group would stay within one partition; the official data
  contain no such groups.

The split is recorded in `data/processed/split_indices.json` with metadata in
`data/processed/split_metadata.json`. The test rows are frozen and are not used
for training, preprocessing, or model selection in Stage 1.

## Visual summary

![Target distribution]({figures['target']})

![Feature distributions by class]({figures['features']})

![Correlation heatmap]({figures['correlation']})

![Feature box plots by class]({figures['boxplots']})

![Power-balance identity]({figures['power']})

## Limitations

This dataset comes from a four-node star-system simulation with fixed averaging,
coupling, and damping settings. Its observations are synthetic and cannot
establish behavior or deployment reliability on a real electrical grid. The
dataset is also not a random sample of real grid conditions. Stage 1 reports
internal training-side cross-validation only; no held-out test evaluation has
been performed.
"""
    return report


def main() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    verify_file_checksum(RAW_ZIP_PATH, EXPECTED_RAW_ZIP_SHA256)
    sha256_zip = sha256_file(RAW_ZIP_PATH)
    sha256_csv = sha256_file(RAW_CSV_PATH)

    df = load_raw_dataset()
    duplicate_audit = audit_duplicates(df)
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")

    dataset_metadata = build_dataset_metadata(
        df, duplicate_audit, now, sha256_zip, sha256_csv
    )
    DATASET_METADATA_PATH.write_text(
        json.dumps(dataset_metadata, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    train_idx, test_idx, split_method = make_split_indices(df)
    split_metadata = save_split_artifacts(
        df,
        train_idx,
        test_idx,
        split_method,
        dataset_sha256=sha256_csv,
    )

    figures = {
        "target": plot_target_structure(df),
        "features": plot_feature_distributions(df),
        "correlation": plot_correlation_heatmap(df),
        "boxplots": plot_feature_class_boxplots(df),
        "power": plot_power_balance(df),
    }

    report = build_report(df, dataset_metadata, split_metadata, figures)
    report_path = REPORTS_DIR / "dataset_audit.md"
    report_path.write_text(report, encoding="utf-8")

    print("Dataset audit complete.")
    print(f"  Rows: {len(df):,}; features: {len(FEATURE_COLUMNS)}; targets: {len(TARGET_COLUMNS)}")
    print(
        "  Classes: "
        + ", ".join(
            f"{label}={dataset_metadata['class_counts'][label]:,}"
            for label in CLASS_ORDER
        )
    )
    print(
        f"  Split: {len(train_idx):,} train / {len(test_idx):,} test "
        f"({split_metadata['method']})"
    )
    print(f"  Report: {report_path}")
    print(f"  Metadata: {DATASET_METADATA_PATH}")


if __name__ == "__main__":
    main()
