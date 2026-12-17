"""GridSense AI - lightweight Streamlit dashboard for the saved Stage 1 models."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    auc,
    average_precision_score,
    precision_recall_curve,
    roc_curve,
)

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from gridsense.config import (  # noqa: E402
    BOUNDARY_BAND,
    CLASSIFICATION_TARGET,
    DATASET_METADATA_PATH,
    FEATURE_COLUMNS,
    FIGURES_DIR,
)
from gridsense.data import (  # noqa: E402
    encode_classification_target,
    extract_features,
    load_raw_dataset,
)
from gridsense import inference as inference_module  # noqa: E402
from gridsense.inference import (  # noqa: E402
    DEFAULT_FREE_VALUES,
    EXAMPLE_SCENARIOS,
    FREE_PARAMETERS,
    ModelArtifactError,
    PARAMETER_RANGES,
    complete_feature_values,
    default_feature_values,
    predict_batch,
    predict_record,
    read_batch_csv,
    results_to_csv_bytes,
    validate_batch_frame,
    validate_features,
)
from gridsense.splitting import load_split_artifacts  # noqa: E402

REPORTS_DIR = PROJECT_ROOT / "reports"
NAVY = "#0B1E33"
SURFACE = "#122B45"
AMBER = "#F5A524"
TEXT = "#E6EDF3"
MUTED = "#9FB3C8"
POSITIVE = "#F5A524"

DISPLAY_NAMES = {
    "dummy_classifier": "Dummy Classifier",
    "logistic_regression": "Logistic Regression",
    "decision_tree": "Decision Tree",
    "knn": "K-Nearest Neighbors",
    "random_forest": "Random Forest",
    "dummy_regressor": "Dummy Regressor",
    "linear_regression": "Linear Regression",
    "random_forest_regressor": "Random Forest Regressor",
}

PAGE_NAMES = ["Overview", "Stability Analyzer", "Model Analysis"]

st.set_page_config(
    page_title="GridSense AI",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)


def inject_style() -> None:
    """Apply the dark navy theme accents on top of .streamlit/config.toml."""
    st.markdown(
        f"""
        <style>
        .hero {{
            border-left: 4px solid {AMBER};
            background: {SURFACE};
            padding: 1.1rem 1.3rem;
            border-radius: 8px;
            margin-bottom: 0.9rem;
        }}
        .hero h1 {{ margin: 0 0 0.25rem 0; font-size: 1.9rem; }}
        .hero p {{ margin: 0; color: {MUTED}; }}
        .badge {{
            display: inline-block;
            border: 1px solid {AMBER};
            color: {AMBER};
            border-radius: 999px;
            padding: 0.1rem 0.7rem;
            font-size: 0.75rem;
            letter-spacing: 0.04em;
            text-transform: uppercase;
            margin-bottom: 0.5rem;
        }}
        .note {{
            color: {MUTED};
            font-size: 0.86rem;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource(show_spinner=False)
def load_pipelines(selection: str = "all") -> tuple[dict | None, str | None]:
    """Load only the checksum-verified pipelines one page or section needs."""
    options: dict[str, dict[str, set[str] | None] | None] = {
        "all": None,
        "analyzer": {
            "classification": {"random_forest"},
            "regression": {"random_forest_regressor"},
        },
        "curves": {"classification": None},
    }
    try:
        return inference_module.load_trusted_pipelines(only=options[selection]), None
    except ModelArtifactError as exc:
        return None, str(exc)


@st.cache_data(show_spinner=False)
def load_metadata() -> dict:
    """Read stored metadata only; no model or dataset is loaded at startup."""
    return {
        "dataset_metadata": json.loads(
            DATASET_METADATA_PATH.read_text(encoding="utf-8")
        ),
        "evaluation_metadata": json.loads(
            (REPORTS_DIR / "evaluation_metadata.json").read_text(encoding="utf-8")
        ),
    }


@st.cache_data(show_spinner=False)
def read_report(name: str) -> pd.DataFrame:
    """Read one stored evaluation CSV on demand for the section that uses it."""
    return pd.read_csv(REPORTS_DIR / name)


@st.cache_data(show_spinner=False)
def load_curve_artifacts() -> dict:
    """Compute frozen-model classifier scores for the Model Analysis curves only."""
    pipelines, error = load_pipelines("curves")
    if pipelines is None:
        return {"error": error, "y_class": None, "classification_scores": {}}
    df = load_raw_dataset()
    _, test_idx, _ = load_split_artifacts()
    test_frame = df.iloc[test_idx].reset_index(drop=True)
    features = extract_features(test_frame)
    y_class = encode_classification_target(
        test_frame[CLASSIFICATION_TARGET]
    ).to_numpy()
    scores = {
        name: pipeline.predict_proba(features)[:, 1]
        for name, pipeline in pipelines["classification"].items()
    }
    return {"error": None, "y_class": y_class, "classification_scores": scores}


def style_axes(ax) -> None:
    """Match matplotlib output to the dark dashboard theme."""
    ax.set_facecolor(SURFACE)
    ax.figure.set_facecolor(NAVY)
    ax.tick_params(colors=TEXT, labelsize=8)
    ax.xaxis.label.set_color(TEXT)
    ax.yaxis.label.set_color(TEXT)
    ax.title.set_color(TEXT)
    for spine in ax.spines.values():
        spine.set_color("#2C4A66")
    ax.grid(color="#1E3A57", linewidth=0.6, alpha=0.7)
    ax.set_axisbelow(True)


def class_distribution_figure(counts: dict[str, int]) -> plt.Figure:
    """Draw the stable/unstable split as a labelled bar chart."""
    figure, ax = plt.subplots(figsize=(5.6, 3.4))
    style_axes(ax)
    names = ["Stable", "Unstable"]
    values = [counts["stable"], counts["unstable"]]
    bars = ax.bar(names, values, color=[MUTED, AMBER], width=0.55)
    ax.set_ylabel("Records")
    ax.set_title("Stable vs unstable records (simulated)")
    for bar, value in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + max(values) * 0.02,
            f"{value:,}",
            ha="center",
            color=TEXT,
            fontsize=9,
        )
    ax.set_ylim(0, max(values) * 1.16)
    figure.tight_layout()
    return figure


def grid_topology_figure() -> plt.Figure:
    """Draw the four-node star topology as a schematic, not a simulator."""
    from matplotlib.patches import Circle

    figure, ax = plt.subplots(figsize=(6.2, 5.0))
    style_axes(ax)
    ax.set_aspect("equal")
    ax.set_axis_off()

    center = (0.0, 0.0)
    consumers = (
        ("C2", 0.0, 1.0, "Consumer 2", "p2 · tau2 · g2", (0.0, 1.30)),
        ("C3", -0.87, -0.5, "Consumer 3", "p3 · tau3 · g3", (-0.95, -0.82)),
        ("C4", 0.87, -0.5, "Consumer 4", "p4 · tau4 · g4", (0.95, -0.82)),
    )
    for short, x, y, title, detail, label_position in consumers:
        ax.plot([center[0], x], [center[1], y], color=MUTED, linewidth=1.6, zorder=1)
        ax.add_patch(
            Circle((x, y), radius=0.14, facecolor=SURFACE, edgecolor=AMBER, linewidth=1.5, zorder=2)
        )
        ax.text(x, y, short, ha="center", va="center", color=TEXT, fontsize=8, zorder=3)
        ax.text(
            label_position[0],
            label_position[1],
            f"{title}\n{detail}",
            ha="center",
            va="center",
            color=TEXT,
            fontsize=6.8,
            zorder=3,
        )

    ax.add_patch(
        Circle(center, radius=0.20, facecolor=AMBER, edgecolor="#FFD27A", linewidth=1.2, zorder=2)
    )
    ax.text(center[0], center[1], "P", ha="center", va="center", color=NAVY, fontsize=11, fontweight="bold", zorder=3)
    ax.text(
        0.0,
        -0.34,
        "Producer\np1 · tau1 · g1",
        ha="center",
        va="center",
        color=TEXT,
        fontsize=7,
        zorder=3,
    )
    ax.text(
        0.0,
        1.55,
        "Four-node star topology (schematic; not a physical simulator)",
        ha="center",
        color=MUTED,
        fontsize=8.5,
    )
    ax.set_xlim(-1.4, 1.4)
    ax.set_ylim(-1.15, 1.7)
    figure.tight_layout()
    return figure


def comparison_figure(frame: pd.DataFrame, metric: str, title: str, better: str) -> plt.Figure:
    """Draw a themed horizontal bar chart for one held-out metric."""
    figure, ax = plt.subplots(figsize=(5.6, 3.4))
    style_axes(ax)
    ordered = frame.sort_values(metric, ascending=True)
    bars = ax.barh(ordered["display_name"], ordered[metric], color=AMBER)
    for bar, value in zip(bars, ordered[metric]):
        ax.text(
            value,
            bar.get_y() + bar.get_height() / 2,
            f" {value:.4f}",
            va="center",
            color=TEXT,
            fontsize=7.5,
        )
    metric_label = "Macro F1" if metric == "macro_f1" else "RMSE"
    ax.set_xlabel(f"{metric_label} ({better} is better)")
    ax.set_xlim(0, float(ordered[metric].max()) * 1.18)
    ax.set_title(title, fontsize=9)
    ax.tick_params(axis="y", labelsize=7.5)
    figure.tight_layout()
    return figure


def render_overview(data: dict) -> None:
    dataset = data["dataset_metadata"]
    evaluation = data["evaluation_metadata"]
    classification = read_report("test_classification_metrics.csv")
    regression = read_report("test_regression_metrics.csv")

    best_clf = classification.sort_values("macro_f1", ascending=False).iloc[0]
    best_reg = regression.sort_values("rmse").iloc[0]

    st.markdown(
        f"""
        <div class="hero">
          <span class="badge">Simulated data</span>
          <h1>GridSense AI</h1>
          <p>Electrical grid stability classification and regression on the
          UCI four-node star-system simulation. Held-out results from the
          saved Stage 1 pipelines.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.warning(
        "This dashboard uses simulated data generated by a four-node star-system "
        "model. It does not describe real power grids and must not be used for "
        "operational decisions."
    )

    columns = st.columns(4)
    columns[0].metric("Records", f"{dataset['dimensions']['rows']:,}")
    columns[1].metric("Input features", f"{dataset['dimensions']['features']}")
    columns[2].metric("Best macro F1 (test)", f"{best_clf['macro_f1']:.4f}")
    columns[3].metric("Best RMSE (test)", f"{best_reg['rmse']:.5f}")
    st.caption(
        f"Best classifier: {best_clf['display_name']} · "
        f"best regressor: {best_reg['display_name']} · "
        "held-out values read from reports/test_*.csv."
    )

    st.subheader("Dataset and provenance")
    provenance = pd.DataFrame(
        [
            ("Title", dataset["title"]),
            ("UCI dataset ID", str(dataset["uci_dataset_id"])),
            ("Author", ", ".join(dataset["authors"])),
            ("Publication year", str(dataset["publication_year"])),
            ("DOI", dataset["doi"]),
            ("License", dataset["license"]),
            ("Source", dataset["source_url"]),
            ("Rows / features", f"{dataset['dimensions']['rows']:,} / {dataset['dimensions']['features']}"),
            ("Targets", "stab (continuous), stabf (stable/unstable)"),
            ("Positive class", "unstable (encoded 1)"),
        ],
        columns=["Field", "Value"],
    )
    st.dataframe(provenance, hide_index=True, width="stretch")
    st.caption(
        f"Raw CSV SHA-256: {dataset['files']['csv']['sha256']} · "
        f"License: {dataset['license_url']}"
    )

    left, right = st.columns(2)
    with left:
        st.subheader("Class distribution")
        figure = class_distribution_figure(dataset["class_counts"])
        st.pyplot(figure)
        plt.close(figure)
        st.caption(
            f"Stable {dataset['class_counts']['stable']:,} "
            f"({dataset['class_percentages']['stable']:.1f}%) · "
            f"Unstable {dataset['class_counts']['unstable']:,} "
            f"({dataset['class_percentages']['unstable']:.1f}%)"
        )
    with right:
        st.subheader("Four-node topology")
        figure = grid_topology_figure()
        st.pyplot(figure)
        plt.close(figure)

    st.subheader("Saved model results")
    st.caption(
        "Held-out test set: "
        f"{evaluation['test_set']['n_records']:,} records "
        f"(stable {evaluation['test_set']['class_counts']['stable']:,}, "
        f"unstable {evaluation['test_set']['class_counts']['unstable']:,}). "
        "No model was retrained for this dashboard."
    )
    classification_view = classification[
        [
            "display_name",
            "accuracy",
            "balanced_accuracy",
            "macro_f1",
            "roc_auc",
            "average_precision",
        ]
    ].rename(
        columns={
            "display_name": "Model",
            "accuracy": "Accuracy",
            "balanced_accuracy": "Balanced accuracy",
            "macro_f1": "Macro F1",
            "roc_auc": "ROC-AUC",
            "average_precision": "Average precision",
        }
    )
    st.dataframe(
        classification_view, hide_index=True, width="stretch"
    )

    regression_view = regression[
        ["display_name", "mae", "rmse", "r2"]
    ].rename(
        columns={
            "display_name": "Model",
            "mae": "MAE",
            "rmse": "RMSE",
            "r2": "R²",
        }
    )
    st.dataframe(regression_view, hide_index=True, width="stretch")

    chart_left, chart_right = st.columns(2)
    with chart_left:
        figure = comparison_figure(
            classification, "macro_f1", "Held-out macro F1", "higher"
        )
        st.pyplot(figure)
        plt.close(figure)
    with chart_right:
        figure = comparison_figure(regression, "rmse", "Held-out RMSE", "lower")
        st.pyplot(figure)
        plt.close(figure)

    st.subheader("Scope and limitations")
    st.markdown(
        f"""
- Simulated data only: generated by a four-node star-system model with fixed
  parameters ({dataset['fixed_simulation_parameters']['coupling_strength']} coupling,
  {dataset['fixed_simulation_parameters']['damping']} damping). Not measurements
  from a real grid. The inputs `g1`–`g4` are coefficients proportional to price
  elasticity; damping and coupling are fixed simulation constants and are not
  input features.
- `stab` is the maximal real part of the characteristic-equation root. The
  label rule is unstable iff `stab > 0`. Each free input spans its documented
  range in a stratified uniform design (one value per 1/10,000 range stratum),
  not simple i.i.d. random draws; rows have no serial ordering.
- The dashboard displays saved predictions and stored post-hoc diagnostics. It
  contains no simulator, no retraining, and no threshold tuning.
- Scores on the simulated distribution do not establish real-world reliability,
  and the analyzer output is not operational guidance.
- `p1` is redundant by construction (`p1 = abs(p2 + p3 + p4)`; with negative
  `p2`–`p4` it is an exact linear combination). Correlated power features make
  individual linear coefficients and permutation importance unstable.
- Consumers 2–4 are exchangeable in the simulated star, but the fitted models
  are not permutation invariant; permuting consumer columns changes predictions.
  Full diagnostics are in `reports/model_evaluation_report.md`.
        """
    )


def analyzer_widgets() -> dict[str, float]:
    """Render grouped parameter controls and return the free input values."""
    st.subheader("Parameters")
    st.caption(
        "Ranges follow the UCI documentation. tau in s, p in s^-2, g in s^-1. "
        "g is a coefficient proportional to price elasticity (higher g = more "
        "elastic response); damping and coupling are fixed simulation constants, "
        "not input features. p1 is derived and not editable."
    )
    columns = st.columns(3)
    values: dict[str, float] = {}
    groups = (
        ("Reaction times (tau)", tuple(name for name in FREE_PARAMETERS if name.startswith("tau")), "s"),
        ("Nominal power (p)", tuple(name for name in FREE_PARAMETERS if name.startswith("p")), "s^-2"),
        ("Price elasticity (g)", tuple(name for name in FREE_PARAMETERS if name.startswith("g")), "s^-1"),
    )
    for column, (title, names, unit) in zip(columns, groups):
        with column:
            st.markdown(f"**{title}**")
            for name in names:
                low, high = PARAMETER_RANGES[name]
                values[name] = st.number_input(
                    f"{name} ({unit})",
                    min_value=float(low),
                    max_value=float(high),
                    value=float(DEFAULT_FREE_VALUES[name]),
                    step=0.05 if name.startswith("p") else 0.01,
                    key=name,
                    format="%.3f" if name.startswith(("p", "g")) else "%.2f",
                )
    return values


def reset_controls() -> None:
    """Restore the midpoint defaults (runs as a widget callback)."""
    for name, value in DEFAULT_FREE_VALUES.items():
        st.session_state[name] = float(value)


def load_scenario(name: str) -> None:
    """Apply one built-in scenario (runs as a widget callback)."""
    for key, value in EXAMPLE_SCENARIOS[name].items():
        st.session_state[key] = float(value)


def render_analyzer() -> None:
    pipelines, error = load_pipelines("analyzer")
    if pipelines is None:
        st.error(f"Saved model artifacts could not be loaded: {error}")
        st.info("The analyzer requires intact checksum-verified model files.")
        return
    classifier = pipelines["classification"]["random_forest"]
    regressor = pipelines["regression"]["random_forest_regressor"]

    st.markdown(
        """
        <div class="hero">
          <span class="badge">Simulated inference</span>
          <h1>Stability Analyzer</h1>
          <p>Score one simulated four-node configuration with the saved Random
          Forest classifier and regressor.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.caption(
        "The unstable score is an uncalibrated class probability from the saved "
        "model. Class labels follow the pipeline's own predict() rule; no "
        "threshold is tuned in this dashboard."
    )

    control_columns = st.columns([3, 1])
    with control_columns[0]:
        free_values = analyzer_widgets()
    with control_columns[1]:
        st.markdown("**Illustrative presets**")
        st.caption("Input settings only; not simulator runs.")
        for label in EXAMPLE_SCENARIOS:
            st.button(
                label,
                key=f"scenario_{label}",
                on_click=load_scenario,
                args=(label,),
                width="stretch",
            )
        st.button(
            "Reset to defaults",
            key="reset_defaults",
            on_click=reset_controls,
            width="stretch",
        )

    values = complete_feature_values(free_values)
    st.metric(
        "Derived p1 = -(p2 + p3 + p4)",
        f"{values['p1']:.4f} s^-2",
        help="Computed from the documented identity p1 + p2 + p3 + p4 = 0.",
    )

    errors = validate_features(values)
    if errors:
        for error in errors:
            st.error(error)
        st.info("Resolve the validation errors to see predictions.")
    else:
        result = predict_record(classifier, regressor, values)
        metric_columns = st.columns(4)
        metric_columns[0].metric(
            "Predicted class", result["predicted_class"].capitalize()
        )
        metric_columns[1].metric(
            "Unstable score (uncalibrated)", f"{result['unstable_score']:.3f}"
        )
        metric_columns[2].metric("Predicted stab", f"{result['predicted_stab']:+.4f}")
        metric_columns[3].metric(
            "Classifier-regressor agreement", result["agreement"].capitalize()
        )

        if result["at_boundary"]:
            st.info(
                "Predicted stab is exactly zero, the stability boundary itself. "
                "No sign-implied class exists, so agreement is reported as boundary."
            )
        elif result["near_boundary"]:
            st.warning(
                f"Predicted stab lies within |stab| <= {BOUNDARY_BAND} of the "
                "boundary. Small simulated changes can flip the implied class, so "
                "treat the agreement state with care."
            )
        if result["agreement"] == "disagree":
            st.warning(
                "The classifier label and the regressor's sign rule disagree for "
                "this configuration. This is expected near the simulated boundary."
            )

        st.subheader("Derived feature vector (documented order)")
        vector = pd.DataFrame(
            [{"Feature": name, "Value": values[name]} for name in FEATURE_COLUMNS]
        )
        st.table(vector)
        st.caption(
            "Power-balance residual: "
            f"|p1 + p2 + p3 + p4| = "
            f"{abs(values['p1'] + values['p2'] + values['p3'] + values['p4']):.2e}"
        )

    render_batch_section(pipelines)


def render_batch_section(pipelines: dict[str, dict[str, object]]) -> None:
    st.divider()
    st.subheader("Batch CSV inference")
    st.caption(
        f"Required columns: {', '.join(FEATURE_COLUMNS)} in any order. "
        "Target columns are rejected. p1 must satisfy "
        "p1 = abs(p2 + p3 + p4). Up to 5,000 rows."
    )

    classifier = pipelines["classification"]["random_forest"]
    regressor = pipelines["regression"]["random_forest_regressor"]
    template = pd.DataFrame([default_feature_values()], columns=FEATURE_COLUMNS)
    st.download_button(
        "Download CSV template",
        data=results_to_csv_bytes(template),
        file_name="gridsense_batch_template.csv",
        mime="text/csv",
        key="batch_template",
    )

    uploaded = st.file_uploader("Upload batch CSV", type=["csv"], key="batch_upload")
    if uploaded is None:
        return

    try:
        frame = read_batch_csv(uploaded)
    except Exception as exc:  # pragma: no cover - depends on uploaded bytes
        st.error(f"The batch CSV could not be read: {exc}")
        return

    errors = validate_batch_frame(frame)
    if errors:
        st.error("The batch was rejected:")
        for error in errors:
            st.error(error)
        return

    results = predict_batch(classifier, regressor, frame)
    counts = results["predicted_class"].value_counts()
    st.success(f"Scored {len(results):,} records.")
    summary = st.columns(3)
    summary[0].metric("Predicted stable", int(counts.get("stable", 0)))
    summary[1].metric("Predicted unstable", int(counts.get("unstable", 0)))
    summary[2].metric(
        "Near boundary", int(results["near_boundary"].sum())
    )
    st.dataframe(results.head(50), hide_index=True, width="stretch")
    if len(results) > 50:
        st.caption("Showing the first 50 scored rows; the download contains all rows.")
    st.download_button(
        "Download scored CSV",
        data=results_to_csv_bytes(results),
        file_name="gridsense_scored_batch.csv",
        mime="text/csv",
        key="batch_download",
    )


def curve_figure(data: dict, kind: str) -> plt.Figure:
    """Plot ROC or precision-recall curves for all saved classifiers."""
    y_class = data["y_class"]
    figure, ax = plt.subplots(figsize=(6.4, 4.6))
    style_axes(ax)
    for name, scores in data["classification_scores"].items():
        if kind == "roc":
            fpr, tpr, _ = roc_curve(y_class, scores)
            value = auc(fpr, tpr)
            ax.plot(fpr, tpr, linewidth=1.6, label=f"{DISPLAY_NAMES[name]} ({value:.3f})")
        else:
            precision, recall, _ = precision_recall_curve(y_class, scores)
            value = average_precision_score(y_class, scores)
            ax.plot(recall, precision, linewidth=1.6, label=f"{DISPLAY_NAMES[name]} ({value:.3f})")
        ax.set_xlabel("False positive rate" if kind == "roc" else "Recall")
        ax.set_ylabel("True positive rate" if kind == "roc" else "Precision")
    if kind == "roc":
        ax.plot([0, 1], [0, 1], linestyle="--", color=MUTED, linewidth=0.9)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.01)
        ax.set_title("ROC curves on held-out records")
    else:
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.01)
        ax.set_title("Precision-recall curves on held-out records")
    legend = ax.legend(fontsize=7, loc="lower left" if kind == "roc" else "lower right")
    legend.get_frame().set_facecolor(SURFACE)
    legend.get_frame().set_edgecolor("#2C4A66")
    for text in legend.get_texts():
        text.set_color(TEXT)
    figure.tight_layout()
    return figure


def importance_figure(importance: pd.DataFrame) -> plt.Figure:
    """Mean permutation importance across non-dummy models per task."""
    figure, axes = plt.subplots(1, 2, figsize=(11.0, 4.2))
    for ax, task in zip(axes, ("classification", "regression")):
        subset = importance.loc[
            (importance["task"] == task)
            & (importance["method"] == "permutation")
            & (~importance["model"].str.startswith("dummy"))
        ]
        aggregated = (
            subset.groupby("feature")["importance"]
            .mean()
            .reindex(FEATURE_COLUMNS)
            .sort_values()
        )
        style_axes(ax)
        ax.barh(
            aggregated.index,
            aggregated.to_numpy(),
            color=POSITIVE if task == "classification" else "#E8A0AA",
        )
        ax.set_title(
            f"{task.capitalize()}: mean permutation importance",
            fontsize=9,
        )
        ax.set_xlabel(
            "Drop in macro F1" if task == "classification" else "Drop in negative RMSE"
        )
    figure.tight_layout()
    return figure


def render_model_analysis(data: dict, curves: dict) -> None:
    evaluation = data["evaluation_metadata"]
    classification = read_report("test_classification_metrics.csv")
    regression = read_report("test_regression_metrics.csv")
    importance = read_report("test_feature_importance.csv")
    boundary = read_report("test_boundary_analysis.csv")
    classification_diag = read_report("test_classification_diagnostics.csv")
    confidence_intervals = read_report("test_metric_confidence_intervals.csv")
    disagreement = read_report("test_disagreement_performance.csv")
    residual_conditional = read_report("test_residual_conditional.csv")
    error_location = read_report("test_regression_error_location.csv")
    linear_coefficients = read_report("test_linear_coefficients.csv")
    consumer_permutation = read_report("test_consumer_permutation.csv")

    st.markdown(
        """
        <div class="hero">
          <span class="badge">Held-out analysis</span>
          <h1>Model Analysis</h1>
          <p>Stored metrics and post-hoc diagnostics for the saved pipelines on
          the frozen test partition.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.caption(
        f"Test set: {evaluation['test_set']['n_records']:,} records · "
        f"split {evaluation['test_set']['split_indices_sha256'][:12]}… · "
        "models retrained: no · thresholds changed: no"
    )

    st.subheader("Classification metrics")
    table = classification[
        [
            "display_name",
            "accuracy",
            "balanced_accuracy",
            "macro_f1",
            "roc_auc",
            "average_precision",
            "false_positive",
            "false_negative",
        ]
    ].rename(
        columns={
            "display_name": "Model",
            "accuracy": "Accuracy",
            "balanced_accuracy": "Balanced accuracy",
            "macro_f1": "Macro F1",
            "roc_auc": "ROC-AUC",
            "average_precision": "Average precision",
            "false_positive": "FP (stable→unstable)",
            "false_negative": "FN (unstable→stable)",
        }
    )
    st.dataframe(table, hide_index=True, width="stretch")

    calibration_view = classification_diag[
        [
            "display_name",
            "brier_score",
            "ece_10bin",
            "mean_predicted_probability",
        ]
    ].rename(
        columns={
            "display_name": "Model",
            "brier_score": "Brier score",
            "ece_10bin": "ECE (10 equal-width bins)",
            "mean_predicted_probability": "Mean predicted unstable score",
        }
    )
    classification_ci = confidence_intervals.loc[
        confidence_intervals["task"] == "classification"
    ].copy()
    classification_ci["Estimate [95% CI]"] = classification_ci.apply(
        lambda row: (
            f"{row['estimate']:.4f} "
            f"[{row['ci_low']:.4f}, {row['ci_high']:.4f}]"
        ),
        axis=1,
    )
    ci_view = classification_ci.pivot(
        index="display_name", columns="metric", values="Estimate [95% CI]"
    ).reset_index()
    with st.expander("Post-hoc test-set diagnostics: Brier, calibration, 95% CIs"):
        st.caption(
            "Descriptive diagnostics computed from frozen test-set predictions; "
            "no model, threshold, or feature was changed or selected from them."
        )
        st.dataframe(calibration_view, hide_index=True, width="stretch")
        st.dataframe(ci_view, hide_index=True, width="stretch")

    with st.expander("Training-CV metrics (Stage 1)"):
        cv = read_report("classification_cv_results.csv")[
            ["model", "candidate_id", "macro_f1_mean", "macro_f1_std", "roc_auc_mean"]
        ].rename(
            columns={
                "model": "Model",
                "candidate_id": "Candidate",
                "macro_f1_mean": "Macro F1 mean",
                "macro_f1_std": "Macro F1 std",
                "roc_auc_mean": "ROC-AUC mean",
            }
        )
        st.dataframe(cv, hide_index=True, width="stretch")

    st.image(
        str(FIGURES_DIR / "classification_confusion_matrices.png"),
        caption="Held-out confusion matrices (unstable is the positive class)",
    )

    curve_columns = st.columns(2)
    if curves.get("error"):
        st.warning(
            f"Saved classification artifacts could not be loaded for the curves: "
            f"{curves['error']}"
        )
    else:
        with curve_columns[0]:
            figure = curve_figure(curves, "roc")
            st.pyplot(figure)
            plt.close(figure)
        with curve_columns[1]:
            figure = curve_figure(curves, "pr")
            st.pyplot(figure)
            plt.close(figure)

    st.subheader("Regression metrics and residuals")
    regression_table = regression[
        ["display_name", "mae", "rmse", "r2", "mean_residual", "max_absolute_error"]
    ].rename(
        columns={
            "display_name": "Model",
            "mae": "MAE",
            "rmse": "RMSE",
            "r2": "R²",
            "mean_residual": "Mean residual",
            "max_absolute_error": "Max abs error",
        }
    )
    st.dataframe(regression_table, hide_index=True, width="stretch")
    st.image(
        str(FIGURES_DIR / "regression_residuals.png"),
        caption="Random Forest Regressor: predicted vs actual and residual distribution",
    )

    conditional_view = residual_conditional[
        [
            "display_name",
            "bias",
            "residual_prediction_correlation",
            "residual_on_prediction_slope",
            "mean_residual_q1",
            "mean_residual_q3",
            "mean_residual_q5",
        ]
    ].rename(
        columns={
            "display_name": "Model",
            "bias": "Mean residual",
            "residual_prediction_correlation": "Corr(resid, pred)",
            "residual_on_prediction_slope": "Slope resid~pred",
            "mean_residual_q1": "Mean resid Q1 pred",
            "mean_residual_q3": "Mean resid Q3 pred",
            "mean_residual_q5": "Mean resid Q5 pred",
        }
    )
    st.markdown(
        "**Conditional residuals (post-hoc).** A near-zero mean residual does not "
        "establish the absence of conditional bias. Grouping the same frozen "
        "test-set predictions by prediction quintile (Q1 lowest to Q5 highest) "
        "shows systematic under- and over-prediction for the Random Forest "
        "Regressor despite its near-zero mean residual."
    )
    st.dataframe(conditional_view, hide_index=True, width="stretch")

    error_view = error_location[
        [
            "display_name",
            "mae_inside",
            "mae_outside",
            "top10_share_inside_band",
            "max_abs_error_inside",
            "max_abs_error_outside",
        ]
    ].rename(
        columns={
            "display_name": "Model",
            "mae_inside": "MAE inside band",
            "mae_outside": "MAE outside band",
            "top10_share_inside_band": "Share of top 10% errors inside band",
            "max_abs_error_inside": "Max abs error inside",
            "max_abs_error_outside": "Max abs error outside",
        }
    )
    st.markdown(
        "**Where do the largest regression errors sit?** Contrary to a common "
        "misreading, they do not concentrate near the stability boundary: for "
        "the Random Forest Regressor, MAE is lower inside the band than outside, "
        "the largest absolute error lies outside it, and a smaller share of the "
        "top 10% errors falls inside the band than the band's share of records."
    )
    st.dataframe(error_view, hide_index=True, width="stretch")

    st.subheader("Feature importance")
    st.caption(
        "Permutation importance measured on held-out records; native impurity "
        "and absolute coefficients are stored in test_feature_importance.csv. "
        "Importance is descriptive only: no feature was removed or selected. "
        "Correlated features share credit and permutation can create unrealistic "
        "feature combinations."
    )
    figure = importance_figure(importance)
    st.pyplot(figure)
    plt.close(figure)

    coefficient_view = linear_coefficients[
        ["feature", "raw_coefficient", "standardized_coefficient"]
    ].rename(
        columns={
            "feature": "Feature",
            "raw_coefficient": "Raw coefficient (stab per input unit)",
            "standardized_coefficient": "Standardized coefficient (stab SD per feature SD)",
        }
    )
    st.markdown(
        "**Linear Regression: raw vs standardized coefficients.** Raw "
        "coefficients depend on feature units and cannot be compared directly "
        "across `tau`, `p`, and `g`. Because all `p2`–`p4` are negative, "
        "`p1 = -(p2 + p3 + p4)` is an exact linear combination, so the individual "
        "power coefficients are not separately identifiable and the 12-feature "
        "design has rank 11. Permutation importance for correlated power features "
        "is correspondingly unstable and splits credit among them."
    )
    st.dataframe(coefficient_view, hide_index=True, width="stretch")

    st.subheader("Stability boundary analysis")
    st.markdown(
        f"Records with `|stab| <= {BOUNDARY_BAND}` sit within a narrow band "
        "around the sign boundary. The band is a diagnostic definition, not a "
        "model threshold."
    )
    boundary_view = boundary[
        [
            "task",
            "model",
            "n_boundary",
            "inside_value",
            "outside_value",
            "ratio",
        ]
    ].copy()
    boundary_view["model"] = boundary_view["model"].map(
        lambda name: DISPLAY_NAMES.get(name, name)
    )
    boundary_view = boundary_view.rename(
        columns={
            "task": "Task",
            "model": "Model",
            "n_boundary": "Boundary records",
            "inside_value": "Inside error/MAE",
            "outside_value": "Outside error/MAE",
            "ratio": "Ratio",
        }
    )
    st.table(boundary_view)
    st.image(
        str(FIGURES_DIR / "stability_boundary_errors.png"),
        caption="Error inside vs outside the boundary band",
    )

    st.markdown(
        f"""
**Why classification error is higher near the boundary.** The simulated
continuous target is concentrated around zero: about
{boundary.loc[boundary['task'] == 'classification', 'n_boundary'].iloc[0] / evaluation['test_set']['n_records']:.1%}
of held-out records fall inside `|stab| <= {BOUNDARY_BAND}`. A small regression
error of a few thousandths of a `stab` unit can therefore move a record across
the zero sign boundary, so a classifier must place that sign boundary exactly.
Its error rate is much higher inside the band (for Random Forest,
{boundary.loc[(boundary['task'] == 'classification') & (boundary['model'] == 'random_forest'), 'inside_value'].iloc[0]:.3f}
inside vs
{boundary.loc[(boundary['task'] == 'classification') & (boundary['model'] == 'random_forest'), 'outside_value'].iloc[0]:.3f}
outside). **Regression error does not follow that pattern**: for Random Forest
the MAE inside the band is
{error_location.loc[error_location['model'] == 'random_forest_regressor', 'mae_inside'].iloc[0]:.4f}
versus
{error_location.loc[error_location['model'] == 'random_forest_regressor', 'mae_outside'].iloc[0]:.4f}
outside, and the largest absolute residuals occur away from the boundary.
        """
    )

    st.subheader("Classifier-regressor agreement")
    st.image(
        str(FIGURES_DIR / "classifier_regressor_agreement.png"),
        caption="Agreement between classifier labels and the regressor sign rule",
    )
    st.caption(
        "Dummy baseline models agree trivially and are excluded from the "
        "aggregate summary in the evaluation report."
    )
    non_dummy_disagreement = disagreement.loc[
        ~disagreement["classifier"].str.startswith("dummy")
        & ~disagreement["regressor"].str.startswith("dummy")
    ].copy()
    disagreement_view = non_dummy_disagreement[
        [
            "classifier",
            "regressor",
            "n_disagree",
            "classifier_accuracy_on_disagreements",
            "regressor_accuracy_on_disagreements",
        ]
    ].rename(
        columns={
            "classifier": "Classifier",
            "regressor": "Regressor",
            "n_disagree": "Disagreements",
            "classifier_accuracy_on_disagreements": "Classifier accuracy on disagreements",
            "regressor_accuracy_on_disagreements": "Regressor accuracy on disagreements",
        }
    )
    st.markdown(
        "**Disagreement performance (post-hoc).** On records where the classifier "
        "label and the regressor sign rule disagree, these are the respective "
        "accuracies against the held-out `stabf` label. This describes the frozen "
        "models only and is not used for selection."
    )
    st.dataframe(disagreement_view, hide_index=True, width="stretch")

    permutation_summary = (
        consumer_permutation.groupby(["task", "model"])[
            ["mean_abs_change", "label_flip_rate", "sign_flip_rate"]
        ]
        .mean()
        .reset_index()
        .rename(
            columns={
                "task": "Task",
                "model": "Model",
                "mean_abs_change": "Mean |change| (6 consumer permutations)",
                "label_flip_rate": "Mean label flip rate",
                "sign_flip_rate": "Mean sign flip rate",
            }
        )
    )
    st.caption(
        "Consumer permutation sensitivity: the simulated star is symmetric among "
        "consumers 2–4, yet permuting those columns changes frozen-model outputs "
        "(mean over all six permutations). The models are not permutation "
        "invariant, so individual consumer labels should not be read physically."
    )
    st.dataframe(permutation_summary, hide_index=True, width="stretch")


def initial_page() -> str:
    """Honor a ?page= deep link, falling back to the overview."""
    requested = st.query_params.get("page")
    return requested if requested in PAGE_NAMES else PAGE_NAMES[0]


def main() -> None:
    inject_style()
    data = load_metadata()

    st.sidebar.markdown("## ⚡ GridSense AI")
    page = st.sidebar.radio(
        "Navigation",
        PAGE_NAMES,
        index=PAGE_NAMES.index(initial_page()),
        key="page",
    )
    st.sidebar.divider()
    st.sidebar.markdown(
        """
        <p class="note">Simulated four-node star-system data (UCI 471).<br>
        Not operational guidance.<br>
        CPU-only, saved Stage 1 pipelines.</p>
        """,
        unsafe_allow_html=True,
    )
    st.sidebar.caption("CPU only · saved pipelines · no retraining")

    if page == "Overview":
        render_overview(data)
    elif page == "Stability Analyzer":
        render_analyzer()
    else:
        render_model_analysis(data, load_curve_artifacts())


if __name__ == "__main__":
    main()
