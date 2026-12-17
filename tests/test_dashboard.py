"""Page-rendering and interaction tests for the Streamlit dashboard."""

from __future__ import annotations

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
APP_PATH = PROJECT_ROOT / "app.py"
TIMEOUT = 180


def new_app() -> AppTest:
    app = AppTest.from_file(str(APP_PATH), default_timeout=TIMEOUT)
    app.run()
    return app


def open_page(page: str) -> AppTest:
    app = new_app()
    app.sidebar.radio[0].set_value(page)
    app.run()
    return app


def set_inputs(app: AppTest, values: dict[str, float]) -> None:
    widgets = {widget.key: widget for widget in app.get("number_input")}
    for key, value in values.items():
        widgets[key].set_value(value)


def metric_values(app: AppTest) -> dict[str, str]:
    return {metric.label: metric.value for metric in app.metric}


def button_by_key(app: AppTest, key: str):
    for button in app.button:
        if button.key == key:
            return button
    raise AssertionError(f"Button with key {key!r} not found.")


def test_app_boots_and_overview_renders_without_errors():
    app = new_app()
    assert not app.exception
    assert [page.value for page in app.sidebar.radio] == ["Overview"]

    metrics = metric_values(app)
    assert metrics["Records"] == "10,000"
    assert metrics["Input features"] == "12"
    assert "Best macro F1 (test)" in metrics
    assert "Best RMSE (test)" in metrics
    assert app.warning
    assert any("simulated data" in item.value.lower() for item in app.warning)
    assert any("GridSense AI" in item.value for item in app.markdown)
    assert len(app.dataframe) >= 3
    assert any("Scope and limitations" in item.value for item in app.subheader)
    assert any("star-system model" in item.value for item in app.markdown)


def test_analyzer_renders_controls_predictions_and_batch_tools():
    app = open_page("Stability Analyzer")
    assert not app.exception

    inputs = app.get("number_input")
    assert [widget.key for widget in inputs] == [
        "tau1",
        "tau2",
        "tau3",
        "tau4",
        "p2",
        "p3",
        "p4",
        "g1",
        "g2",
        "g3",
        "g4",
    ]
    assert all(widget.value == pytest.approx(5.25) for widget in inputs[:4])

    metrics = metric_values(app)
    assert metrics["Derived p1 = -(p2 + p3 + p4)"] == "3.7500 s^-2"
    assert metrics["Predicted class"] in {"Stable", "Unstable"}
    assert "Predicted stab" in metrics
    assert "Classifier-regressor agreement" in metrics

    assert len(app.get("file_uploader")) == 1
    download_labels = [button.label for button in app.get("download_button")]
    assert "Download CSV template" in download_labels
    assert len(app.button) == 4  # three scenarios plus reset


def test_analyzer_parameter_changes_update_the_prediction():
    app = open_page("Stability Analyzer")
    assert metric_values(app)["Predicted class"] == "Unstable"

    set_inputs(
        app,
        {
            "tau1": 9.0,
            "tau2": 9.0,
            "tau3": 9.0,
            "tau4": 9.0,
            "p2": -2.0,
            "p3": -2.0,
            "p4": -2.0,
            "g1": 0.1,
            "g2": 0.1,
            "g3": 0.1,
            "g4": 0.1,
        },
    )
    app.run()
    assert not app.exception
    metrics = metric_values(app)
    assert metrics["Predicted class"] == "Stable"
    assert float(metrics["Predicted stab"]) < 0.0
    assert metrics["Classifier-regressor agreement"] == "Agree"


def test_analyzer_scenario_and_reset_buttons():
    app = open_page("Stability Analyzer")
    stable_preset = "scenario_Illustrative A: high reaction times, low price elasticity"
    unstable_preset = "scenario_Illustrative B: low reaction times, high price elasticity"
    assert all("damping" not in button.key.lower() for button in app.button)

    button_by_key(app, stable_preset).click()
    app.run()
    assert not app.exception
    assert metric_values(app)["Predicted class"] == "Stable"

    button_by_key(app, unstable_preset).click()
    app.run()
    assert metric_values(app)["Predicted class"] == "Unstable"

    button_by_key(app, "reset_defaults").click()
    app.run()
    assert metric_values(app)["Predicted class"] == "Unstable"
    assert metric_values(app)["Derived p1 = -(p2 + p3 + p4)"] == "3.7500 s^-2"


def test_model_analysis_renders_metrics_curves_and_boundary_explanation():
    app = open_page("Model Analysis")
    assert not app.exception

    assert [sub.value for sub in app.subheader] == [
        "Classification metrics",
        "Regression metrics and residuals",
        "Feature importance",
        "Stability boundary analysis",
        "Classifier-regressor agreement",
    ]
    assert len(app.dataframe) >= 8
    assert len(app.get("table")) == 1
    assert len(app.get("image")) == 7
    assert len(app.expander) == 2
    markdown = "\n".join(
        [item.value for item in app.markdown] + [item.value for item in app.caption]
    )
    assert "Why classification error is higher near the boundary" in markdown
    assert "does not establish the absence of conditional bias" in markdown
    assert "do not concentrate near the stability boundary" in markdown
    assert "rank 11" in markdown
    assert "not permutation invariant" in markdown


def test_missing_or_corrupted_models_degrade_gracefully(monkeypatch):
    import streamlit as st

    import gridsense.inference as inference

    def fail(*args, **kwargs):
        raise inference.ModelArtifactError("Simulated missing model artifact.")

    monkeypatch.setattr(inference, "load_trusted_pipelines", fail)
    st.cache_resource.clear()
    st.cache_data.clear()
    try:
        overview = new_app()
        assert not overview.exception
        assert not overview.error

        app = open_page("Stability Analyzer")
        assert not app.exception
        assert any("Saved model artifacts could not be loaded" in item.value for item in app.error)

        analysis = open_page("Model Analysis")
        assert not analysis.exception
        assert any("could not be loaded" in item.value for item in analysis.warning)
    finally:
        st.cache_resource.clear()
        st.cache_data.clear()
