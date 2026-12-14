"""Interactive prediction: single-patient calculator and batch CSV scoring."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src import dataset as data_lib
from src import eda, ui
from src.config import DISCLAIMER, FEATURES, FEATURE_HELP, FEATURE_LABELS, FEATURE_UNITS
from src.modeling import Experiment, logreg_contributions, predict_single
from src.theme import DANGER, FONT_STACK, GRID, INK, MUTED, PRIMARY, WARN, style_fig

INPUT_RANGES = {
    "Pregnancies": (0, 17, 1),
    "Glucose": (40, 200, 1),
    "BloodPressure": (20, 122, 1),
    "SkinThickness": (5, 99, 1),
    "Insulin": (10, 850, 1),
    "BMI": (15.0, 70.0, 0.1),
    "DiabetesPedigreeFunction": (0.05, 2.5, 0.01),
    "Age": (18, 85, 1),
}

_RESULT_COLORS = {0: PRIMARY, 1: DANGER}


def _risk_band(probability: float) -> tuple[str, str, str]:
    """Return (label, css class, human sentence) for a probability."""
    if probability < 0.33:
        return "Lower", "hs-risk--low", "below the cohort's typical risk range"
    if probability < 0.66:
        return "Elevated", "hs-risk--moderate", "within the cohort's typical risk range"
    return "High", "hs-risk--high", "above the cohort's typical risk range"


def _gauge(probability: float) -> go.Figure:
    pct = probability * 100
    color = PRIMARY if probability < 0.33 else (WARN if probability < 0.66 else DANGER)
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=pct,
            domain=dict(x=[0.06, 0.94], y=[0.0, 1.0]),
            number={"suffix": "%", "font": {"size": 38, "color": INK, "family": FONT_STACK}},
            gauge={
                "axis": {"range": [0, 100], "ticksuffix": "%", "tickcolor": GRID},
                "bar": {"color": color, "thickness": 0.3},
                "bgcolor": "#F1F5F9",
                "borderwidth": 0,
                "steps": [
                    {"range": [0, 33], "color": "#EFF6FF"},
                    {"range": [33, 66], "color": "#FBF3E4"},
                    {"range": [66, 100], "color": "#FDECEC"},
                ],
                "threshold": {"line": {"color": MUTED, "width": 2}, "thickness": 0.85, "value": 50},
            },
        )
    )
    fig.update_layout(
        height=270,
        margin=dict(l=44, r=44, t=24, b=6),
        font=dict(family=FONT_STACK, size=13, color=INK),
        paper_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def _probability_bars(experiment: Experiment, features: pd.DataFrame) -> go.Figure:
    names, probs, colors = [], [], []
    for i, (name, bundle) in enumerate(experiment.bundles.items()):
        proba, _ = predict_single(bundle, features)
        names.append(name)
        probs.append(proba * 100)
        colors.append(_RESULT_COLORS[i % 2])
    fig = go.Figure(
        go.Bar(
            x=probs,
            y=names,
            orientation="h",
            marker_color=colors,
            text=[f"{p:.1f}%" for p in probs],
            textposition="outside",
            cliponaxis=False,
            hovertemplate="%{y}<br>%{x:.1f}%<extra></extra>",
        )
    )
    fig.update_layout(
        xaxis=dict(range=[0, 108], title="Probability of diabetes (%)"),
        yaxis=dict(autorange="reversed"),
    )
    return style_fig(fig, height=220, show_legend=False, margins=dict(l=8, r=8, t=16, b=8))


def render(ctx) -> None:
    ui.masthead(
        "Risk calculator",
        "Estimate diabetes probability for a single patient, or score a whole CSV "
        "in bulk.",
        eyebrow="Modelling",
    )

    if ctx.experiment is None:
        ui.empty(
            "No model available",
            "A model is required to produce predictions. Upload a labelled cohort or "
            "switch back to the bundled sample.",
            hint="Dataset → upload a CSV with an Outcome column",
        )
        ui.disclaimer_box(DISCLAIMER)
        return

    if not ctx.model_from_dataset:
        ui.callout(
            f"The active cohort has no outcome column, so predictions use the bundled "
            f"model (<b>{ctx.model_source}</b>).",
            "info",
            title="Model source",
        )

    single, batch = st.tabs(["Single patient", "Batch CSV"])
    with single:
        _single(ctx)
    with batch:
        _batch(ctx)

    ui.disclaimer_box(DISCLAIMER)


# --- Single patient --------------------------------------------------------
def _single(ctx) -> None:
    experiment = ctx.experiment
    medians = ctx.dataset.clean[FEATURES].median()

    with st.form("predict-form"):
        st.markdown('<div class="hs-eyebrow">Patient measurements</div>', unsafe_allow_html=True)
        cols = st.columns(4, gap="medium")
        values: dict = {}
        for i, feature in enumerate(FEATURES):
            low, high, step = INPUT_RANGES[feature]
            default = float(np.clip(medians[feature], low, high))
            unit = FEATURE_UNITS.get(feature, "")
            label = (
                f"{FEATURE_LABELS[feature]} ({unit})"
                if unit not in {"", "count", "score"}
                else FEATURE_LABELS[feature]
            )
            with cols[i % 4]:
                if float(step).is_integer():
                    values[feature] = st.slider(
                        label, int(low), int(high), int(round(default)), int(step),
                        help=FEATURE_HELP[feature],
                    )
                else:
                    values[feature] = st.slider(
                        label, float(low), float(high), round(default, 2), float(step),
                        help=FEATURE_HELP[feature],
                    )
        submitted = st.form_submit_button("Estimate risk", type="primary", width="stretch")

    if submitted:
        st.session_state["patient"] = dict(values)

    patient = st.session_state.get("patient")
    if patient is None:
        ui.note(
            "Set the measurements above and choose <b>Estimate risk</b> to see a probability."
        )
        return

    features = pd.DataFrame([patient])
    model_name = st.radio(
        "Explain with",
        list(experiment.bundles),
        horizontal=True,
        key="predict-model",
    )
    bundle = experiment.bundles[model_name]
    probability, prediction = predict_single(bundle, features)
    label, css_class, sentence = _risk_band(probability)

    st.write("")
    left, right = st.columns([1, 1.1], gap="large")
    with left:
        ui.chart(_gauge(probability), key="predict-gauge")
        ui.risk_banner(
            css_class,
            f"{label} likelihood",
            f"— the model estimates the probability of diabetes at "
            f"<b>{probability * 100:.1f}%</b> (classified as "
            f"<b>{'diabetes' if prediction else 'no diabetes'}</b> at a 0.50 threshold), "
            f"{sentence}.",
        )
    with right:
        ui.section("Both models")
        ui.chart(_probability_bars(experiment, features), key="predict-bars")
        st.caption(
            "Logistic regression is linear and easy to explain; the random forest can "
            "capture interactions. Agreement between the two adds confidence."
        )

    ui.section("Inputs vs the cohort")
    comparison = pd.DataFrame(
        {
            "Feature": [FEATURE_LABELS[f] for f in FEATURES],
            "Your value": [patient[f] for f in FEATURES],
            "Cohort median": [round(float(medians[f]), 2) for f in FEATURES],
        }
    )
    comparison["Compared with median"] = np.where(
        comparison["Your value"] > comparison["Cohort median"],
        "Above",
        np.where(comparison["Your value"] < comparison["Cohort median"], "Below", "Typical"),
    )
    ui.table(comparison)

    if bundle.importance_signed:
        ui.section(
            f"Why this prediction — {model_name}",
            "Each bar is the signed contribution to this patient's decision score.",
        )
        contributions = logreg_contributions(bundle, features)
        ui.chart(eda.importance_bar(contributions, signed=True, height=320), key="predict-contrib")
    else:
        ui.section(
            f"What matters most — {model_name}",
            "A random forest is non-linear, so its global feature importance is shown "
            "rather than a single-patient breakdown.",
        )
        ui.chart(eda.importance_bar(bundle.importance, height=320), key="predict-importance")


# --- Batch CSV -------------------------------------------------------------
def _batch(ctx) -> None:
    experiment = ctx.experiment
    ui.section(
        "Score a CSV",
        "Upload a file with the eight measurements; each row is scored with the chosen model.",
    )

    model_name = st.selectbox("Model", list(experiment.bundles), key="batch-model")
    uploaded = st.file_uploader("CSV or TSV", type=["csv", "tsv", "txt"], key="batch-upload")

    if uploaded is None:
        ui.note(
            "Need a template? Download one from the <b>Dataset</b> page and fill in the rows."
        )
        return

    try:
        frame = data_lib.read_table(uploaded.getvalue(), uploaded.name)
    except ValueError as exc:
        st.error(str(exc))
        return

    mapping = data_lib.suggest_mapping(frame.columns)
    missing = [f for f in FEATURES if not mapping.get(f)]
    if missing:
        readable = ", ".join(FEATURE_LABELS[f] for f in missing)
        ui.callout(
            f"These required columns were not recognised: <b>{readable}</b>. Rename the "
            f"columns to match the expected schema, or use the mapping on the Dataset page.",
            "warn",
            title="Columns missing",
        )
        return

    features = pd.DataFrame(
        {f: pd.to_numeric(frame[mapping[f]], errors="coerce") for f in FEATURES}
    )
    bundle = experiment.bundles[model_name]
    probabilities = bundle.pipeline.predict_proba(features[FEATURES])[:, 1]

    scored = frame.copy()
    scored["Predicted probability"] = np.round(probabilities, 3)
    scored["Predicted class"] = (probabilities >= 0.5).astype(int)

    positive = int((probabilities >= 0.5).sum())
    ui.kpis(
        [
            {"label": "Rows scored", "value": f"{len(scored):,}"},
            {"label": "Flagged positive", "value": f"{positive:,}", "tone": "signal"},
            {"label": "Mean probability", "value": f"{probabilities.mean() * 100:.1f}%"},
            {"label": "Model", "value": model_name, "tone": "accent"},
        ]
    )

    ui.section("Scored records", "First 50 rows shown; the download holds every row.")
    ui.table(scored.head(50))
    st.download_button(
        "Download scored CSV",
        data=scored.to_csv(index=False).encode("utf-8"),
        file_name="healthscope-scores.csv",
        mime="text/csv",
        type="primary",
    )
