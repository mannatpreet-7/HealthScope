"""Overview / landing page."""

from __future__ import annotations

import streamlit as st

from src import eda, insights, ui
from src.config import DISCLAIMER

STEPS = [
    ("Clean", "Physically impossible zero readings become missing; duplicates are removed."),
    ("Explore", "Distributions, correlations and glucose / BMI bands surface the signal."),
    ("Model", "Logistic regression and a random forest are trained and compared fairly."),
    ("Score", "Enter measurements, or upload a CSV, to get a probability with context."),
]


def render(ctx) -> None:
    dataset = ctx.dataset
    ui.masthead(
        "Cohort overview",
        "A measured view of the active cohort, its class balance and the current "
        "model result.",
        eyebrow="Analyse",
    )

    if not dataset.has_target:
        _render_feature_only(ctx)
        return

    stats = insights.summary_statistics(dataset.clean)

    items = [
        {"label": "Patients", "value": f"{stats['n_patients']:,}"},
        {
            "label": "Prevalence",
            "value": f"{stats['prevalence'] * 100:.1f}%",
            "help": f"{stats['n_diabetes']:,} positive records",
        },
        {"label": "Mean glucose", "value": f"{stats['mean_glucose']:.0f}", "help": "mg/dL"},
    ]
    if ctx.experiment is not None:
        best = max(ctx.experiment.bundles.values(), key=lambda b: b.metrics["ROC-AUC"])
        items.append(
            {
                "label": "Best ROC-AUC",
                "value": f"{best.metrics['ROC-AUC']:.3f}",
                "help": f"{best.name} · held-out test",
                "tone": "accent",
            }
        )
    else:
        items.append({"label": "Clinical features", "value": f"{stats['n_features']}"})
    ui.kpis(items)

    left, right = st.columns([1, 1.5], gap="large")
    with left:
        ui.section("Cohort balance", "Share of patients in each class.")
        ui.chart(eda.prevalence_donut(dataset.clean, height=300), key="ov-donut")
    with right:
        ui.section("Glucose distribution", "Overlaid by diabetes outcome.")
        ui.chart(eda.histogram(dataset.clean, "Glucose", height=300), key="ov-glucose")

    ui.section("How the analysis works", "From raw records to a risk estimate.")
    ui.steps(STEPS)

    ui.section("Key insights", "Read from the active cohort.")
    for item in insights.narrative_insights(dataset.clean):
        st.markdown(f"- {item}")

    ui.disclaimer_box(DISCLAIMER)


def _render_feature_only(ctx) -> None:
    dataset = ctx.dataset
    stats = insights.cohort_summary(dataset.clean)

    ui.kpis(
        [
            {"label": "Records", "value": f"{stats['n_patients']:,}"},
            {"label": "Measurements", "value": f"{stats['n_features']}"},
            {"label": "Mean glucose", "value": f"{stats['mean_glucose']:.0f}", "help": "mg/dL"},
            {"label": "Mean BMI", "value": f"{stats['mean_bmi']:.1f}", "help": "kg/m²"},
        ]
    )

    ui.callout(
        "This cohort has no outcome column, so class balance and model metrics are "
        "not available. Exploration and patient scoring still work, and scoring falls "
        "back to the bundled model.",
        "warn",
        title="No outcome column",
    )

    c1, c2 = st.columns(2, gap="large")
    with c1:
        ui.section("Glucose", "Distribution across the cohort.")
        ui.chart(eda.histogram(dataset.clean, "Glucose", by_outcome=False, height=300), key="ov-g")
    with c2:
        ui.section("BMI", "Distribution across the cohort.")
        ui.chart(eda.histogram(dataset.clean, "BMI", by_outcome=False, height=300), key="ov-b")

    ui.section("What the data shows")
    for item in insights.feature_insights(dataset.clean):
        st.markdown(f"- {item}")

    ui.disclaimer_box(DISCLAIMER)
