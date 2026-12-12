"""Overview / landing page."""

from __future__ import annotations

import streamlit as st

from src import eda, insights, ui
from src.config import APP_NAME, DISCLAIMER
from src.modeling import Experiment


def render(clean_df, experiment: Experiment) -> None:
    stats = insights.summary_statistics(clean_df)
    best = max(experiment.bundles.values(), key=lambda b: b.metrics["ROC-AUC"])

    ui.hero(
        "Diabetes risk, explained.",
        "Explore risk factors, compare predictive models, and estimate individual "
        "risk from routine clinical measurements.",
        eyebrow="Healthcare analytics",
        chips=[
            f"{stats['n_patients']:,} patients",
            f"{stats['n_features']} clinical features",
            f"{stats['prevalence'] * 100:.0f}% positive",
            "2 models compared",
        ],
    )

    cols = st.columns(4, gap="medium")
    with cols[0]:
        ui.stat("Patients analysed", f"{stats['n_patients']:,}")
    with cols[1]:
        ui.stat("Diabetes prevalence", f"{stats['prevalence'] * 100:.1f}%")
    with cols[2]:
        ui.stat("Mean glucose (mg/dL)", f"{stats['mean_glucose']:.0f}")
    with cols[3]:
        ui.stat(
            "Best ROC-AUC",
            f"{best.metrics['ROC-AUC']:.3f}",
            help_text=f"{best.name} on the held-out test set",
        )

    left, right = st.columns([1, 1.5], gap="large")
    with left:
        ui.section("Cohort balance", "Share of patients in each class.")
        ui.chart(eda.prevalence_donut(clean_df, height=300), key="ov-donut")
    with right:
        ui.section("Glucose distribution", "Overlaid by diabetes outcome.")
        ui.chart(eda.histogram(clean_df, "Glucose", height=300), key="ov-glucose")

    ui.section("How the analysis works", "From raw records to a risk estimate.")
    steps = st.columns(4, gap="medium")
    cards = [
        ("Clean", "Physically impossible zero readings are treated as missing; duplicates removed."),
        ("Explore", "Distributions, correlations and glucose/BMI bands surface the signal."),
        ("Model", "Logistic regression and a random forest are trained and compared fairly."),
        ("Predict", "Enter patient measurements to get a probability with context."),
    ]
    for col, (title, body), index in zip(steps, cards, range(1, 5)):
        with col:
            ui.step_card(title, body, index)

    ui.section("Key insights")
    for item in insights.narrative_insights(clean_df):
        st.markdown(f"- {item}")

    ui.disclaimer_box(DISCLAIMER)