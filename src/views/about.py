"""About page: overview, methodology, dataset source, limitations and disclaimer."""

from __future__ import annotations

import streamlit as st

from src import ui
from src.config import DATASET_NAME, DATASET_SOURCE, DISCLAIMER


def render(ctx) -> None:
    ui.masthead(
        "About HealthScope",
        "Methodology, data provenance and the limits of what this tool can say.",
        eyebrow="Reference",
    )

    ui.section("Overview")
    st.markdown(
        "HealthScope brings exploratory analysis, transparent risk modelling and "
        "patient-level prediction into a single workspace. It runs on a public research "
        "dataset by default, and on your own CSV when you upload one — for analysis and "
        "informational use, not clinical decision-making."
    )

    ui.section("Models")
    st.markdown(
        "- **Logistic regression** — an interpretable linear baseline. Coefficients are "
        "signed, so the app shows which measurements push a prediction toward diabetes "
        "and which push away.\n"
        "- **Random forest** — captures non-linear interactions and provides "
        "impurity-based feature importances.\n"
        "- Metrics are reported on a held-out test split and with 5-fold stratified "
        "cross-validation. Recall and F1 are read alongside accuracy because the classes "
        "are imbalanced."
    )

    ui.section("Cleaning & leakage prevention")
    st.markdown(
        "- **Domain cleaning.** A recorded value of `0` for glucose, blood pressure, skin "
        "thickness, insulin or BMI is physiologically impossible and is treated as "
        "**missing**. Duplicate rows are dropped.\n"
        "- **Statistics are fit on training data only.** Median imputation and "
        "standardisation live inside an sklearn `Pipeline`, so their parameters come from "
        "the training fold and are reused on test data — never the reverse.\n"
        "- **Cross-validation refits the whole pipeline** on each fold, and no "
        "target-derived features are used."
    )

    ui.section("Dataset")
    st.markdown(
        f"**{DATASET_NAME}** · {DATASET_SOURCE}\n\n"
        "768 patient records with eight routine clinical measurements — glucose, blood "
        "pressure, BMI, insulin, age and related factors — and a binary diabetes outcome. "
        "A small number of records encode missing measurements, which are handled during "
        "preprocessing. Uploaded cohorts are treated identically: the same cleaning and "
        "leak-free pipeline is applied."
    )

    ui.section("Limitations")
    st.markdown(
        "- The bundled cohort is small and drawn from a specific historical population, so "
        "results may not generalise to other groups.\n"
        "- Several measurements — notably insulin and skin thickness — are frequently "
        "unrecorded, which adds uncertainty.\n"
        "- Predictions are statistical estimates and have not been validated for clinical "
        "decision-making."
    )

    ui.disclaimer_box(DISCLAIMER)
    st.caption("Methodology, evaluation details and setup are documented in the project README.")
