"""About page: brief overview, dataset source, limitations and disclaimer."""

from __future__ import annotations

import streamlit as st

from src import ui
from src.config import DATASET_NAME, DATASET_SOURCE, DISCLAIMER


def render() -> None:
    ui.page_header(
        "About HealthScope",
        "A healthcare analytics workspace for exploring diabetes risk factors and "
        "estimating individual risk from routine clinical measurements.",
        eyebrow="About",
    )

    ui.section("Overview")
    st.markdown(
        "HealthScope brings exploratory analysis, transparent risk modelling and "
        "patient-level prediction into a single workspace. It is built on a public "
        "research dataset and is intended for analysis and informational use — not "
        "for clinical decision-making."
    )

    ui.section("Dataset")
    st.markdown(
        f"**{DATASET_NAME}** · {DATASET_SOURCE}\n\n"
        "768 patient records with eight routine clinical measurements — glucose, "
        "blood pressure, BMI, insulin, age and related factors — and a binary "
        "diabetes outcome. A small number of records encode missing measurements, "
        "which are handled during preprocessing."
    )

    ui.section("Limitations")
    st.markdown(
        "- The cohort is small and drawn from a specific historical population, so "
        "results may not generalise to other groups.\n"
        "- Several measurements, notably insulin and skin thickness, are frequently "
        "unrecorded, which adds uncertainty.\n"
        "- Predictions are statistical estimates and have not been validated for "
        "clinical decision-making."
    )

    ui.disclaimer_box(DISCLAIMER)
    st.caption(
        "Methodology, evaluation details and setup are documented in the project README."
    )