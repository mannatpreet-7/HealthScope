"""Data explorer: distributions, correlations, risk factors and data quality."""

from __future__ import annotations

import streamlit as st

from src import eda, insights, ui
from src.config import FEATURES, FEATURE_LABELS, TARGET
from src.preprocessing import missing_value_report

# Human-readable bins for the "risk factor" view.
RISK_BINS = {
    "Glucose": ([0, 90, 110, 140, 200], ["< 90", "90-109", "110-139", "140+"]),
    "BMI": ([0, 25, 30, 35, 60], ["< 25", "25-29.9", "30-34.9", "35+"]),
    "Age": ([0, 30, 40, 50, 90], ["< 30", "30-39", "40-49", "50+"]),
}


def render(raw_df, clean_df) -> None:
    ui.page_header(
        "Data explorer",
        "Explore distributions, relationships and data quality across the cohort.",
        eyebrow="Exploratory analysis",
    )

    dist_tab, corr_tab, risk_tab, quality_tab = st.tabs(
        ["Distributions", "Correlations", "Risk factors", "Data quality"]
    )

    with dist_tab:
        feature = st.selectbox(
            "Feature",
            FEATURES,
            format_func=lambda c: FEATURE_LABELS[c],
            key="exp-feature",
        )
        c1, c2 = st.columns([1.3, 1], gap="large")
        with c1:
            ui.section(f"{FEATURE_LABELS[feature]} distribution")
            ui.chart(eda.histogram(clean_df, feature, height=330), key="exp-hist")
        with c2:
            ui.section(f"{FEATURE_LABELS[feature]} by outcome")
            ui.chart(eda.box_by_outcome(clean_df, feature, height=330), key="exp-box")
        ui.section("Summary statistics")
        summary = clean_df[FEATURES].describe().T.round(2)
        summary.index = [FEATURE_LABELS.get(i, i) for i in summary.index]
        st.dataframe(summary, width="stretch")

    with corr_tab:
        ui.section("Correlation matrix", "Teal = negative association, rose = positive association.")
        ui.chart(
            eda.correlation_heatmap(clean_df, FEATURES + [TARGET], height=560),
            key="exp-corr",
        )
        ui.section("Strongest associations with the outcome")
        top = insights.top_correlations(clean_df, n=8)
        table = top.to_frame("Correlation with outcome").round(3)
        table.index = [FEATURE_LABELS.get(i, i) for i in table.index]
        st.dataframe(table, width="stretch")

    with risk_tab:
        factor = st.selectbox(
            "Risk factor",
            list(RISK_BINS),
            format_func=lambda c: FEATURE_LABELS[c],
            key="exp-risk",
        )
        bins, labels = RISK_BINS[factor]
        ui.section(
            f"Diabetes rate by {FEATURE_LABELS[factor].lower()}",
            "Dotted line marks the overall cohort rate.",
        )
        ui.chart(eda.rate_by_bin(clean_df, factor, bins, labels, height=360), key="exp-rate")
        st.dataframe(
            insights.prevalence_by_category(clean_df, factor, bins, labels),
            width="stretch",
        )
        ui.section("Group means by outcome")
        means = insights.class_means(clean_df)
        means.index = [FEATURE_LABELS.get(i, i) for i in means.index]
        st.dataframe(means, width="stretch")

    with quality_tab:
        report = missing_value_report(raw_df, clean_df)
        c1, c2 = st.columns([1, 1], gap="large")
        with c1:
            ui.section("Missing values", "Zeros that are physiologically impossible are treated as missing.")
            ui.chart(eda.missing_values_bar(report, height=330), key="exp-missing")
        with c2:
            ui.section("Cleaning report")
            st.dataframe(report, width="stretch", hide_index=True)
        ui.section("Sample of the cleaned data")
        st.dataframe(clean_df.head(12), width="stretch", hide_index=True)
