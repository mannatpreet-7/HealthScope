"""Data explorer: distributions, correlations, risk factors and data quality."""

from __future__ import annotations

import streamlit as st

from src import dataset as data_lib
from src import eda, insights, ui
from src.config import FEATURES, FEATURE_LABELS, TARGET
from src.preprocessing import missing_value_report

# Human-readable bins for the "risk factor" view.
RISK_BINS = {
    "Glucose": ([0, 90, 110, 140, 200], ["< 90", "90-109", "110-139", "140+"]),
    "BMI": ([0, 25, 30, 35, 60], ["< 25", "25-29.9", "30-34.9", "35+"]),
    "Age": ([0, 30, 40, 50, 90], ["< 30", "30-39", "40-49", "50+"]),
}


def render(ctx) -> None:
    dataset = ctx.dataset
    clean = dataset.clean
    has_target = dataset.has_target

    ui.masthead(
        "Data explorer",
        "Distributions, relationships and completeness across the active cohort.",
        eyebrow="Analyse",
    )

    names = ["Distributions", "Correlations"]
    if has_target:
        names.append("Risk factors")
    names.append("Data quality")
    tabs = st.tabs(names)
    cursor = iter(tabs)

    _distributions(next(cursor), clean, has_target)
    _correlations(next(cursor), clean, has_target)
    if has_target:
        _risk_factors(next(cursor), clean)
    _quality(next(cursor), dataset)


def _distributions(tab, clean, has_target: bool) -> None:
    with tab:
        feature = st.selectbox(
            "Feature",
            FEATURES,
            format_func=lambda c: FEATURE_LABELS[c],
            key="exp-feature",
        )
        if has_target:
            c1, c2 = st.columns([1.3, 1], gap="large")
            with c1:
                ui.section(f"{FEATURE_LABELS[feature]} distribution")
                ui.chart(eda.histogram(clean, feature, height=330), key="exp-hist")
            with c2:
                ui.section(f"{FEATURE_LABELS[feature]} by outcome")
                ui.chart(eda.box_by_outcome(clean, feature, height=330), key="exp-box")
        else:
            ui.section(f"{FEATURE_LABELS[feature]} distribution")
            ui.chart(
                eda.histogram(clean, feature, by_outcome=False, height=360), key="exp-hist"
            )

        ui.section("Summary statistics")
        summary = clean[FEATURES].describe().T.round(2)
        summary.index = [FEATURE_LABELS.get(i, i) for i in summary.index]
        ui.table(summary, hide_index=False)


def _correlations(tab, clean, has_target: bool) -> None:
    with tab:
        columns = FEATURES + ([TARGET] if has_target else [])
        ui.section("Correlation matrix", "Blue = negative association, red = positive.")
        ui.chart(eda.correlation_heatmap(clean, columns, height=560), key="exp-corr")

        if has_target:
            ui.section("Strongest associations with the outcome")
            top = insights.top_correlations(clean, n=8)
            table = top.to_frame("Correlation with outcome").round(3)
            table.index = [FEATURE_LABELS.get(i, i) for i in table.index]
            ui.table(table, hide_index=False)
        else:
            ui.note(
                "Add an outcome column to unlock outcome correlations and risk-factor analysis."
            )


def _risk_factors(tab, clean) -> None:
    with tab:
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
        ui.chart(eda.rate_by_bin(clean, factor, bins, labels, height=360), key="exp-rate")
        ui.table(insights.prevalence_by_category(clean, factor, bins, labels), hide_index=False)

        ui.section("Group means by outcome")
        means = insights.class_means(clean)
        means.index = [FEATURE_LABELS.get(i, i) for i in means.index]
        ui.table(means, hide_index=False)


def _quality(tab, dataset) -> None:
    with tab:
        report = missing_value_report(dataset.raw, dataset.clean)
        c1, c2 = st.columns(2, gap="large")
        with c1:
            ui.section("Missing values", "Impossible zeros are treated as missing.")
            ui.chart(eda.missing_values_bar(report, height=330), key="exp-missing")
        with c2:
            ui.section("Cleaning report")
            ui.table(report)

        if not dataset.is_builtin:
            ui.section("Uploaded field profile", "Completeness of each measurement.")
            ui.table(data_lib.profile(dataset.raw))

        ui.section("Sample of the cleaned data")
        ui.table(dataset.clean.head(12))
