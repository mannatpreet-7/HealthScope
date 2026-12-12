"""Model performance: metrics, cross-validation, confusion matrices, ROC, importance."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src import eda, ui
from src.config import FEATURE_LABELS
from src.modeling import Experiment, metrics_table
from src.theme import DANGER, GRID, MUTED, PRIMARY, style_fig

_MODEL_COLORS = {0: PRIMARY, 1: DANGER}
_FILLS = {0: "rgba(15, 118, 110, 0.08)", 1: "rgba(225, 29, 72, 0.07)"}


def _metrics_bar(table: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    for i, model in enumerate(table.columns):
        fig.add_trace(
            go.Bar(
                name=model,
                y=list(table.index),
                x=list(table[model]),
                orientation="h",
                marker_color=_MODEL_COLORS[i % 2],
                text=[f"{v:.3f}" for v in table[model]],
                textposition="outside",
                cliponaxis=False,
                textfont=dict(size=11, color=MUTED),
                hovertemplate="%{y}<br>%{x:.3f}<extra>" + model + "</extra>",
            )
        )
    fig.update_layout(
        barmode="group",
        xaxis=dict(range=[0, 1.2], title="Score"),
        yaxis=dict(autorange="reversed"),
    )
    return style_fig(
        fig,
        height=430,
        legend_orientation="h",
        legend_y=1.0,
        margins=dict(l=8, r=8, t=52, b=8),
    )


def _roc_figure(experiment: Experiment) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            line=dict(color=GRID, dash="dash"),
            name="Chance",
            hoverinfo="skip",
        )
    )
    for i, (name, bundle) in enumerate(experiment.bundles.items()):
        fig.add_trace(
            go.Scatter(
                x=bundle.roc["fpr"],
                y=bundle.roc["tpr"],
                mode="lines",
                name=f"{name} (AUC {bundle.metrics['ROC-AUC']:.3f})",
                line=dict(color=_MODEL_COLORS[i % 2], width=2.5),
                fill="tozeroy",
                fillcolor=_FILLS[i % 2],
                hovertemplate="FPR %{x:.2f}<br>TPR %{y:.2f}<extra>" + name + "</extra>",
            )
        )
    fig.update_layout(
        xaxis=dict(title="False positive rate", range=[0, 1]),
        yaxis=dict(title="True positive rate", range=[0, 1.02]),
    )
    return style_fig(
        fig,
        height=430,
        legend_orientation="h",
        legend_y=1.0,
        margins=dict(l=8, r=8, t=52, b=8),
    )


def render(experiment: Experiment) -> None:
    ui.page_header(
        "Model performance",
        "Two models, six metrics, compared on a held-out test set and with cross-validation.",
        eyebrow="Model evaluation",
    )
    p = experiment.params
    st.caption(
        f"Stratified split {experiment.n_train} train / {experiment.n_test} test · "
        f"random_state = {p['random_state']} · class_weight = {p['class_weight']} · "
        "preprocessing fitted on training data only."
    )

    ui.note(
        "<b>Two complementary models.</b> Logistic regression is a transparent linear "
        "baseline whose coefficients show the direction of each effect. The random forest "
        "captures non-linear interactions and provides impurity-based feature importance. "
        "Because the classes are imbalanced, read recall and F1 alongside accuracy."
    )

    tab_metrics, tab_cv, tab_cm, tab_roc, tab_imp = st.tabs(
        ["Metrics", "Cross-validation", "Confusion matrix", "ROC curves", "Feature importance"]
    )

    with tab_metrics:
        table = metrics_table(experiment, use_cv=False)
        c1, c2 = st.columns([1, 1.25], gap="large")
        with c1:
            ui.section("Test-set metrics")
            st.dataframe(_formatted(table), width="stretch")
        with c2:
            ui.section("Metric comparison")
            ui.chart(_metrics_bar(table), key="perf-metrics")
        _best_model_note(table)

    with tab_cv:
        ui.section(
            "5-fold cross-validation",
            "Preprocessing is refit inside every fold, so these scores are leakage-free.",
        )
        table_cv = metrics_table(experiment, use_cv=True)
        c1, c2 = st.columns([1, 1.25], gap="large")
        with c1:
            st.dataframe(_formatted(table_cv), width="stretch")
        with c2:
            ui.chart(_metrics_bar(table_cv), key="perf-cv")
        _best_model_note(table_cv)

    with tab_cm:
        cols = st.columns(2, gap="large")
        for col, (name, bundle) in zip(cols, experiment.bundles.items()):
            with col:
                ui.section(name)
                ui.chart(eda.confusion_figure(bundle.confusion, height=300), key=f"cm-{name}")
                tn, fp, fn, tp = bundle.confusion.ravel()
                st.caption(
                    f"True positives {tp} · False negatives {fn} · "
                    f"False positives {fp} · True negatives {tn}"
                )
        st.caption(
            "In a screening context a false negative (a missed case) is usually the more "
            "costly error, which is why recall matters alongside accuracy."
        )

    with tab_roc:
        ui.section("ROC curves", "The closer to the top-left corner, the better the separation.")
        c1, c2 = st.columns([1.3, 1], gap="large")
        with c1:
            ui.chart(_roc_figure(experiment), key="perf-roc")
        with c2:
            st.markdown(
                "**How to read this**\n\n"
                "- The diagonal is random guessing (AUC = 0.50).\n"
                "- ROC-AUC is the probability that the model ranks a random positive case "
                "above a random negative case.\n"
                "- It is threshold-independent, so it complements accuracy/F1."
            )
            aucs = {name: b.metrics["ROC-AUC"] for name, b in experiment.bundles.items()}
            st.dataframe(
                pd.Series(aucs, name="ROC-AUC").round(3).to_frame(),
                width="stretch",
            )

    with tab_imp:
        model_name = st.selectbox("Model", list(experiment.bundles), key="imp-model")
        bundle = experiment.bundles[model_name]
        ui.section("Global feature importance")
        ui.chart(
            eda.importance_bar(bundle.importance, signed=bundle.importance_signed, height=380),
            key="imp-bar",
        )
        if bundle.importance_signed:
            st.caption(
                "Sign is meaningful: teal features push the prediction toward diabetes, "
                "rose features push away from it (log-odds per standard deviation)."
            )
        else:
            st.caption(
                "Impurity-based importance: how much each feature reduces uncertainty "
                "across the forest."
            )
        important = bundle.importance.copy()
        important.index = [FEATURE_LABELS.get(i, i) for i in important.index]
        st.dataframe(
            important.sort_values(ascending=False, key=abs).round(4).to_frame(
                "Coefficient" if bundle.importance_signed else "Importance"
            ),
            width="stretch",
        )


def _formatted(table: pd.DataFrame):
    """Render metric tables with a consistent three-decimal format."""
    return table.style.format("{:.3f}")


def _best_model_note(table: pd.DataFrame) -> None:
    # rows are metrics, columns are models -> pick the best model per metric
    winners = table.idxmax(axis=1).to_dict()
    roc_winner = winners.get("ROC-AUC")
    f1_winner = winners.get("F1-score")
    st.caption(
        f"Highest ROC-AUC: **{roc_winner}** · Highest F1-score: **{f1_winner}** "
        f"(of {', '.join(table.columns)})."
    )
