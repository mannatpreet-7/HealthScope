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
_FILLS = {0: "rgba(37, 99, 235, 0.07)", 1: "rgba(229, 72, 77, 0.06)"}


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


def render(ctx) -> None:
    ui.masthead(
        "Model performance",
        "Two models, six metrics, compared on a held-out test set and with "
        "cross-validation.",
        eyebrow="Modelling",
    )

    experiment = ctx.experiment
    if experiment is None:
        ui.empty(
            "No model available",
            "Training needs an outcome column with two classes. Upload a labelled "
            "cohort, or switch back to the bundled sample.",
            hint="Dataset → upload a CSV with an Outcome column",
        )
        if not ctx.dataset.has_target:
            ui.callout(
                "Scoring still works: the Prediction page uses the bundled model to "
                "score individual patients or an uploaded CSV.",
                "info",
            )
        return

    if not ctx.model_from_dataset:
        ui.callout(
            f"This cohort has no usable outcome column, so these models are trained on "
            f"the bundled sample (<b>{ctx.model_source}</b>).",
            "info",
            title="Model source",
        )

    p = experiment.params
    st.caption(
        f"Stratified split {experiment.n_train} train / {experiment.n_test} test · "
        f"random_state = {p['random_state']} · class_weight = {p['class_weight']} · "
        "preprocessing fitted on training data only."
    )

    ui.callout(
        "<b>Two complementary models.</b> Logistic regression is a transparent linear "
        "baseline whose coefficients show the direction of each effect. The random "
        "forest captures non-linear interactions and gives impurity-based importance. "
        "Because the classes are imbalanced, read recall and F1 alongside accuracy.",
        "info",
    )

    tabs = st.tabs(
        ["Metrics", "Cross-validation", "Confusion matrix", "ROC curves", "Feature importance"]
    )

    with tabs[0]:
        table = metrics_table(experiment, use_cv=False)
        c1, c2 = st.columns([1, 1.25], gap="large")
        with c1:
            ui.section("Test-set metrics")
            ui.table(ui.metric_table(table), hide_index=False)
        with c2:
            ui.section("Metric comparison")
            ui.chart(_metrics_bar(table), key="perf-metrics")
        _best_model_note(table)

    with tabs[1]:
        ui.section(
            "5-fold cross-validation",
            "Preprocessing is refit inside every fold, so these scores are leakage-free.",
        )
        table_cv = metrics_table(experiment, use_cv=True)
        c1, c2 = st.columns([1, 1.25], gap="large")
        with c1:
            ui.table(ui.metric_table(table_cv), hide_index=False)
        with c2:
            ui.chart(_metrics_bar(table_cv), key="perf-cv")
        _best_model_note(table_cv)

    with tabs[2]:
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

    with tabs[3]:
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
                "- It is threshold-independent, so it complements accuracy and F1."
            )
            aucs = {name: b.metrics["ROC-AUC"] for name, b in experiment.bundles.items()}
            ui.table(pd.Series(aucs, name="ROC-AUC").round(3).to_frame(), hide_index=False)

    with tabs[4]:
        model_name = st.selectbox("Model", list(experiment.bundles), key="imp-model")
        bundle = experiment.bundles[model_name]
        ui.section("Global feature importance")
        ui.chart(
            eda.importance_bar(bundle.importance, signed=bundle.importance_signed, height=380),
            key="imp-bar",
        )
        if bundle.importance_signed:
            st.caption(
                "Sign is meaningful: blue features push the prediction toward diabetes, "
                "red features push away from it (log-odds per standard deviation)."
            )
        else:
            st.caption(
                "Impurity-based importance: how much each feature reduces uncertainty "
                "across the forest."
            )
        important = bundle.importance.copy()
        important.index = [FEATURE_LABELS.get(i, i) for i in important.index]
        ui.table(
            important.sort_values(ascending=False, key=abs).round(4).to_frame(
                "Coefficient" if bundle.importance_signed else "Importance"
            ),
            hide_index=False,
        )


def _best_model_note(table: pd.DataFrame) -> None:
    winners = table.idxmax(axis=1).to_dict()
    st.caption(
        f"Highest ROC-AUC: **{winners.get('ROC-AUC')}** · Highest F1-score: "
        f"**{winners.get('F1-score')}** (of {', '.join(table.columns)})."
    )
