"""Exploratory data analysis figures (Plotly).

Each helper returns a fully styled ``go.Figure`` so the views can stay thin and
purely concerned with layout.
"""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from src.config import FEATURE_LABELS, TARGET
from src.theme import (
    ACCENT,
    CLASS_COLORS,
    CLASS_NAMES,
    CORR_SCALE,
    DANGER,
    DISPLAY_FONT,
    GRID,
    INK,
    MUTED,
    PRIMARY,
    style_fig,
)


def _label(column: str) -> str:
    return FEATURE_LABELS.get(column, column)


# --- Target overview -------------------------------------------------------
def prevalence_donut(df: pd.DataFrame, height: int = 300) -> go.Figure:
    counts = df[TARGET].value_counts().sort_index()
    total = int(counts.sum())
    labels = [
        f"{CLASS_NAMES.get(int(i), str(i))}  ·  {int(v):,}"
        for i, v in zip(counts.index, counts.values)
    ]
    colors = [CLASS_COLORS.get(int(i), PRIMARY) for i in counts.index]
    fig = go.Figure(
        go.Pie(
            labels=labels,
            values=counts.values,
            hole=0.66,
            marker=dict(colors=colors, line=dict(color="#FFFFFF", width=3)),
            textinfo="none",
            sort=False,
            hovertemplate="%{label}<br>%{percent}<extra></extra>",
        )
    )
    fig.add_annotation(
        text=(
            f"<b>{total:,}</b><br>"
            f"<span style='font-size:10px;color:{MUTED};letter-spacing:.1em'>PATIENTS</span>"
        ),
        showarrow=False,
        font=dict(family=DISPLAY_FONT, size=24, color=INK),
    )
    return style_fig(
        fig,
        height=height,
        legend_orientation="h",
        legend_y=-0.06,
        margins=dict(l=8, r=8, t=4, b=8),
    )


def histogram(
    df: pd.DataFrame,
    column: str,
    *,
    by_outcome: bool = True,
    bins: int = 30,
    height: int = 360,
) -> go.Figure:
    fig = go.Figure()
    if by_outcome:
        for cls in sorted(df[TARGET].dropna().unique()):
            subset = df.loc[df[TARGET] == cls, column].dropna()
            fig.add_trace(
                go.Histogram(
                    x=subset,
                    name=CLASS_NAMES.get(int(cls), str(cls)),
                    marker_color=CLASS_COLORS.get(int(cls), PRIMARY),
                    opacity=0.72,
                    nbinsx=bins,
                    hovertemplate="%{x}<br>count %{y}<extra></extra>",
                )
            )
        fig.update_layout(barmode="overlay")
    else:
        fig.add_trace(
            go.Histogram(
                x=df[column].dropna(),
                nbinsx=bins,
                marker_color=PRIMARY,
                opacity=0.85,
                hovertemplate="%{x}<br>count %{y}<extra></extra>",
            )
        )
    fig.update_layout(
        xaxis_title=_label(column),
        yaxis_title="Patients",
        bargap=0.04,
    )
    return style_fig(
        fig,
        height=height,
        show_legend=by_outcome,
        legend_orientation="h",
        legend_y=1.0,
        margins=dict(l=8, r=8, t=52 if by_outcome else 16, b=8),
    )


def box_by_outcome(df: pd.DataFrame, column: str, *, height: int = 340) -> go.Figure:
    fig = go.Figure()
    for cls in sorted(df[TARGET].dropna().unique()):
        subset = df.loc[df[TARGET] == cls, column].dropna()
        fig.add_trace(
            go.Box(
                y=subset,
                name=CLASS_NAMES.get(int(cls), str(cls)),
                marker_color=CLASS_COLORS.get(int(cls), PRIMARY),
                line_color=CLASS_COLORS.get(int(cls), PRIMARY),
                fillcolor="rgba(15,118,110,0.12)"
                if int(cls) == 0
                else "rgba(225,29,72,0.12)",
                boxpoints="outliers",
                marker=dict(size=4, opacity=0.6),
                hovertemplate="%{y}<extra></extra>",
            )
        )
    fig.update_layout(yaxis_title=_label(column), showlegend=False)
    return style_fig(fig, height=height, show_legend=False)


def correlation_heatmap(
    df: pd.DataFrame,
    columns: Optional[Sequence[str]] = None,
    *,
    height: int = 520,
) -> go.Figure:
    columns = list(columns or (list(df.select_dtypes("number").columns)))
    corr = df[columns].corr(numeric_only=True)
    text = np.round(corr.values, 2)
    fig = go.Figure(
        go.Heatmap(
            z=corr.values,
            x=[_label(c) for c in corr.columns],
            y=[_label(c) for c in corr.index],
            zmin=-1,
            zmax=1,
            colorscale=CORR_SCALE,
            text=text,
            texttemplate="%{text}",
            textfont=dict(size=10),
            colorbar=dict(thickness=14, outlinewidth=0, title=dict(text="r", side="right")),
            hovertemplate="%{y} vs %{x}<br>r = %{z:.2f}<extra></extra>",
        )
    )
    fig.update_xaxes(tickangle=-35)
    fig.update_yaxes(autorange="reversed")
    return style_fig(fig, height=height, show_legend=False, margins=dict(l=8, r=8, t=16, b=8))


def scatter_outcome(
    df: pd.DataFrame,
    x: str,
    y: str,
    *,
    height: int = 420,
) -> go.Figure:
    fig = go.Figure()
    for cls in sorted(df[TARGET].dropna().unique()):
        subset = df[df[TARGET] == cls]
        fig.add_trace(
            go.Scatter(
                x=subset[x],
                y=subset[y],
                mode="markers",
                name=CLASS_NAMES.get(int(cls), str(cls)),
                marker=dict(
                    color=CLASS_COLORS.get(int(cls), PRIMARY),
                    size=8,
                    opacity=0.65,
                    line=dict(width=0),
                ),
                hovertemplate=f"{_label(x)} %{{x}}<br>{_label(y)} %{{y}}<extra></extra>",
            )
        )
    fig.update_layout(xaxis_title=_label(x), yaxis_title=_label(y))
    return style_fig(
        fig,
        height=height,
        legend_orientation="h",
        legend_y=1.0,
        margins=dict(l=8, r=8, t=52, b=8),
    )


def rate_by_bin(
    df: pd.DataFrame,
    column: str,
    bins: Sequence[float],
    labels: Sequence[str],
    *,
    height: int = 360,
) -> go.Figure:
    subset = df[[column, TARGET]].dropna()
    groups = pd.cut(subset[column], bins=list(bins), labels=list(labels), include_lowest=True)
    grouped = subset.groupby(groups, observed=True)[TARGET].agg(["mean", "count"])
    means = (grouped["mean"] * 100).round(1)
    fig = go.Figure(
        go.Bar(
            x=[str(i) for i in grouped.index],
            y=means.values,
            marker_color=PRIMARY,
            customdata=grouped["count"].values,
            text=[f"{v:.0f}%" for v in means.values],
            textposition="outside",
            cliponaxis=False,
            hovertemplate="%{x}<br>diabetes rate %{y:.1f}%<br>%{customdata} patients<extra></extra>",
        )
    )
    overall = subset[TARGET].mean() * 100
    fig.add_hline(
        y=overall,
        line_dash="dot",
        line_color=MUTED,
        annotation_text=f"overall {overall:.0f}%",
        annotation_position="top right",
        annotation_font=dict(size=11, color=MUTED),
    )
    fig.update_layout(xaxis_title=_label(column), yaxis_title="Diabetes rate (%)", yaxis_range=[0, 100])
    return style_fig(fig, height=height, show_legend=False, margins=dict(l=8, r=8, t=40, b=8))


def missing_values_bar(report: pd.DataFrame, *, height: int = 340) -> go.Figure:
    data = report.sort_values("Missing (%)", ascending=True)
    fig = go.Figure(
        go.Bar(
            x=data["Missing (%)"],
            y=[_label(f) for f in data["Feature"]],
            orientation="h",
            marker_color=[
                DANGER if v >= 25 else (PRIMARY if v >= 5 else ACCENT) for v in data["Missing (%)"]
            ],
            text=[f"{v:.1f}%" for v in data["Missing (%)"]],
            textposition="outside",
            cliponaxis=False,
            customdata=data["Total missing"],
            hovertemplate="%{y}<br>%{x:.1f}% missing<br>%{customdata} values<extra></extra>",
        )
    )
    fig.update_layout(xaxis_title="Share of records missing (%)", xaxis_range=[0, 70])
    return style_fig(fig, height=height, show_legend=False, margins=dict(l=8, r=8, t=16, b=8))


def confusion_figure(
    cm: np.ndarray,
    *,
    labels: Sequence[str] = ("No diabetes", "Diabetes"),
    title: Optional[str] = None,
    height: int = 300,
) -> go.Figure:
    text = [[f"{int(v)}" for v in row] for row in cm]
    fig = go.Figure(
        go.Heatmap(
            z=cm,
            x=list(labels),
            y=list(labels),
            colorscale=[[0.0, "#F0FDFA"], [1.0, "#5EEAD4"]],
            showscale=False,
            text=text,
            texttemplate="%{text}",
            textfont=dict(size=20, color=INK),
            hovertemplate="Actual %{y}<br>Predicted %{x}<br>%{z} patients<extra></extra>",
        )
    )
    fig.update_layout(title=title)
    fig.update_xaxes(title="Predicted", side="bottom")
    fig.update_yaxes(title="Actual", autorange="reversed")
    return style_fig(fig, height=height, show_legend=False, margins=dict(l=8, r=8, t=48, b=8))


def importance_bar(
    importance: pd.Series,
    *,
    signed: bool = False,
    height: int = 380,
    title: Optional[str] = None,
) -> go.Figure:
    data = importance.copy()
    data.index = [_label(i) for i in data.index]
    if signed:
        data = data.reindex(data.abs().sort_values(ascending=True).index)
        colors = [PRIMARY if v >= 0 else DANGER for v in data.values]
        x_title = "Effect on log-odds (standardised)"
    else:
        data = data.sort_values(ascending=True)
        colors = [PRIMARY] * len(data)
        x_title = "Importance"
    fig = go.Figure(
        go.Bar(
            x=data.values,
            y=data.index,
            orientation="h",
            marker_color=colors,
            text=[f"{v:.2f}" for v in data.values],
            textposition="outside",
            cliponaxis=False,
            textfont=dict(size=11, color=MUTED),
            hovertemplate="%{y}<br>%{x:.3f}<extra></extra>",
        )
    )
    values = data.values
    span = max(float(abs(values).max()), 1e-6)
    if signed:
        fig.add_vline(x=0, line_color=GRID)
        fig.update_xaxes(range=[min(0.0, float(values.min())) - 0.12 * span,
                                max(0.0, float(values.max())) + 0.22 * span])
    else:
        fig.update_xaxes(range=[0, float(values.max()) * 1.22])
    fig.update_layout(xaxis_title=x_title, title=title)
    return style_fig(fig, height=height, show_legend=False, margins=dict(l=8, r=8, t=16, b=8))
