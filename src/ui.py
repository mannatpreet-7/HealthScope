"""Reusable Streamlit building blocks shared by the views.

Everything here renders flat, research-style HTML so the visual language stays
consistent: hairline borders, a mono/uppercase label scale and a single accent.
"""

from __future__ import annotations

from html import escape
from typing import Optional, Sequence

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

PLOTLY_CONFIG = {
    "displaylogo": False,
    "scrollZoom": False,
    "modeBarButtonsToRemove": ["lasso2d", "select2d", "autoScale2d"],
}

_TONES = {
    "neutral": "hs-chip--neutral",
    "accent": "hs-chip--accent",
    "signal": "hs-chip--signal",
    "warn": "hs-chip--warn",
    "good": "hs-chip--good",
}


def chip(text: str, tone: str = "neutral") -> str:
    """Return an inline chip as an HTML string (useful inside other markup)."""
    cls = _TONES.get(tone, _TONES["neutral"])
    return f'<span class="hs-chip {cls}">{escape(str(text))}</span>'


def chip_row(items: Sequence[tuple[str, str]]) -> None:
    """Render a row of chips. ``items`` is a sequence of ``(text, tone)``."""
    html = "".join(chip(text, tone) for text, tone in items)
    st.markdown(f'<div class="hs-chip-row">{html}</div>', unsafe_allow_html=True)


def topbar(crumb: str, meta: Optional[Sequence[tuple[str, str]]] = None) -> None:
    """Slim status strip: workspace breadcrumb on the left, dataset chips right."""
    left = (
        '<div class="hs-topbar-left">'
        f'<span class="hs-crumb hs-crumb--brand">HealthScope</span>'
        '<span class="hs-crumb-sep">/</span>'
        f'<span class="hs-crumb">{escape(crumb)}</span>'
        "</div>"
    )
    right = ""
    if meta:
        right = '<div class="hs-topbar-right">' + "".join(
            chip(text, tone) for text, tone in meta
        ) + "</div>"
    st.markdown(f'<div class="hs-topbar">{left}{right}</div>', unsafe_allow_html=True)


def masthead(
    title: str,
    description: Optional[str] = None,
    eyebrow: Optional[str] = None,
    meta: Optional[Sequence[tuple[str, str]]] = None,
) -> None:
    """Page title block: optional eyebrow, title, lede paragraph and chip row."""
    html = '<div class="hs-masthead">'
    if eyebrow:
        html += f'<div class="hs-eyebrow">{escape(eyebrow)}</div>'
    html += f'<h1 class="hs-title">{escape(title)}</h1>'
    if description:
        html += f'<p class="hs-lede">{escape(description)}</p>'
    if meta:
        html += '<div class="hs-meta">' + "".join(
            chip(text, tone) for text, tone in meta
        ) + "</div>"
    html += "</div>"
    st.markdown(html, unsafe_allow_html=True)


def section(title: str, subtitle: Optional[str] = None, meta: Optional[str] = None) -> None:
    """Section heading with a hairline rule and an optional right-aligned note."""
    right = f'<span class="hs-section-meta">{escape(meta)}</span>' if meta else ""
    html = (
        '<div class="hs-section">'
        f'<div class="hs-section-head"><h3 class="hs-section-title">{escape(title)}</h3>{right}</div>'
    )
    if subtitle:
        html += f'<p class="hs-section-sub">{escape(subtitle)}</p>'
    html += "</div>"
    st.markdown(html, unsafe_allow_html=True)


def kpi(
    label: str,
    value: str,
    help_text: Optional[str] = None,
    tone: str = "neutral",
    **kwargs,
) -> None:
    """A single flat KPI card (use inside ``st.columns``)."""
    help_text = help_text or kwargs.get("help")
    tone_cls = "" if tone == "neutral" else f" hs-kpi--{tone}"
    html = (
        f'<div class="hs-kpi{tone_cls}">'
        f'<div class="hs-kpi-label">{escape(label)}</div>'
        f'<div class="hs-kpi-value">{escape(str(value))}</div>'
    )
    if help_text:
        html += f'<div class="hs-kpi-help">{escape(help_text)}</div>'
    html += "</div>"
    st.markdown(html, unsafe_allow_html=True)


def kpis(items: Sequence[dict], columns: Optional[int] = None) -> None:
    """Render KPI cards across a row. Each item is ``{label, value, help?, tone?}``."""
    if not items:
        return
    n = columns or min(len(items), 4)
    cols = st.columns(n, gap="medium")
    for i, item in enumerate(items):
        with cols[i % n]:
            kpi(**item)


def callout(text: str, tone: str = "info", title: Optional[str] = None) -> None:
    """A bordered callout. ``tone`` is one of info / warn / signal / success."""
    head = f'<div class="hs-callout-title">{escape(title)}</div>' if title else ""
    st.markdown(
        f'<div class="hs-callout hs-callout--{tone}">{head}<div>{text}</div></div>',
        unsafe_allow_html=True,
    )


def note(text: str) -> None:
    """Informational callout (HTML allowed in ``text``)."""
    callout(text, "info")


def empty(title: str, body: str, hint: Optional[str] = None) -> None:
    hint_html = f'<div class="hs-empty-hint">{escape(hint)}</div>' if hint else ""
    st.markdown(
        '<div class="hs-empty">'
        '<div class="hs-empty-mark" aria-hidden="true"></div>'
        f'<div class="hs-empty-title">{escape(title)}</div>'
        f'<div class="hs-empty-body">{body}</div>'
        f"{hint_html}</div>",
        unsafe_allow_html=True,
    )


def steps(items: Sequence[tuple[str, str]], columns: int = 4) -> None:
    """Render a numbered, flat step grid. ``items`` is ``(title, body)`` pairs."""
    cols = st.columns(columns, gap="medium")
    for index, (title, body) in enumerate(items, start=1):
        with cols[(index - 1) % columns]:
            st.markdown(
                '<div class="hs-step">'
                f'<span class="hs-step-num">{index:02d}</span>'
                f'<div class="hs-step-title">{escape(title)}</div>'
                f'<div class="hs-step-body">{escape(body)}</div>'
                "</div>",
                unsafe_allow_html=True,
            )


def chart(fig: go.Figure, key: Optional[str] = None, caption: Optional[str] = None) -> None:
    st.plotly_chart(fig, width="stretch", theme=None, config=PLOTLY_CONFIG, key=key)
    if caption:
        st.caption(caption)


def table(df: pd.DataFrame, *, hide_index: bool = True, **kwargs) -> None:
    """Consistent dataframe rendering (full width, no index by default)."""
    st.dataframe(df, width="stretch", hide_index=hide_index, **kwargs)


def metric_table(df: pd.DataFrame):
    """Return a Styler for metric-style dataframes (three decimals)."""
    return df.style.format("{:.3f}")


def disclaimer_box(text: str) -> None:
    callout(text, "warn", title="Safety note · research use only")


def risk_banner(css_class: str, label: str, html_body: str) -> None:
    st.markdown(
        f'<div class="hs-risk {css_class}"><b>{escape(label)}</b> {html_body}</div>',
        unsafe_allow_html=True,
    )


def footer_nav(
    prev_page: Optional[str],
    next_page: Optional[str],
    on_goto,
) -> None:
    """Previous / next page links at the bottom of a view."""
    st.markdown('<div class="hs-footer-spacer"></div>', unsafe_allow_html=True)
    cols = st.columns([1, 1], gap="medium")
    with cols[0]:
        if prev_page:
            st.button(
                f"←  {prev_page}",
                key=f"nav-prev-{prev_page}",
                on_click=on_goto,
                args=(prev_page,),
                width="stretch",
            )
    with cols[1]:
        if next_page:
            st.button(
                f"{next_page}  →",
                key=f"nav-next-{next_page}",
                on_click=on_goto,
                args=(next_page,),
                type="primary",
                width="stretch",
            )


def source_card(dataset, model_source: str) -> None:
    """Sidebar card describing the active dataset and the model's training data."""
    target_chip = chip("outcome ✓", "good") if dataset.has_target else chip("no outcome", "warn")
    st.markdown(
        '<div class="hs-source">'
        '<div class="hs-source-label">Active dataset</div>'
        f'<div class="hs-source-name">{escape(dataset.name)}</div>'
        '<div class="hs-source-meta">'
        f"<span>{dataset.n_rows:,} rows</span><span>·</span><span>{dataset.n_features} features</span>"
        "</div>"
        f'<div class="hs-source-chips">{chip(dataset.source, "accent")}{target_chip}</div>'
        f'<div class="hs-source-foot">Model trained on {escape(model_source)}</div>'
        "</div>",
        unsafe_allow_html=True,
    )
