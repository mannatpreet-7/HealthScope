"""Reusable Streamlit building blocks shared by the views."""

from __future__ import annotations

from typing import Optional, Sequence

import plotly.graph_objects as go
import streamlit as st

PLOTLY_CONFIG = {
    "displaylogo": False,
    "scrollZoom": False,
    "modeBarButtonsToRemove": ["lasso2d", "select2d", "autoScale2d"],
}


def page_header(title: str, subtitle: Optional[str] = None, eyebrow: Optional[str] = None) -> None:
    html = '<div class="page-head">'
    if eyebrow:
        html += f'<div class="eyebrow">{eyebrow}</div>'
    html += f"<h1>{title}</h1>"
    if subtitle:
        html += f"<p>{subtitle}</p>"
    html += "</div>"
    st.markdown(html, unsafe_allow_html=True)


def hero(
    title: str,
    subtitle: str,
    eyebrow: Optional[str] = None,
    chips: Optional[Sequence[str]] = None,
) -> None:
    html = '<div class="hero">'
    if eyebrow:
        html += f'<div class="eyebrow">{eyebrow}</div>'
    html += f"<h1>{title}</h1>"
    html += f'<p class="hero-sub">{subtitle}</p>'
    if chips:
        html += '<div class="chips">' + "".join(
            f'<span class="chip">{c}</span>' for c in chips
        ) + "</div>"
    html += "</div>"
    st.markdown(html, unsafe_allow_html=True)


def section(title: str, subtitle: Optional[str] = None) -> None:
    html = f'<div class="section-head"><h3>{title}</h3>'
    if subtitle:
        html += f"<p>{subtitle}</p>"
    html += "</div>"
    st.markdown(html, unsafe_allow_html=True)


def chart(fig: go.Figure, key: Optional[str] = None) -> None:
    st.plotly_chart(fig, width="stretch", theme=None, config=PLOTLY_CONFIG, key=key)


def stat(label: str, value: str, help_text: Optional[str] = None) -> None:
    st.metric(label, value, help=help_text, border=True)


def note(text: str) -> None:
    st.markdown(f'<div class="hs-note">{text}</div>', unsafe_allow_html=True)


def disclaimer_box(text: str) -> None:
    st.markdown('<div class="disclaimer-title">Safety note</div>', unsafe_allow_html=True)
    with st.container(border=True):
        st.markdown(text)


def step_card(title: str, body: str, index: int) -> None:
    st.markdown(
        f'<div class="step-card"><span class="step-index">{index:02d}</span>'
        f"<h4>{title}</h4><p>{body}</p></div>",
        unsafe_allow_html=True,
    )