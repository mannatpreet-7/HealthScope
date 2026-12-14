"""Visual theme: colour palette and Plotly styling helpers.

A restrained, research-grade palette: off-white surfaces, deep-navy ink and a
single medical-blue accent. A warm signal colour is reserved for the positive
(diabetes) class. The language is deliberately flat - hairline borders and
whitespace instead of gradients, glows or heavy rounding.
"""

from __future__ import annotations

from typing import Optional

import plotly.graph_objects as go

# --- Surfaces --------------------------------------------------------------
BG = "#F6F7F9"           # app background (off-white)
BG_SOFT = "#FBFCFD"
SURFACE = "#FFFFFF"
BORDER = "#E3E8EF"
BORDER_STRONG = "#D2DAE4"

# --- Ink -------------------------------------------------------------------
INK = "#0B1A2E"          # deep navy - headings / primary text
INK_SOFT = "#26374D"     # body text
MUTED = "#5B6B80"        # secondary text
FAINT = "#8291A6"        # labels, captions

# --- Accents ---------------------------------------------------------------
PRIMARY = "#2563EB"       # medical blue - brand accent
PRIMARY_DEEP = "#1D4ED8"
PRIMARY_SOFT = "#DCE7FD"
PRIMARY_TINT = "#EAF1FE"
ACCENT = "#3B82F6"
ACCENT_DEEP = "#1D4ED8"
ACCENT_SOFT = "#EAF1FE"

DANGER = "#E5484D"        # signal colour - positive ("diabetes") class
SIGNAL = DANGER
SIGNAL_SOFT = "#FDECEC"
WARN = "#B7791F"
AMBER = WARN
AMBER_SOFT = "#FBF3E4"
GOOD = "#0E9F6E"

GRID = "#EAEEF3"

CLASS_COLORS = {0: PRIMARY, 1: DANGER}
CLASS_NAMES = {0: "No diabetes", 1: "Diabetes"}

# Diverging scale for correlation matrices (negative -> positive).
CORR_SCALE = [[0.0, "#60A5FA"], [0.5, "#F8FAFC"], [1.0, DANGER]]

# Monochrome blue scale for magnitude heatmaps.
TEAL_SCALE = [
    [0.0, "#EFF6FF"],
    [0.25, "#BFDBFE"],
    [0.5, "#60A5FA"],
    [0.75, "#2563EB"],
    [1.0, "#1E3A8A"],
]

FONT_STACK = "'Geist', 'Segoe UI', system-ui, -apple-system, sans-serif"
DISPLAY_FONT = FONT_STACK
MONO_FONT = "'Geist Mono', ui-monospace, SFMono-Regular, Menlo, monospace"


def style_fig(
    fig: go.Figure,
    *,
    height: int = 380,
    title: Optional[str] = None,
    show_legend: bool = True,
    legend_orientation: str = "h",
    legend_y: float = -0.18,
    margins: Optional[dict] = None,
) -> go.Figure:
    """Apply a consistent, flat, transparent-background style to a Plotly figure."""
    fig.update_layout(
        template="plotly_white",
        height=height,
        title=dict(text=title, font=dict(size=14, color=INK, family=DISPLAY_FONT))
        if title
        else None,
        font=dict(family=FONT_STACK, size=12.5, color=INK_SOFT),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=margins or dict(l=8, r=8, t=44 if title else 14, b=8),
        showlegend=show_legend,
        legend=dict(
            orientation=legend_orientation,
            yanchor="bottom"
            if (legend_orientation == "h" and legend_y >= 0.5)
            else "top",
            y=legend_y if legend_orientation == "h" else 1,
            x=0,
            font=dict(size=11.5, color=MUTED),
        ),
        hoverlabel=dict(
            font=dict(family=FONT_STACK, size=12),
            bgcolor="#FFFFFF",
            bordercolor=BORDER,
        ),
        colorway=[PRIMARY, DANGER, "#64748B", AMBER],
    )
    axis = dict(
        gridcolor=GRID,
        zeroline=False,
        linecolor=BORDER,
        ticks="outside",
        tickcolor=BORDER,
        tickfont=dict(size=11.5, color=MUTED),
        title_font=dict(size=12, color=MUTED),
    )
    fig.update_xaxes(**axis)
    fig.update_yaxes(**axis)
    return fig
