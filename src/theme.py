"""Visual theme: colour palette and Plotly styling helpers.

The palette is intentionally restrained (a single teal accent, a rose signal
colour and slate neutrals) to keep the interface calm and clinical rather than
decorative.
"""

from __future__ import annotations

from typing import Optional

import plotly.graph_objects as go

# --- Palette ---------------------------------------------------------------
PRIMARY = "#0F766E"        # teal-700 - brand accent
PRIMARY_SOFT = "#5EEAD4"   # teal-300
PRIMARY_TINT = "#CCFBF1"   # teal-100
ACCENT = "#0EA5E9"         # sky-500
WARN = "#F59E0B"           # amber-500
DANGER = "#E11D48"         # rose-600 - "diabetes" / risk signal
INK = "#0F172A"            # slate-900 - primary text
MUTED = "#64748B"          # slate-500 - secondary text
GRID = "#E2E8F0"           # slate-200
SURFACE = "#F8FAFC"        # slate-50

CLASS_COLORS = {0: PRIMARY, 1: DANGER}
CLASS_NAMES = {0: "No diabetes", 1: "Diabetes"}

# Diverging scale for correlation matrices (negative -> positive).
CORR_SCALE = [[0.0, ACCENT], [0.5, "#F8FAFC"], [1.0, DANGER]]

# Monochrome teal scale for magnitude heatmaps.
TEAL_SCALE = [
    [0.0, "#F0FDFA"],
    [0.25, "#99F6E4"],
    [0.5, "#2DD4BF"],
    [0.75, "#0D9488"],
    [1.0, "#134E4A"],
]

FONT_STACK = "Inter, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif"
DISPLAY_FONT = "'Plus Jakarta Sans', Inter, 'Segoe UI', sans-serif"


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
    """Apply a consistent, transparent-background style to a Plotly figure."""
    fig.update_layout(
        template="plotly_white",
        height=height,
        title=dict(text=title, font=dict(size=15, color=INK)) if title else None,
        font=dict(family=FONT_STACK, size=13, color=INK),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=margins or dict(l=8, r=8, t=48 if title else 16, b=8),
        showlegend=show_legend,
        legend=dict(
            orientation=legend_orientation,
            yanchor="bottom"
            if (legend_orientation == "h" and legend_y >= 0.5)
            else "top",
            y=legend_y if legend_orientation == "h" else 1,
            x=0,
            font=dict(size=12),
        ),
        hoverlabel=dict(font=dict(family=FONT_STACK, size=12)),
        colorway=[PRIMARY, DANGER, ACCENT, WARN],
    )
    fig.update_xaxes(gridcolor=GRID, zeroline=False, linecolor=GRID, ticks="outside", tickcolor=GRID)
    fig.update_yaxes(gridcolor=GRID, zeroline=False, linecolor=GRID, ticks="outside", tickcolor=GRID)
    return fig
