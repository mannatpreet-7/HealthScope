"""Dataset page: inspect the active cohort and import your own records."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src import dataset as data_lib
from src import ui
from src.config import (
    DISCLAIMER,
    FEATURE_LABELS,
    FEATURE_UNITS,
    FEATURES,
    TARGET,
    ZERO_AS_MISSING,
)

_NONE = "— not available —"
_NO_TARGET = "— none (explore only) —"


def render(ctx) -> None:
    dataset = ctx.dataset
    ui.masthead(
        "Dataset",
        "Inspect the active cohort, or bring your own records to analyse and score.",
        eyebrow="Data",
    )

    flash = st.session_state.pop("dataset_flash", None)
    if flash:
        st.success(flash)

    _active_summary(dataset)

    ui.section(
        "Upload your records",
        "A CSV or TSV with the eight measurements and an optional Outcome column.",
    )
    _upload()

    ui.section("Expected schema")
    _schema_table()

    ui.section("How uploaded data is handled")
    zero_cols = ", ".join(FEATURE_LABELS[c] for c in ZERO_AS_MISSING)
    ui.callout(
        f"Uploaded records pass through the same cleaning as the bundled sample: a value "
        f"of 0 is treated as missing for {zero_cols}, non-numeric entries become missing, "
        f"duplicate rows are dropped, and an Outcome column is required only to train and "
        f"evaluate models.",
        "info",
        title="Cleaning rules",
    )
    ui.disclaimer_box(DISCLAIMER)


# --- Active dataset --------------------------------------------------------
def _active_summary(dataset) -> None:
    ui.section("Active dataset")

    items = [
        {"label": "Rows", "value": f"{dataset.n_rows:,}"},
        {"label": "Features", "value": f"{dataset.n_features}"},
        {"label": "Source", "value": dataset.source},
        {
            "label": "Outcome",
            "value": "Present" if dataset.has_target else "Absent",
            "tone": "good" if dataset.has_target else "warn",
        },
    ]
    ui.kpis(items)

    chips = [(dataset.name, "accent")]
    if dataset.origin:
        chips.append((dataset.origin, "neutral"))
    ui.chip_row(chips)

    if dataset.notes:
        bullets = "".join(f"<li>{n}</li>" for n in dataset.notes)
        ui.callout(f"<ul class='hs-list'>{bullets}</ul>", "warn", title="Import notes")

    if dataset.has_target:
        positives = int(dataset.clean[TARGET].sum())
        share = positives / max(dataset.n_rows, 1) * 100
        st.caption(f"Class balance · {positives:,} positive ({share:.1f}%) and "
                   f"{dataset.n_rows - positives:,} negative records.")

    if not dataset.is_builtin:
        if st.button("Reset to bundled sample", width="stretch"):
            st.session_state["upload"] = None
            st.session_state["dataset_flash"] = "Reverted to the bundled sample."
            st.rerun()


# --- Upload flow -----------------------------------------------------------
def _upload() -> None:
    c1, c2 = st.columns([1, 1], gap="large")
    with c1:
        st.download_button(
            "Download CSV template",
            data=data_lib.template_csv(),
            file_name="healthscope-template.csv",
            mime="text/csv",
            width="stretch",
        )
    with c2:
        st.caption(
            "The template contains one example row with the exact column names and an "
            "Outcome column. Delete the example before adding your own records."
        )

    uploaded = st.file_uploader(
        "Upload a CSV or TSV",
        type=["csv", "tsv", "txt"],
        key="dataset-upload",
        label_visibility="collapsed",
    )
    if uploaded is None:
        return

    try:
        frame = data_lib.read_table(uploaded.getvalue(), uploaded.name)
    except ValueError as exc:
        st.error(str(exc))
        return

    st.caption(
        f"Detected **{len(frame):,}** rows and **{frame.shape[1]}** columns in "
        f"`{uploaded.name}`."
    )

    suggested = data_lib.suggest_mapping(frame.columns)
    suggested_target = data_lib.suggest_target(frame.columns)
    unresolved = [f for f in FEATURES if not suggested.get(f)]

    with st.expander("Column mapping", expanded=bool(unresolved)):
        mapping = _mapping_controls(frame, suggested, uploaded.name)
        target_col = _target_control(frame, suggested_target, uploaded.name)

    missing = [f for f in FEATURES if not mapping.get(f)]
    if missing:
        readable = ", ".join(FEATURE_LABELS[f] for f in missing)
        ui.callout(
            f"<b>{readable}</b> still need a source column. Map each measurement above "
            f"before importing.",
            "warn",
            title="Mapping incomplete",
        )
        return

    ui.section("Preview", "First rows as they were read from the file.")
    ui.table(frame.head(8))

    if st.button("Use this dataset", type="primary", width="stretch"):
        try:
            dataset = data_lib.build_dataset(frame, mapping, target_col, uploaded.name)
        except ValueError as exc:
            st.error(str(exc))
        else:
            st.session_state["upload"] = dataset
            st.session_state["dataset_flash"] = (
                f"Loaded {dataset.name} — {dataset.n_rows:,} usable rows"
                + (" with an outcome column." if dataset.has_target else " (no outcome column).")
            )
            st.rerun()


def _mapping_controls(frame, suggested, token: str) -> dict:
    """Return a feature -> source-column mapping chosen by the user."""
    options = [_NONE, *[str(c) for c in frame.columns]]
    chosen: dict = {}
    cols = st.columns(2, gap="medium")
    for i, feature in enumerate(FEATURES):
        default = suggested.get(feature)
        index = options.index(default) if default in options else 0
        with cols[i % 2]:
            value = st.selectbox(
                f"{FEATURE_LABELS[feature]}",
                options,
                index=index,
                key=f"map-{token}-{feature}",
            )
        chosen[feature] = None if value == _NONE else value
    return chosen


def _target_control(frame, suggested_target, token: str):
    options = [_NO_TARGET, *[str(c) for c in frame.columns]]
    index = options.index(suggested_target) if suggested_target in options else 0
    value = st.selectbox(
        "Outcome (optional, enables model training)",
        options,
        index=index,
        key=f"map-{token}-target",
    )
    return None if value == _NO_TARGET else value


def _schema_table() -> None:
    rows = [
        {
            "Column": FEATURE_LABELS[f],
            "Required key": f,
            "Unit": FEATURE_UNITS.get(f, ""),
            "Needed": "Yes",
        }
        for f in FEATURES
    ]
    rows.append({"Column": "Outcome", "Required key": TARGET, "Unit": "0 / 1", "Needed": "Optional"})
    ui.table(pd.DataFrame(rows))
