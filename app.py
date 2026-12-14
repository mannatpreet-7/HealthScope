"""HealthScope - Streamlit entry point.

Run with::

    streamlit run app.py

The app works on a bundled sample by default and on any uploaded CSV the user
imports (see the *Dataset* page). Models are trained on the active cohort when
it carries an outcome column, otherwise they fall back to the bundled sample.
"""

from __future__ import annotations

import os

import streamlit as st

from src import data_loader, preprocessing, ui
from src.config import (
    APP_NAME,
    APP_VERSION,
    DATASET_NAME,
    PAGES,
    TARGET,
    page_group,
)
from src.dataset import AnalysisContext, Dataset
from src.modeling import default_params, train_experiment
from src.views import about, explorer, overview, performance, predict
from src.views import dataset as dataset_view

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CSS_PATH = os.path.join(BASE_DIR, "assets", "styles.css")

st.set_page_config(
    page_title=f"{APP_NAME} · Healthcare analytics",
    page_icon=":material/monitor_heart:",
    layout="wide",
    initial_sidebar_state="auto",
)


# --- Data + models ---------------------------------------------------------
def _inject_css() -> None:
    if os.path.exists(CSS_PATH):
        with open(CSS_PATH, "r", encoding="utf-8") as fh:
            st.markdown(f"<style>{fh.read()}</style>", unsafe_allow_html=True)


@st.cache_data(show_spinner=False)
def _load_bundled_frames():
    raw = data_loader.load_raw_data()
    clean = preprocessing.clean_data(raw)
    return raw, clean


def _bundled_dataset() -> Dataset:
    raw, clean = _load_bundled_frames()
    return Dataset(
        id="pima-bundled",
        name=DATASET_NAME,
        source="Bundled sample",
        raw=raw,
        clean=clean,
        has_target=True,
        is_builtin=True,
        origin="diabetes.csv",
    )


def _active_dataset() -> Dataset:
    upload = st.session_state.get("upload")
    return upload if upload is not None else _bundled_dataset()


def _trainable(df) -> bool:
    return df is not None and len(df) >= 20 and TARGET in df.columns and df[TARGET].nunique() >= 2


@st.cache_data(show_spinner="Training models on the current cohort…", max_entries=16)
def _train(df_clean, params_key: tuple):
    return train_experiment(df_clean, dict(params_key))


def _build_context(params: dict) -> AnalysisContext:
    active = _active_dataset()

    if _trainable(active.clean):
        model_df, model_source, from_active = active.clean, active.name, True
    else:
        bundled = _bundled_dataset()
        model_df, model_source, from_active = bundled.clean, bundled.name, False

    experiment = None
    try:
        experiment = _train(model_df, tuple(sorted(params.items())))
    except Exception:  # noqa: BLE001 - never let training break exploration
        experiment = None

    return AnalysisContext(
        dataset=active,
        experiment=experiment,
        model_source=model_source,
        model_from_dataset=from_active,
    )


# --- Navigation ------------------------------------------------------------
def _apply_pending_navigation() -> None:
    """Hand page changes made from buttons to the radio before it is created."""
    pending = st.session_state.pop("pending_page", None)
    if pending in PAGES:
        st.session_state["nav"] = pending


def _goto(page: str) -> None:
    st.session_state["pending_page"] = page


def _requested_page() -> str:
    """Support deep links such as ``?page=Prediction`` on first load."""
    requested = st.query_params.get("page")
    return requested if requested in PAGES else PAGES[0]


def _model_settings(params: dict) -> None:
    """Model tuning controls, shown only on the Model performance page."""
    st.markdown('<div class="hs-nav-label">Model settings</div>', unsafe_allow_html=True)
    params["test_size"] = st.slider(
        "Test-set size", 0.15, 0.35, float(params["test_size"]), 0.05,
        help="Fraction of patients held out for testing.",
    )
    params["random_state"] = st.number_input(
        "Random seed", 0, 9999, int(params["random_state"]), 1
    )
    params["class_weight"] = st.selectbox(
        "Class weight", ["none", "balanced"],
        index=["none", "balanced"].index(params["class_weight"]),
        help="'balanced' compensates for class imbalance and usually raises recall.",
    )
    with st.expander("Advanced", expanded=False):
        params["logreg_C"] = st.select_slider(
            "Logistic C (regularisation)",
            options=[0.03, 0.1, 0.3, 1.0, 3.0, 10.0],
            value=float(params["logreg_C"]),
        )
        params["rf_n_estimators"] = st.slider(
            "Forest trees", 50, 800, int(params["rf_n_estimators"]), 50
        )
        params["rf_max_depth"] = st.slider(
            "Forest max depth (0 = unlimited)", 0, 20, int(params["rf_max_depth"]), 1
        )
        params["rf_min_samples_leaf"] = st.slider(
            "Forest min samples per leaf", 1, 20, int(params["rf_min_samples_leaf"]), 1
        )


def _sidebar(ctx: AnalysisContext, params: dict) -> str:
    with st.sidebar:
        st.markdown(
            '<div class="hs-brand">'
            '<span class="hs-brand-mark" aria-hidden="true">'
            '<svg viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg">'
            '<path d="M3 12h4l2.5-6 4 12L16 12h5" stroke="#fff" stroke-width="1.9" '
            'stroke-linecap="round" stroke-linejoin="round"/></svg></span>'
            '<span class="hs-brand-text"><b>HealthScope</b>'
            f'<small>v{APP_VERSION} · analytics</small></span>'
            "</div>",
            unsafe_allow_html=True,
        )
        st.markdown('<div class="hs-nav-label">Workspace</div>', unsafe_allow_html=True)
        page = st.radio(
            "Navigation",
            PAGES,
            key="nav",
            label_visibility="collapsed",
        )

        if page == "Model performance":
            st.markdown('<div class="hs-nav-rule"></div>', unsafe_allow_html=True)
            _model_settings(params)

        st.markdown('<div class="hs-nav-rule"></div>', unsafe_allow_html=True)
        st.markdown('<div class="hs-nav-label">Dataset</div>', unsafe_allow_html=True)
        ui.source_card(ctx.dataset, ctx.model_source)
        st.markdown(
            '<div class="hs-side-foot">Not for clinical use · research &amp; education</div>',
            unsafe_allow_html=True,
        )
    return page


def _topbar(page: str, ctx: AnalysisContext) -> None:
    dataset = ctx.dataset
    meta = [
        (dataset.source, "accent" if not dataset.is_builtin else "neutral"),
        (f"{dataset.n_rows:,} rows", "neutral"),
        ("outcome ✓" if dataset.has_target else "no outcome", "good" if dataset.has_target else "warn"),
    ]
    ui.topbar(page_group(page), meta)


def _footer(page: str) -> None:
    idx = PAGES.index(page)
    prev_page = PAGES[idx - 1] if idx > 0 else None
    next_page = PAGES[idx + 1] if idx < len(PAGES) - 1 else None
    ui.footer_nav(prev_page, next_page, _goto)


def main() -> None:
    _inject_css()
    _apply_pending_navigation()

    if "nav" not in st.session_state:
        st.session_state["nav"] = _requested_page()
    if "params" not in st.session_state:
        st.session_state["params"] = default_params()
    params = st.session_state["params"]

    ctx = _build_context(params)
    page = _sidebar(ctx, params)

    _topbar(page, ctx)

    if page == "Data explorer":
        explorer.render(ctx)
    elif page == "Model performance":
        performance.render(ctx)
    elif page == "Prediction":
        predict.render(ctx)
    elif page == "Dataset":
        dataset_view.render(ctx)
    elif page == "About":
        about.render(ctx)
    else:
        overview.render(ctx)

    _footer(page)


if __name__ == "__main__":
    main()
