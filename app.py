"""HealthScope - Streamlit entry point.

Run with::

    streamlit run app.py
"""

from __future__ import annotations

import os

import streamlit as st

from src import data_loader, preprocessing
from src.config import APP_NAME, APP_TAGLINE, DATASET_NAME
from src.modeling import default_params, train_experiment
from src.views import about, explorer, overview, performance, predict

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CSS_PATH = os.path.join(BASE_DIR, "assets", "styles.css")

PAGES = ["Overview", "Data explorer", "Model performance", "Prediction", "About"]

st.set_page_config(
    page_title=f"{APP_NAME} · Healthcare analytics",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _inject_css() -> None:
    if os.path.exists(CSS_PATH):
        with open(CSS_PATH, "r", encoding="utf-8") as fh:
            st.markdown(f"<style>{fh.read()}</style>", unsafe_allow_html=True)


@st.cache_data(show_spinner=False)
def _load_data():
    """Load and clean the dataset once per session."""
    raw = data_loader.load_raw_data()
    clean = preprocessing.clean_data(raw)
    return raw, clean


@st.cache_resource(show_spinner="Training models on the current settings…")
def _train(params_key: tuple):
    """Train and evaluate both models. Cached by the (hashable) settings tuple."""
    _, clean = _load_data()
    return train_experiment(clean, dict(params_key))


def _requested_page_index() -> int:
    """Allow deep links such as ``?page=Prediction`` to open a specific page."""
    requested = st.query_params.get("page")
    try:
        return PAGES.index(requested)
    except (ValueError, TypeError):
        return 0


def _model_settings(params: dict) -> None:
    """Model tuning controls, shown only on the Model performance page."""
    with st.expander("Model settings", expanded=False):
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


def _sidebar(params: dict) -> str:
    with st.sidebar:
        st.markdown(
            '<div class="brand">'
            '<span class="brand-mark" aria-hidden="true"></span>'
            '<span class="brand-text"><b>HealthScope</b>'
            f"<small>{APP_TAGLINE}</small></span>"
            "</div>",
            unsafe_allow_html=True,
        )
        st.markdown('<div class="nav-label">Workspace</div>', unsafe_allow_html=True)
        page = st.radio(
            "Navigation",
            PAGES,
            index=_requested_page_index(),
            label_visibility="collapsed",
        )

        # Settings only make sense while comparing and tuning models.
        if page == "Model performance":
            st.write("")
            _model_settings(params)

        st.write("")
        st.markdown(
            f'<div class="side-foot"><span>Dataset</span><b>{DATASET_NAME}</b>'
            "<em>Not for clinical use.</em></div>",
            unsafe_allow_html=True,
        )
    return page


def main() -> None:
    _inject_css()

    if "params" not in st.session_state:
        st.session_state["params"] = default_params()
    params = st.session_state["params"]

    page = _sidebar(params)

    raw_df, clean_df = _load_data()
    experiment = _train(tuple(sorted(params.items())))

    if page == "Data explorer":
        explorer.render(raw_df, clean_df)
    elif page == "Model performance":
        performance.render(experiment)
    elif page == "Prediction":
        predict.render(experiment, clean_df)
    elif page == "About":
        about.render()
    else:
        overview.render(clean_df, experiment)


if __name__ == "__main__":
    main()