"""Claude Code Trace Dashboard — Streamlit multipage entry point."""
from __future__ import annotations

from datetime import date, timedelta

import streamlit as st

from src.cached_data import get_experiments_cached, get_mlflow_client

st.set_page_config(
    page_title="Claude Code Dashboard",
    layout="wide",
    page_icon="📊",
)

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

with st.sidebar:
    st.header("Filters")

    # --- Connection check ------------------------------------------------
    client = get_mlflow_client()
    if client is None:
        st.error("Cannot connect to MLflow server")
    else:
        st.success("Connected to MLflow")

    st.divider()

    # --- Experiment selector ---------------------------------------------
    experiments = get_experiments_cached()
    exp_options = {exp["name"]: exp["id"] for exp in experiments}
    selected_names = st.multiselect(
        "Experiments",
        options=list(exp_options.keys()),
        default=list(exp_options.keys()),
        help="Select one or more MLflow experiments to explore.",
    )
    selected_experiment_ids = [exp_options[name] for name in selected_names]
    st.session_state["selected_experiments"] = selected_experiment_ids
    st.session_state["experiment_id_to_name"] = {exp["id"]: exp["name"] for exp in experiments}

    st.caption(f"{len(selected_experiment_ids)} experiment(s) selected")

    st.divider()

    # --- Date range picker -----------------------------------------------
    today = date.today()
    default_start = today - timedelta(days=30)

    start_date = st.date_input(
        "Start date",
        value=default_start,
        max_value=today,
    )
    end_date = st.date_input(
        "End date",
        value=today,
        min_value=start_date,
        max_value=today,
    )
    st.session_state["date_range"] = (start_date, end_date)

    st.caption(f"{start_date} → {end_date}")

# ---------------------------------------------------------------------------
# Home page content
# ---------------------------------------------------------------------------

st.title("Claude Code Trace Dashboard")
st.markdown("Select a page from the sidebar to explore your traces.")
