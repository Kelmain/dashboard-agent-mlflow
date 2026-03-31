"""Shared sidebar filters for all dashboard pages."""
from __future__ import annotations

from datetime import UTC, datetime, timedelta

import streamlit as st

from src.cached_data import get_experiments_cached, get_mlflow_client


def render_sidebar() -> None:
    """Render the global sidebar with experiment and date range filters.

    Filter values are persisted in ``st.session_state`` under ``persist_*``
    keys so they survive page navigation in the multipage app.

    Populates st.session_state with:
        - selected_experiments: list[str] of experiment IDs
        - experiment_id_to_name: dict[str, str] mapping ID → name
        - date_range: tuple[date, date] of (start, end)
    """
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
        all_names = list(exp_options.keys())

        exp_default = st.session_state.get("persist_experiments", all_names)
        # Filter out stale names that no longer exist
        exp_default = [n for n in exp_default if n in exp_options]

        selected_names = st.multiselect(
            "Experiments",
            options=all_names,
            default=exp_default,
            help="Select one or more MLflow experiments to explore.",
        )
        st.session_state["persist_experiments"] = selected_names

        selected_experiment_ids = [exp_options[name] for name in selected_names]
        st.session_state["selected_experiments"] = selected_experiment_ids
        st.session_state["experiment_id_to_name"] = {
            exp["id"]: exp["name"] for exp in experiments
        }

        st.caption(f"{len(selected_experiment_ids)} experiment(s) selected")

        st.divider()

        # --- Date range picker -----------------------------------------------
        today = datetime.now(tz=UTC).date()
        default_start = today - timedelta(days=30)

        start_date = st.date_input(
            "Start date",
            value=st.session_state.get("persist_start_date", default_start),
            max_value=today,
        )
        st.session_state["persist_start_date"] = start_date

        end_date = st.date_input(
            "End date",
            value=st.session_state.get("persist_end_date", today),
            min_value=start_date,
            max_value=today,
        )
        st.session_state["persist_end_date"] = end_date

        st.session_state["date_range"] = (start_date, end_date)

        st.caption(f"{start_date} → {end_date}")
