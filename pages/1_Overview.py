"""Overview dashboard page — KPI summary and trace trend charts."""
from __future__ import annotations

import plotly.express as px
import streamlit as st

from src.cached_data import (
    INPUT_COST_PER_TOKEN,
    OUTPUT_COST_PER_TOKEN,
    get_mlflow_client,
    get_traces_cached,
)

st.set_page_config(page_title="Overview", layout="wide")
st.title("Overview")

# ---------------------------------------------------------------------------
# Load data using global sidebar filters
# ---------------------------------------------------------------------------

experiment_ids = st.session_state.get("selected_experiments", [])
date_range = st.session_state.get("date_range", None)

client = get_mlflow_client()
traces_df = get_traces_cached(
    tuple(experiment_ids) if experiment_ids else (),
    date_range,
)

if traces_df.empty:
    st.info("No traces found for the selected filters.")
    st.stop()

# ---------------------------------------------------------------------------
# KPI Cards
# ---------------------------------------------------------------------------

total_traces = len(traces_df)
total_tokens = int(traces_df["total_tokens"].sum())
unique_sessions = int(traces_df["session_id"].nunique())
avg_duration_s = traces_df["duration_ms"].mean() / 1000.0
estimated_cost = (
    traces_df["input_tokens"].sum() * INPUT_COST_PER_TOKEN
    + traces_df["output_tokens"].sum() * OUTPUT_COST_PER_TOKEN
)

col1, col2, col3, col4, col5 = st.columns(5)
col1.metric("Total Traces", f"{total_traces:,}")
col2.metric("Total Tokens", f"{total_tokens:,}")
col3.metric("Unique Sessions", f"{unique_sessions:,}")
col4.metric("Avg Duration", f"{avg_duration_s:.2f}s")
col5.metric("Estimated Cost", f"${estimated_cost:.4f}")

st.divider()

# ---------------------------------------------------------------------------
# Prepare date column for time-series charts
# ---------------------------------------------------------------------------

traces_df = traces_df.copy()
traces_df["date"] = traces_df["timestamp"].dt.normalize()

# ---------------------------------------------------------------------------
# Chart 1 — Traces over time
# ---------------------------------------------------------------------------

traces_per_day = (
    traces_df.groupby("date").size().reset_index(name="count")
)

fig_traces = px.line(
    traces_per_day,
    x="date",
    y="count",
    title="Traces Over Time",
    labels={"date": "Date", "count": "Trace Count"},
    markers=True,
)
st.plotly_chart(fig_traces, use_container_width=True)

# ---------------------------------------------------------------------------
# Chart 2 — Tokens over time
# ---------------------------------------------------------------------------

tokens_per_day = (
    traces_df.groupby("date")["total_tokens"].sum().reset_index()
)

fig_tokens = px.line(
    tokens_per_day,
    x="date",
    y="total_tokens",
    title="Tokens Over Time",
    labels={"date": "Date", "total_tokens": "Total Tokens"},
    markers=True,
)
st.plotly_chart(fig_tokens, use_container_width=True)

# ---------------------------------------------------------------------------
# Chart 3 — Traces by experiment
# ---------------------------------------------------------------------------

traces_by_exp = (
    traces_df.groupby("experiment_name").size().reset_index(name="count")
)

fig_exp = px.bar(
    traces_by_exp,
    x="experiment_name",
    y="count",
    title="Traces by Experiment",
    labels={"experiment_name": "Experiment", "count": "Trace Count"},
)
st.plotly_chart(fig_exp, use_container_width=True)
