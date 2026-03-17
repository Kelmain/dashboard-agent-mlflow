"""Token and cost analysis dashboard page."""
from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from src.cached_data import (
    INPUT_COST_PER_TOKEN,
    OUTPUT_COST_PER_TOKEN,
    get_traces_cached,
)
from src.sidebar import render_sidebar

st.set_page_config(page_title="Token & Cost", layout="wide")
render_sidebar()
st.title("Token & Cost Analysis")

# ---------------------------------------------------------------------------
# Load data using global sidebar filters
# ---------------------------------------------------------------------------

experiment_ids = st.session_state.get("selected_experiments", [])
date_range = st.session_state.get("date_range", None)

traces_df = get_traces_cached(
    tuple(experiment_ids) if experiment_ids else (),
    date_range,
)

if traces_df.empty:
    st.info("No traces found for the selected filters.")
    st.stop()

# ---------------------------------------------------------------------------
# Aggregate per experiment
# ---------------------------------------------------------------------------

exp_agg = (
    traces_df.groupby("experiment_name")
    .agg(
        input_tokens=("input_tokens", "sum"),
        output_tokens=("output_tokens", "sum"),
        total_tokens=("total_tokens", "sum"),
        cached_tokens=("cached_tokens", "sum"),
    )
    .reset_index()
)
exp_agg["input_cost"] = exp_agg["input_tokens"] * INPUT_COST_PER_TOKEN
exp_agg["output_cost"] = exp_agg["output_tokens"] * OUTPUT_COST_PER_TOKEN
exp_agg["total_cost"] = exp_agg["input_cost"] + exp_agg["output_cost"]

# ---------------------------------------------------------------------------
# Chart 1 — Input vs Output tokens grouped bar
# ---------------------------------------------------------------------------

tokens_long = exp_agg.melt(
    id_vars="experiment_name",
    value_vars=["input_tokens", "output_tokens"],
    var_name="token_type",
    value_name="tokens",
)
tokens_long["token_type"] = tokens_long["token_type"].map(
    {"input_tokens": "Input", "output_tokens": "Output"}
)

fig_tokens = px.bar(
    tokens_long,
    x="experiment_name",
    y="tokens",
    color="token_type",
    barmode="group",
    title="Input vs Output Tokens by Experiment",
    labels={
        "experiment_name": "Experiment",
        "tokens": "Tokens",
        "token_type": "Token Type",
    },
)
st.plotly_chart(fig_tokens, width="stretch")

# ---------------------------------------------------------------------------
# Chart 2 — Cost breakdown by experiment (horizontal stacked bar)
# ---------------------------------------------------------------------------

cost_long = exp_agg.melt(
    id_vars="experiment_name",
    value_vars=["input_cost", "output_cost"],
    var_name="cost_type",
    value_name="cost",
)
cost_long["cost_type"] = cost_long["cost_type"].map(
    {"input_cost": "Input Cost", "output_cost": "Output Cost"}
)

fig_cost = px.bar(
    cost_long,
    y="experiment_name",
    x="cost",
    color="cost_type",
    barmode="stack",
    orientation="h",
    title="Cost Breakdown by Experiment",
    labels={
        "experiment_name": "Experiment",
        "cost": "Cost ($)",
        "cost_type": "Cost Type",
    },
)
st.plotly_chart(fig_cost, width="stretch")

# ---------------------------------------------------------------------------
# Chart 3 — Token trend over time (stacked area)
# ---------------------------------------------------------------------------

traces_df = traces_df.copy()
traces_df["date"] = traces_df["timestamp"].dt.normalize()

trend = (
    traces_df.groupby("date")
    .agg(input_tokens=("input_tokens", "sum"), output_tokens=("output_tokens", "sum"))
    .reset_index()
)

trend_long = trend.melt(
    id_vars="date",
    value_vars=["input_tokens", "output_tokens"],
    var_name="token_type",
    value_name="tokens",
)
trend_long["token_type"] = trend_long["token_type"].map(
    {"input_tokens": "Input", "output_tokens": "Output"}
)

fig_trend = px.area(
    trend_long,
    x="date",
    y="tokens",
    color="token_type",
    title="Token Trend Over Time",
    labels={"date": "Date", "tokens": "Tokens", "token_type": "Token Type"},
)
st.plotly_chart(fig_trend, width="stretch")

# ---------------------------------------------------------------------------
# Cost summary table
# ---------------------------------------------------------------------------

st.subheader("Cost Summary by Experiment")

summary = exp_agg[
    ["experiment_name", "input_tokens", "output_tokens", "cached_tokens",
     "total_tokens", "input_cost", "output_cost", "total_cost"]
].copy()
summary.columns = pd.Index([
    "Experiment", "Input Tokens", "Output Tokens", "Cached Tokens",
    "Total Tokens", "Input Cost", "Output Cost", "Total Cost",
])
summary["Input Cost"] = summary["Input Cost"].map("${:.6f}".format)
summary["Output Cost"] = summary["Output Cost"].map("${:.6f}".format)
summary["Total Cost"] = summary["Total Cost"].map("${:.6f}".format)

st.dataframe(summary, width="stretch", hide_index=True)
