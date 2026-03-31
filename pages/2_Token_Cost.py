"""Token and cost analysis dashboard page."""
from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from src.cached_data import get_traces_cached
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
# Detect whether MLflow cost data is available
# ---------------------------------------------------------------------------

has_mlflow_cost = (
    "total_cost" in traces_df.columns
    and traces_df["total_cost"].notna().any()
)

# ---------------------------------------------------------------------------
# Aggregate per experiment
# ---------------------------------------------------------------------------

agg_dict: dict[str, tuple[str, str]] = {
    "input_tokens": ("input_tokens", "sum"),
    "output_tokens": ("output_tokens", "sum"),
    "total_tokens": ("total_tokens", "sum"),
    "cached_tokens": ("cached_tokens", "sum"),
    "cache_creation_tokens": ("cache_creation_tokens", "sum"),
}
if has_mlflow_cost:
    agg_dict["input_cost"] = ("input_cost", "sum")
    agg_dict["output_cost"] = ("output_cost", "sum")
    agg_dict["total_cost"] = ("total_cost", "sum")

exp_agg = traces_df.groupby("experiment_name").agg(**agg_dict).reset_index()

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
# Chart 2 — Cache token breakdown (read vs creation)
# ---------------------------------------------------------------------------

cache_long = exp_agg.melt(
    id_vars="experiment_name",
    value_vars=["cached_tokens", "cache_creation_tokens"],
    var_name="cache_type",
    value_name="tokens",
)
cache_long["cache_type"] = cache_long["cache_type"].map(
    {"cached_tokens": "Cache Read", "cache_creation_tokens": "Cache Creation"}
)

fig_cache = px.bar(
    cache_long,
    x="experiment_name",
    y="tokens",
    color="cache_type",
    barmode="group",
    title="Cache Token Usage by Experiment",
    labels={
        "experiment_name": "Experiment",
        "tokens": "Tokens",
        "cache_type": "Cache Type",
    },
)
st.plotly_chart(fig_cache, width="stretch")

# ---------------------------------------------------------------------------
# Chart 3 — Cost breakdown by experiment (horizontal stacked bar)
# ---------------------------------------------------------------------------

if has_mlflow_cost:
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
        title="Cost Breakdown by Experiment (MLflow-tracked)",
        labels={
            "experiment_name": "Experiment",
            "cost": "Cost ($)",
            "cost_type": "Cost Type",
        },
    )
    st.plotly_chart(fig_cost, width="stretch")
else:
    st.info("No cost data for the selected date range. Traces with MLflow cost tracking may exist outside this range.")

# ---------------------------------------------------------------------------
# Chart 4 — Token trend over time (stacked area)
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

summary_cols = [
    "experiment_name", "input_tokens", "output_tokens",
    "cached_tokens", "cache_creation_tokens", "total_tokens",
]
display_cols = [
    "Experiment", "Input Tokens", "Output Tokens",
    "Cached Tokens (Read)", "Cached Tokens (Creation)", "Total Tokens",
]

if has_mlflow_cost:
    summary_cols += ["input_cost", "output_cost", "total_cost"]
    display_cols += ["Input Cost", "Output Cost", "Total Cost"]

summary = exp_agg[summary_cols].copy()
summary.columns = pd.Index(display_cols)

if has_mlflow_cost:
    summary["Input Cost"] = summary["Input Cost"].map("${:.6f}".format)
    summary["Output Cost"] = summary["Output Cost"].map("${:.6f}".format)
    summary["Total Cost"] = summary["Total Cost"].map("${:.6f}".format)

st.dataframe(summary, width="stretch", hide_index=True)
