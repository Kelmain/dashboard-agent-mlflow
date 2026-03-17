"""Session Explorer page — explore individual Claude Code sessions."""
from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from src.cached_data import (
    INPUT_COST_PER_TOKEN,
    OUTPUT_COST_PER_TOKEN,
    get_spans_cached,
    get_traces_cached,
)
from src.sidebar import render_sidebar

st.set_page_config(page_title="Session Explorer", layout="wide")
render_sidebar()
st.title("Session Explorer")

# ---------------------------------------------------------------------------
# Load data using global sidebar filters
# ---------------------------------------------------------------------------

experiment_ids = st.session_state.get("selected_experiments", [])
date_range = st.session_state.get("date_range", None)

traces_df = get_traces_cached(tuple(experiment_ids) if experiment_ids else (), date_range)

if traces_df.empty:
    st.info("No traces found for the selected filters.")
    st.stop()

# ---------------------------------------------------------------------------
# Session selector
# ---------------------------------------------------------------------------

session_counts = traces_df.groupby("session_id").size().reset_index(name="trace_count")
session_options = {
    f"{row['session_id']} ({row['trace_count']} traces)": row["session_id"]
    for _, row in session_counts.iterrows()
}

selected_session_id = session_options[
    st.selectbox("Select session", options=list(session_options.keys()))
]

session_traces = (
    traces_df[traces_df["session_id"] == selected_session_id]
    .sort_values("timestamp")
    .reset_index(drop=True)
)

# ---------------------------------------------------------------------------
# Session summary KPIs
# ---------------------------------------------------------------------------

estimated_cost = (
    session_traces["input_tokens"].sum() * INPUT_COST_PER_TOKEN
    + session_traces["output_tokens"].sum() * OUTPUT_COST_PER_TOKEN
)

col1, col2, col3, col4 = st.columns(4)
col1.metric("Traces", len(session_traces))
col2.metric("Total Tokens", f"{int(session_traces['total_tokens'].sum()):,}")
col3.metric("Total Duration", f"{session_traces['duration_ms'].sum() / 1000:.1f}s")
col4.metric("Estimated Cost", f"${estimated_cost:.4f}")

st.divider()

# ---------------------------------------------------------------------------
# Conversation timeline
# ---------------------------------------------------------------------------

st.subheader("Conversation Timeline")

trace_ids = tuple(session_traces["request_id"].tolist())
all_spans_df = get_spans_cached(trace_ids) if trace_ids else None

for i, row in session_traces.iterrows():
    with st.expander(f"Turn {i + 1}: {(row['prompt_preview'] or '')[:80]}"):
        lcol, rcol = st.columns(2)
        lcol.markdown("**Prompt**")
        lcol.text(row["prompt_preview"] or "(no prompt)")
        rcol.markdown("**Response**")
        rcol.text(row["response_preview"] or "(no response)")

        mcol1, mcol2 = st.columns(2)
        mcol1.metric("Duration", f"{row['duration_ms'] / 1000:.2f}s")
        mcol2.metric("Tokens", f"{int(row['total_tokens']):,}")

        if all_spans_df is not None and not all_spans_df.empty:
            trace_spans = all_spans_df[all_spans_df["request_id"] == row["request_id"]]
            tools = trace_spans["tool_name"].dropna()
            tools = tools[tools != ""].tolist()
            if tools:
                st.markdown("**Tools used:** " + ", ".join(tools))

st.divider()

# ---------------------------------------------------------------------------
# Cumulative token chart
# ---------------------------------------------------------------------------

st.subheader("Cumulative Token Usage")

chart_df = session_traces.copy()
chart_df["turn"] = range(1, len(chart_df) + 1)
chart_df["cumulative_tokens"] = chart_df["total_tokens"].cumsum()

st.plotly_chart(
    px.line(chart_df, x="turn", y="cumulative_tokens", markers=True,
            title="Cumulative Tokens Across Conversation",
            labels={"turn": "Turn", "cumulative_tokens": "Cumulative Tokens"}),
    width="stretch",
)

# ---------------------------------------------------------------------------
# Tools per turn chart
# ---------------------------------------------------------------------------

st.subheader("Tools per Turn")

if all_spans_df is not None and not all_spans_df.empty:
    tool_counts = [
        {
            "turn": i + 1,
            "tool_count": int(
                (all_spans_df[all_spans_df["request_id"] == row["request_id"]]["tool_name"]
                 .pipe(lambda s: s.notna() & (s != ""))).sum()
            ),
        }
        for i, row in session_traces.iterrows()
    ]
    st.plotly_chart(
        px.bar(pd.DataFrame(tool_counts), x="turn", y="tool_count",
               title="Tools Used per Turn",
               labels={"turn": "Turn", "tool_count": "Tool Count"}),
        width="stretch",
    )
else:
    st.info("No span data available to show tools per turn.")
