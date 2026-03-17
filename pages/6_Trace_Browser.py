"""Trace Browser page — filterable table of all traces with detail expansion."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from src.cached_data import (
    INPUT_COST_PER_TOKEN,
    OUTPUT_COST_PER_TOKEN,
    get_spans_cached,
    get_traces_cached,
)
from src.sidebar import render_sidebar

st.set_page_config(page_title="Trace Browser", layout="wide")
render_sidebar()
st.title("Trace Browser")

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
# Filter controls
# ---------------------------------------------------------------------------

filter_col1, filter_col2, filter_col3, filter_col4 = st.columns(4)

with filter_col1:
    unique_statuses = sorted(traces_df["status"].dropna().unique().tolist())
    selected_statuses = st.multiselect(
        "Status", options=unique_statuses, default=unique_statuses
    )

with filter_col2:
    min_dur = st.number_input(
        "Min duration (s)", min_value=0.0, value=0.0, step=0.1, format="%.1f"
    )

with filter_col3:
    max_dur_default = float(traces_df["duration_ms"].max() / 1000.0) if not traces_df.empty else 9999.0
    max_dur = st.number_input(
        "Max duration (s)", min_value=0.0, value=max_dur_default, step=0.1, format="%.1f"
    )

with filter_col4:
    search_text = st.text_input("Search prompt", placeholder="Filter by prompt text...")

# ---------------------------------------------------------------------------
# Apply filters
# ---------------------------------------------------------------------------

filtered_df = traces_df.copy()

if selected_statuses:
    filtered_df = filtered_df[filtered_df["status"].isin(selected_statuses)]

filtered_df = filtered_df[
    (filtered_df["duration_ms"] >= min_dur * 1000)
    & (filtered_df["duration_ms"] <= max_dur * 1000)
]

if search_text:
    mask = filtered_df["prompt_preview"].str.contains(search_text, case=False, na=False)
    filtered_df = filtered_df[mask]

if filtered_df.empty:
    st.info("No traces match the current filters.")
    st.stop()

# ---------------------------------------------------------------------------
# Build display table
# ---------------------------------------------------------------------------

display_df = pd.DataFrame(
    {
        "Status": filtered_df["status"],
        "Timestamp": filtered_df["timestamp"].dt.strftime("%Y-%m-%d %H:%M:%S"),
        "Duration (s)": (filtered_df["duration_ms"] / 1000.0).round(2),
        "Input Tokens": filtered_df["input_tokens"].astype(int),
        "Output Tokens": filtered_df["output_tokens"].astype(int),
        "Cost ($)": (
            filtered_df["input_tokens"] * INPUT_COST_PER_TOKEN
            + filtered_df["output_tokens"] * OUTPUT_COST_PER_TOKEN
        ).round(6),
        "Prompt Preview": filtered_df["prompt_preview"].str[:100],
        "Experiment": filtered_df["experiment_name"],
        "Session ID": filtered_df["session_id"],
        "request_id": filtered_df["request_id"],
    }
)

st.caption(f"Showing {len(display_df)} trace(s)")
st.dataframe(
    display_df.drop(columns=["request_id"]),
    width="stretch",
    hide_index=True,
)

# ---------------------------------------------------------------------------
# Trace detail
# ---------------------------------------------------------------------------

st.divider()
st.subheader("Trace Detail")

trace_options = {
    f"{row['Timestamp']} — {row['Prompt Preview'][:60]}": row["request_id"]
    for _, row in display_df.iterrows()
}

selected_trace_label = st.selectbox("Select trace to inspect", options=list(trace_options.keys()))
selected_request_id = trace_options[selected_trace_label]

trace_row = filtered_df[filtered_df["request_id"] == selected_request_id].iloc[0]

with st.expander("Full Prompt", expanded=True):
    st.text(trace_row["prompt_preview"] or "(no prompt)")

with st.expander("Full Response", expanded=True):
    st.text(trace_row["response_preview"] or "(no response)")

spans_df = get_spans_cached((selected_request_id,))

if not spans_df.empty:
    with st.expander("Span Breakdown", expanded=True):
        span_display = spans_df[
            ["span_name", "span_type", "tool_name", "span_input_tokens", "span_output_tokens", "status"]
        ].copy()
        span_display.columns = ["Name", "Type", "Tool", "Input Tokens", "Output Tokens", "Status"]
        st.dataframe(span_display, width="stretch", hide_index=True)

st.subheader("Git Info")
git_col1, git_col2, git_col3 = st.columns(3)
git_col1.text_input("Repository", value=trace_row["git_repo"] or "(none)", disabled=True)
git_col2.text_input("Branch", value=trace_row["git_branch"] or "(none)", disabled=True)
git_col3.text_input("Working Directory", value=trace_row["working_dir"] or "(none)", disabled=True)
