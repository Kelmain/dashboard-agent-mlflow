"""Skills & Agents analysis page for the Claude Code MLflow Trace Dashboard."""
from __future__ import annotations

import plotly.express as px
import streamlit as st

from src.cached_data import get_spans_cached, get_traces_cached
from src.sidebar import render_sidebar

st.set_page_config(page_title="Skills & Agents", layout="wide")
render_sidebar()
st.title("Skills & Agents")

# ---------------------------------------------------------------------------
# Load data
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

span_df = get_spans_cached(tuple(traces_df["request_id"].tolist()))
tool_spans = span_df[span_df["span_type"] == "TOOL"]

if tool_spans.empty:
    st.info("No tool spans found for the selected traces.")
    st.stop()

# ---------------------------------------------------------------------------
# Section 1: Skill invocations
# ---------------------------------------------------------------------------

st.subheader("Skill Invocations")

skill_spans = tool_spans[tool_spans["tool_name"] == "Skill"].copy()

if skill_spans.empty:
    st.info("No Skill invocations recorded yet.")
else:
    skill_table = skill_spans[["skill_name", "request_id"]].copy()
    skill_table["skill_name"] = skill_table["skill_name"].fillna("(unknown)")
    skill_table = skill_table.rename(
        columns={"skill_name": "Skill", "request_id": "Trace ID"}
    )
    st.dataframe(skill_table, width="stretch", hide_index=True)

# ---------------------------------------------------------------------------
# Section 2: Agent subtype distribution
# ---------------------------------------------------------------------------

st.subheader("Agent Subtype Distribution")

agent_spans = tool_spans[tool_spans["tool_name"] == "Agent"].copy()

if agent_spans.empty:
    st.info("No Agent invocations recorded yet.")
else:
    subtype_counts = (
        agent_spans["agent_subtype"]
        .fillna("(unknown)")
        .value_counts()
        .reset_index()
    )
    subtype_counts.columns = ["subtype", "count"]

    fig_agent = px.pie(
        subtype_counts,
        names="subtype",
        values="count",
        hole=0.4,
        labels={"subtype": "Agent Subtype", "count": "Calls"},
    )
    st.plotly_chart(fig_agent, width="stretch")

# ---------------------------------------------------------------------------
# Section 3: Agent delegation details
# ---------------------------------------------------------------------------

st.subheader("Agent Delegation Details")

if agent_spans.empty:
    st.info("No Agent invocations recorded yet.")
else:
    detail_table = agent_spans[["agent_subtype", "span_name", "request_id"]].copy()
    detail_table["agent_subtype"] = detail_table["agent_subtype"].fillna("(unknown)")
    detail_table["span_name"] = detail_table["span_name"].str[:80]
    detail_table = detail_table.rename(
        columns={
            "agent_subtype": "Subtype",
            "span_name": "Description",
            "request_id": "Parent Trace",
        }
    )
    st.dataframe(detail_table, width="stretch", hide_index=True)

# ---------------------------------------------------------------------------
# Section 4: MCP Tools
# ---------------------------------------------------------------------------

st.subheader("MCP Tools")

mcp_spans = tool_spans[tool_spans["is_mcp"] == True]  # noqa: E712

if mcp_spans.empty:
    st.info("No MCP tool calls recorded yet.")
else:
    mcp_freq = mcp_spans["tool_name"].value_counts().reset_index()
    mcp_freq.columns = ["tool_name", "count"]

    fig_mcp = px.bar(
        mcp_freq,
        x="count",
        y="tool_name",
        orientation="h",
        labels={"tool_name": "MCP Tool", "count": "Calls"},
        text_auto=True,
    )
    fig_mcp.update_layout(height=max(300, len(mcp_freq) * 28), yaxis_title=None)
    st.plotly_chart(fig_mcp, width="stretch")
