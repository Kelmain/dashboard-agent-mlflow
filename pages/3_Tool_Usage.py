"""Tool Usage analysis page for the Claude Code MLflow Trace Dashboard."""
from __future__ import annotations

import plotly.express as px
import streamlit as st

from src.cached_data import get_spans_cached, get_traces_cached
from src.data import INPUT_COST_PER_TOKEN, OUTPUT_COST_PER_TOKEN, get_token_usage_by_tool
from src.sidebar import render_sidebar

st.set_page_config(page_title="Tool Usage", layout="wide")
render_sidebar()
st.title("Tool Usage")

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

tool_spans = span_df[span_df["span_type"] == "TOOL"].copy()

if tool_spans.empty:
    st.info("No tool spans found for the selected traces.")
    st.stop()

# Enrich generic tool names with specific skill/agent names
# "Skill" → "Skill:review", "Agent" → "Agent:security"
mask_skill = (tool_spans["tool_name"] == "Skill") & (tool_spans["skill_name"] != "")
tool_spans.loc[mask_skill, "tool_name"] = "Skill:" + tool_spans.loc[mask_skill, "skill_name"]

mask_agent = (tool_spans["tool_name"] == "Agent") & (tool_spans["agent_subtype"] != "")
tool_spans.loc[mask_agent, "tool_name"] = "Agent:" + tool_spans.loc[mask_agent, "agent_subtype"]

# ---------------------------------------------------------------------------
# Chart 1: Tool frequency
# ---------------------------------------------------------------------------

st.subheader("Tool Frequency")

freq = tool_spans["tool_name"].value_counts().reset_index()
freq.columns = ["tool_name", "count"]
freq = freq.sort_values("count", ascending=True)

fig_freq = px.bar(
    freq,
    x="count",
    y="tool_name",
    orientation="h",
    labels={"tool_name": "Tool", "count": "Calls"},
    text_auto=True,
)
fig_freq.update_layout(height=max(300, len(freq) * 28), yaxis_title=None)
st.plotly_chart(fig_freq, width="stretch")

# ---------------------------------------------------------------------------
# Chart 2: Token usage by tool
# ---------------------------------------------------------------------------

st.subheader("Token Usage by Tool")
st.caption(
    "LLM token costs attributed to the tool calls each LLM turn produced, "
    "split evenly when multiple tools are called in one turn."
)

# Enrich span_df with specific skill/agent names for token attribution too
enriched_span_df = span_df.copy()
_sk = (enriched_span_df["tool_name"] == "Skill") & (enriched_span_df["skill_name"] != "")
enriched_span_df.loc[_sk, "tool_name"] = "Skill:" + enriched_span_df.loc[_sk, "skill_name"]
_ag = (enriched_span_df["tool_name"] == "Agent") & (enriched_span_df["agent_subtype"] != "")
enriched_span_df.loc[_ag, "tool_name"] = "Agent:" + enriched_span_df.loc[_ag, "agent_subtype"]

token_by_tool = get_token_usage_by_tool(enriched_span_df)

if not token_by_tool.empty:
    token_by_tool = token_by_tool.sort_values("total_tokens", ascending=True)

    fig_tokens = px.bar(
        token_by_tool,
        x="total_tokens",
        y="tool_name",
        orientation="h",
        color_discrete_sequence=["#636EFA"],
        labels={"tool_name": "Tool", "total_tokens": "Total Tokens"},
        text_auto=True,
    )
    fig_tokens.update_layout(
        height=max(300, len(token_by_tool) * 28), yaxis_title=None
    )
    st.plotly_chart(fig_tokens, width="stretch")

    # Cost and detail table
    display = token_by_tool.sort_values("total_tokens", ascending=False).copy()
    display["input_cost"] = display["input_tokens"] * INPUT_COST_PER_TOKEN
    display["output_cost"] = display["output_tokens"] * OUTPUT_COST_PER_TOKEN
    display["total_cost"] = display["input_cost"] + display["output_cost"]
    display["avg_tokens_per_call"] = (display["total_tokens"] / display["call_count"]).round(0).astype(int)

    st.dataframe(
        display[["tool_name", "call_count", "input_tokens", "output_tokens",
                 "total_tokens", "avg_tokens_per_call", "total_cost"]]
        .rename(columns={
            "tool_name": "Tool",
            "call_count": "Calls",
            "input_tokens": "Input Tokens",
            "output_tokens": "Output Tokens",
            "total_tokens": "Total Tokens",
            "avg_tokens_per_call": "Avg Tokens/Call",
            "total_cost": "Est. Cost ($)",
        }),
        width="stretch",
        hide_index=True,
    )
else:
    st.info("No token attribution data available.")

# ---------------------------------------------------------------------------
# Chart 3: Tool usage over time (top 5 + Other)
# ---------------------------------------------------------------------------

st.subheader("Tool Usage Over Time")

# Join with traces to get timestamps
merged = tool_spans.merge(traces_df[["request_id", "timestamp"]], on="request_id", how="left")
merged["day"] = merged["timestamp"].dt.normalize()

top5 = tool_spans["tool_name"].value_counts().head(5).index.tolist()
merged["tool_group"] = merged["tool_name"].where(merged["tool_name"].isin(top5), other="Other")

time_df = merged.groupby(["day", "tool_group"]).size().reset_index(name="count")

fig_time = px.area(
    time_df,
    x="day",
    y="count",
    color="tool_group",
    labels={"day": "Date", "count": "Calls", "tool_group": "Tool"},
)
st.plotly_chart(fig_time, width="stretch")

# ---------------------------------------------------------------------------
# Chart 3: Tool profile by experiment
# ---------------------------------------------------------------------------

st.subheader("Tool Profile by Experiment")

exp_merged = tool_spans.merge(
    traces_df[["request_id", "experiment_name"]],
    on="request_id",
    how="left",
)
exp_tool_counts = (
    exp_merged.groupby(["experiment_name", "tool_name"])
    .size()
    .reset_index(name="count")
)

fig_exp = px.bar(
    exp_tool_counts,
    x="experiment_name",
    y="count",
    color="tool_name",
    barmode="group",
    labels={"experiment_name": "Experiment", "count": "Calls", "tool_name": "Tool"},
)
st.plotly_chart(fig_exp, width="stretch")

# ---------------------------------------------------------------------------
# Chart 4: Tool categories
# ---------------------------------------------------------------------------

st.subheader("Tool Categories")

NAVIGATION = {"Read", "Glob", "Grep", "ToolSearch"}
EDITING = {"Edit", "Write"}
EXECUTION = {"Bash"}
AI_DELEGATION = {"Agent", "Skill", "AskUserQuestion"}
TASK_MANAGEMENT = {"TaskCreate", "TaskUpdate", "TaskList"}


def categorize_tool(row: object) -> str:
    """Return the category for a tool span row."""
    if row["is_mcp"]:
        return "MCP"
    name = row["tool_name"]
    if name in NAVIGATION:
        return "Navigation"
    if name in EDITING:
        return "Editing"
    if name in EXECUTION:
        return "Execution"
    if name in AI_DELEGATION:
        return "AI/Delegation"
    if name in TASK_MANAGEMENT:
        return "Task Management"
    return "Other"


tool_spans_copy = tool_spans.copy()
tool_spans_copy["category"] = tool_spans_copy.apply(categorize_tool, axis=1)
cat_counts = tool_spans_copy["category"].value_counts().reset_index()
cat_counts.columns = ["category", "count"]

fig_cat = px.pie(
    cat_counts,
    names="category",
    values="count",
    hole=0.4,
)
st.plotly_chart(fig_cat, width="stretch")
