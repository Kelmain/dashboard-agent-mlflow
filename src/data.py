"""MLflow data layer for the trace dashboard."""
from __future__ import annotations

import logging
import os
from datetime import UTC, date, datetime

import mlflow
import pandas as pd
from mlflow import MlflowClient

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

INPUT_COST_PER_TOKEN = 15 / 1_000_000
OUTPUT_COST_PER_TOKEN = 75 / 1_000_000

_DEFAULT_TRACKING_URI = "http://localhost:5000"

_TRACE_COLUMNS = [
    "request_id",
    "experiment_id",
    "experiment_name",
    "timestamp",
    "duration_ms",
    "input_tokens",
    "output_tokens",
    "total_tokens",
    "cached_tokens",
    "cache_creation_tokens",
    "session_id",
    "prompt_preview",
    "response_preview",
    "status",
    "git_repo",
    "git_branch",
    "working_dir",
    "input_cost",
    "output_cost",
    "total_cost",
]

_SPAN_COLUMNS = [
    "request_id",
    "span_name",
    "span_type",
    "tool_name",
    "model",
    "span_input_tokens",
    "span_output_tokens",
    "parent_id",
    "status",
    "is_mcp",
    "skill_name",
    "agent_subtype",
    "start_time_ns",
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _empty_traces_df() -> pd.DataFrame:
    return pd.DataFrame(columns=_TRACE_COLUMNS)


def _empty_spans_df() -> pd.DataFrame:
    return pd.DataFrame(columns=_SPAN_COLUMNS)


def _ts_ms_to_datetime(ts_ms: int) -> datetime:
    """Convert millisecond timestamp to UTC datetime."""
    return datetime.fromtimestamp(ts_ms / 1000.0, tz=UTC)


def _preview(text: str, max_len: int = 500) -> str:
    """Truncate text to max_len characters."""
    return text[:max_len] if text else ""


class _SpanTokenUsage:
    """Per-call API token usage extracted from LLM span messages."""

    __slots__ = ("cache_create", "cache_read", "input_tokens", "output_tokens")

    def __init__(self) -> None:
        self.input_tokens = 0
        self.output_tokens = 0
        self.cache_read = 0
        self.cache_create = 0

    @property
    def has_data(self) -> bool:
        return bool(self.input_tokens or self.output_tokens or self.cache_read or self.cache_create)

    @property
    def total(self) -> int:
        return self.input_tokens + self.output_tokens + self.cache_read + self.cache_create


def _extract_span_token_usage(trace) -> _SpanTokenUsage:
    """Extract per-call API token usage from LLM span message usage fields.

    In Claude Code traces the Anthropic API ``usage`` dict is stored on
    each assistant message inside LLM span inputs.  This contains the
    real billing breakdown: ``input_tokens`` (non-cached),
    ``cache_read_input_tokens``, ``cache_creation_input_tokens``, and
    ``output_tokens``.

    Messages are deduplicated by ID to avoid double-counting across spans.
    """
    result = _SpanTokenUsage()
    seen_msg_ids: set[str] = set()

    data = getattr(trace, "data", None)
    if data is None:
        return result
    spans = getattr(data, "spans", None) or []

    for span in spans:
        if str(getattr(span, "span_type", "")) not in ("LLM", "SpanType.LLM"):
            continue
        messages = (getattr(span, "inputs", None) or {}).get("messages", [])
        for msg in messages:
            if not isinstance(msg, dict) or "usage" not in msg:
                continue
            msg_id = msg.get("id")
            if not msg_id:
                continue  # skip messages without ID — can't deduplicate
            if msg_id in seen_msg_ids:
                continue
            seen_msg_ids.add(msg_id)
            usage = msg["usage"]
            result.input_tokens += usage.get("input_tokens", 0)
            result.output_tokens += usage.get("output_tokens", 0)
            result.cache_read += usage.get("cache_read_input_tokens", 0)
            result.cache_create += usage.get("cache_creation_input_tokens", 0)

    return result


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def get_mlflow_client() -> MlflowClient:
    """Create an MlflowClient configured from the environment.

    Uses the MLFLOW_TRACKING_URI environment variable if set, otherwise
    defaults to http://localhost:5000.

    Returns:
        Configured MlflowClient instance.
    """
    tracking_uri = os.environ.get("MLFLOW_TRACKING_URI", _DEFAULT_TRACKING_URI)
    mlflow.set_tracking_uri(tracking_uri)
    return MlflowClient()


def get_experiments(client: MlflowClient | None = None) -> list[dict]:
    """Return all MLflow experiments as a list of id/name dicts.

    Args:
        client: MlflowClient to use. If None, a default client is created.

    Returns:
        List of dicts with 'id' and 'name' keys. Empty list on connection error.
    """
    if client is None:
        client = get_mlflow_client()
    try:
        experiments = client.search_experiments()
        return [{"id": exp.experiment_id, "name": exp.name} for exp in experiments]
    except Exception:
        logger.exception("Failed to fetch experiments from MLflow")
        return []


def _trace_to_row(trace, ts: datetime, id_to_name: dict[str, str]) -> dict:
    """Convert a single MLflow trace into a flat dict for the DataFrame."""
    info = trace.info
    token_usage = info.token_usage or {}
    meta = info.request_metadata or {}
    cost = info.cost if hasattr(info, "cost") and info.cost else None

    # Prefer per-call API usage from span messages (accurate billing
    # breakdown) over MLflow's opaque token_usage aggregation.
    span_usage = _extract_span_token_usage(trace)
    if span_usage.has_data:
        input_tokens = span_usage.input_tokens
        output_tokens = span_usage.output_tokens
        cached_tokens = span_usage.cache_read
        cache_creation_tokens = span_usage.cache_create
        total_tokens = span_usage.total
    else:
        input_tokens = token_usage.get("input_tokens", 0)
        output_tokens = token_usage.get("output_tokens", 0)
        total_tokens = token_usage.get("total_tokens", 0)
        cached_tokens = token_usage.get("cache_read_input_tokens", 0)
        cache_creation_tokens = token_usage.get("cache_creation_input_tokens", 0)

    return {
        "request_id": info.request_id,
        "experiment_id": info.experiment_id,
        "experiment_name": id_to_name.get(info.experiment_id, info.experiment_id),
        "timestamp": ts,
        "duration_ms": info.execution_time_ms,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": total_tokens,
        "cached_tokens": cached_tokens,
        "cache_creation_tokens": cache_creation_tokens,
        "session_id": meta.get("mlflow.trace.session", ""),
        "prompt_preview": _preview(meta.get("mlflow.traceInputs", "")),
        "response_preview": _preview(meta.get("mlflow.traceOutputs", "")),
        "status": str(info.status),
        "git_repo": meta.get("mlflow.source.git.repoURL", ""),
        "git_branch": meta.get("mlflow.source.git.branch", ""),
        "working_dir": meta.get("mlflow.trace.working_directory", ""),
        "input_cost": cost.get("input_cost") if cost else None,
        "output_cost": cost.get("output_cost") if cost else None,
        "total_cost": cost.get("total_cost") if cost else None,
    }


def get_traces(
    experiment_ids: list[str],
    date_range: tuple[date, date] | None = None,
    client: MlflowClient | None = None,
) -> pd.DataFrame:
    """Fetch traces for the given experiments and return a flat DataFrame.

    Args:
        experiment_ids: List of MLflow experiment ID strings.
        date_range: Optional (start_date, end_date) inclusive filter on timestamp.
        client: MlflowClient to use. If None, a default client is created.

    Returns:
        DataFrame with columns defined in _TRACE_COLUMNS. Empty DataFrame
        (with correct columns) when no traces exist or on connection error.
    """
    if client is None:
        client = get_mlflow_client()

    if not experiment_ids:
        return _empty_traces_df()

    # Build experiment ID → name mapping
    id_to_name: dict[str, str] = {}
    try:
        for exp in client.search_experiments():
            id_to_name[exp.experiment_id] = exp.name
    except Exception:
        pass  # Fall back to showing IDs if lookup fails

    try:
        raw_traces: list = []
        page_token = None
        while True:
            page = client.search_traces(
                locations=experiment_ids,
                page_token=page_token,
            )
            raw_traces.extend(page)
            page_token = page.token if hasattr(page, "token") else None
            if not page_token:
                break
    except Exception:
        logger.exception("Failed to fetch traces from MLflow")
        return _empty_traces_df()

    if not raw_traces:
        return _empty_traces_df()

    rows = []
    for trace in raw_traces:
        info = trace.info
        ts = _ts_ms_to_datetime(info.timestamp_ms)

        # Date range filter
        if date_range is not None:
            start, end = date_range
            trace_date = ts.date()
            if not (start <= trace_date <= end):
                continue

        rows.append(_trace_to_row(trace, ts, id_to_name))

    if not rows:
        return _empty_traces_df()

    return pd.DataFrame(rows, columns=_TRACE_COLUMNS)


def get_spans(
    trace_ids: list[str],
    client: MlflowClient | None = None,
) -> pd.DataFrame:
    """Fetch spans for the given trace IDs and return a flat DataFrame.

    Args:
        trace_ids: List of MLflow trace request_id strings.
        client: MlflowClient to use. If None, a default client is created.

    Returns:
        DataFrame with columns defined in _SPAN_COLUMNS. Empty DataFrame on
        connection error or when trace_ids is empty.
    """
    if client is None:
        client = get_mlflow_client()

    rows = []
    for trace_id in trace_ids:
        try:
            trace = client.get_trace(trace_id)
        except Exception:
            logger.exception("Failed to fetch trace %s from MLflow", trace_id)
            continue

        if trace is None or trace.data is None:
            continue
        spans = trace.data.spans or []
        for span in spans:
            attrs = span.attributes or {}
            tool_name = attrs.get("tool_name", "")
            is_mcp = tool_name.startswith("mcp__")

            # Skill name: from inputs if this is a Skill tool span
            skill_name = ""
            agent_subtype = ""
            span_inputs = span.inputs or {}
            if isinstance(span_inputs, dict):
                skill_name = span_inputs.get("skill", "")
                agent_subtype = span_inputs.get("subagent_type", "")

            # Token usage from LLM span attributes
            token_usage = attrs.get("mlflow.chat.tokenUsage") or {}
            span_input_tokens = token_usage.get("input_tokens", 0)
            span_output_tokens = token_usage.get("output_tokens", 0)

            rows.append(
                {
                    "request_id": trace_id,
                    "span_name": span.name,
                    "span_type": str(span.span_type),
                    "tool_name": tool_name,
                    "model": attrs.get("model", ""),
                    "span_input_tokens": span_input_tokens,
                    "span_output_tokens": span_output_tokens,
                    "parent_id": span.parent_id,
                    "status": str(span.status),
                    "is_mcp": is_mcp,
                    "skill_name": skill_name,
                    "agent_subtype": agent_subtype,
                    "start_time_ns": attrs.get("mlflow.spanStartTimeNs", 0),
                }
            )

    if not rows:
        return _empty_spans_df()

    return pd.DataFrame(rows, columns=_SPAN_COLUMNS)


def get_token_usage_by_tool(spans_df: pd.DataFrame) -> pd.DataFrame:
    """Attribute LLM token usage to the tools each LLM call produced.

    In a Claude Code trace, the pattern is: tools execute, then an LLM call
    processes their results and decides the next tools. This function attributes
    each LLM call's tokens to the tool calls that follow it (until the next
    LLM call), split evenly across those tools.

    Args:
        spans_df: DataFrame from get_spans() with span data.

    Returns:
        DataFrame with columns: tool_name, input_tokens, output_tokens, call_count.
    """
    if spans_df.empty:
        return pd.DataFrame(columns=["tool_name", "input_tokens", "output_tokens", "call_count"])

    records: list[dict] = []

    for _trace_id, group in spans_df.groupby("request_id"):
        ordered = group.sort_values("start_time_ns").reset_index(drop=True)

        # Walk through spans: collect LLM tokens, then attribute to following tools
        pending_input = 0
        pending_output = 0
        pending_tools: list[str] = []

        for _, row in ordered.iterrows():
            if row["span_type"] == "LLM":
                # Attribute previous LLM's tokens to accumulated tools
                if pending_tools and (pending_input > 0 or pending_output > 0):
                    share = len(pending_tools)
                    for tool in pending_tools:
                        records.append({
                            "tool_name": tool,
                            "input_tokens": pending_input / share,
                            "output_tokens": pending_output / share,
                        })
                # Start new accumulation with this LLM's tokens
                pending_input = row["span_input_tokens"]
                pending_output = row["span_output_tokens"]
                pending_tools = []
            elif row["span_type"] == "TOOL" and row["tool_name"]:
                pending_tools.append(row["tool_name"])

        # Attribute last LLM's tokens to remaining tools
        if pending_tools and (pending_input > 0 or pending_output > 0):
            share = len(pending_tools)
            for tool in pending_tools:
                records.append({
                    "tool_name": tool,
                    "input_tokens": pending_input / share,
                    "output_tokens": pending_output / share,
                })

    if not records:
        return pd.DataFrame(columns=["tool_name", "input_tokens", "output_tokens", "call_count"])

    df = pd.DataFrame(records)
    result = df.groupby("tool_name").agg(
        input_tokens=("input_tokens", "sum"),
        output_tokens=("output_tokens", "sum"),
        call_count=("tool_name", "count"),
    ).reset_index()
    result["total_tokens"] = result["input_tokens"] + result["output_tokens"]
    return result.sort_values("total_tokens", ascending=False).reset_index(drop=True)


def get_session_traces(
    session_id: str,
    experiment_ids: list[str] | None = None,
    client: MlflowClient | None = None,
) -> pd.DataFrame:
    """Return all traces for a session, ordered by timestamp.

    Args:
        session_id: The session identifier to filter by.
        experiment_ids: Experiments to search; if None uses all experiments.
        client: MlflowClient to use. If None, a default client is created.

    Returns:
        DataFrame with the same columns as get_traces(), ordered by timestamp.
        Empty DataFrame when no traces match or on connection error.
    """
    if client is None:
        client = get_mlflow_client()

    if experiment_ids is None:
        exps = get_experiments(client=client)
        experiment_ids = [e["id"] for e in exps]

    df = get_traces(experiment_ids=experiment_ids, client=client)

    if df.empty:
        return df

    filtered = df[df["session_id"] == session_id].copy()
    return filtered.sort_values("timestamp").reset_index(drop=True)
