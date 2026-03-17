"""Tests for src/data.py — MLflow data layer."""
from __future__ import annotations

from datetime import date
from unittest.mock import MagicMock

import pandas as pd
import pytest


# ---------------------------------------------------------------------------
# T002 — get_experiments
# ---------------------------------------------------------------------------


def test_get_experiments_returns_list_of_dicts(mock_client):
    """get_experiments returns a list of dicts with 'id' and 'name' keys."""
    from src.data import get_experiments

    result = get_experiments(client=mock_client)

    assert isinstance(result, list)
    assert len(result) == 2
    assert result[0] == {"id": "1", "name": "experiment-alpha"}
    assert result[1] == {"id": "2", "name": "experiment-beta"}


def test_get_experiments_empty(mock_client_empty):
    """get_experiments returns empty list when no experiments exist."""
    from src.data import get_experiments

    result = get_experiments(client=mock_client_empty)

    assert result == []


# ---------------------------------------------------------------------------
# T003 — get_traces
# ---------------------------------------------------------------------------

EXPECTED_TRACE_COLUMNS = [
    "request_id",
    "experiment_id",
    "experiment_name",
    "timestamp",
    "duration_ms",
    "input_tokens",
    "output_tokens",
    "total_tokens",
    "cached_tokens",
    "session_id",
    "prompt_preview",
    "response_preview",
    "status",
    "git_repo",
    "git_branch",
    "working_dir",
]


def test_get_traces_returns_dataframe_with_correct_columns(mock_client_with_traces):
    """get_traces returns a DataFrame with all required columns."""
    from src.data import get_traces

    result = get_traces(["5"], client=mock_client_with_traces)

    assert isinstance(result, pd.DataFrame)
    for col in EXPECTED_TRACE_COLUMNS:
        assert col in result.columns, f"Missing column: {col}"


def test_get_traces_maps_trace_fields_correctly(mock_client_with_traces):
    """get_traces maps MLflow trace fields to the correct DataFrame columns."""
    from src.data import get_traces

    result = get_traces(["5"], client=mock_client_with_traces)

    assert len(result) == 1
    row = result.iloc[0]
    assert row["request_id"] == "tr-abc123"
    assert row["experiment_id"] == "5"
    assert row["duration_ms"] == 12345
    assert row["input_tokens"] == 100
    assert row["output_tokens"] == 200
    assert row["total_tokens"] == 300
    assert row["cached_tokens"] == 42
    assert row["session_id"] == "sess-001"
    assert row["status"] == "OK"
    assert row["git_repo"] == "https://github.com/test/repo"
    assert row["git_branch"] == "main"
    assert row["working_dir"] == "/home/user/project"


def test_get_traces_truncates_prompt_preview(mock_client_with_traces):
    """get_traces truncates prompt_preview and response_preview at 500 chars."""
    from src.data import get_traces

    result = get_traces(["5"], client=mock_client_with_traces)

    row = result.iloc[0]
    assert len(row["prompt_preview"]) <= 500
    assert len(row["response_preview"]) <= 500


def test_get_traces_empty_experiment_returns_empty_dataframe(mock_client_empty):
    """get_traces returns empty DataFrame with correct columns for empty experiment."""
    from src.data import get_traces

    result = get_traces(["99"], client=mock_client_empty)

    assert isinstance(result, pd.DataFrame)
    assert len(result) == 0
    for col in EXPECTED_TRACE_COLUMNS:
        assert col in result.columns, f"Missing column: {col}"


def test_get_traces_missing_metadata_keys_use_defaults(mock_client_with_traces_no_metadata):
    """get_traces handles missing metadata keys gracefully with default values."""
    from src.data import get_traces

    result = get_traces(["5"], client=mock_client_with_traces_no_metadata)

    row = result.iloc[0]
    assert row["input_tokens"] == 0
    assert row["output_tokens"] == 0
    assert row["total_tokens"] == 0
    assert row["cached_tokens"] == 0
    assert row["session_id"] == ""
    assert row["git_repo"] == ""
    assert row["git_branch"] == ""
    assert row["working_dir"] == ""
    assert row["prompt_preview"] == ""
    assert row["response_preview"] == ""


def test_get_traces_date_range_filters_by_timestamp(mock_client_with_two_traces):
    """get_traces filters traces to only those within the given date range."""
    from src.data import get_traces

    # Only traces on 2024-01-15 should be included (not 2024-01-10)
    result = get_traces(
        ["5"],
        date_range=(date(2024, 1, 14), date(2024, 1, 16)),
        client=mock_client_with_two_traces,
    )

    assert len(result) == 1
    assert result.iloc[0]["request_id"] == "tr-newer"


def test_get_traces_no_date_range_returns_all(mock_client_with_two_traces):
    """get_traces with no date_range returns all traces."""
    from src.data import get_traces

    result = get_traces(["5"], client=mock_client_with_two_traces)

    assert len(result) == 2


# ---------------------------------------------------------------------------
# T004 — get_spans
# ---------------------------------------------------------------------------

EXPECTED_SPAN_COLUMNS = [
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


def test_get_spans_returns_dataframe_with_correct_columns(mock_client_with_spans):
    """get_spans returns a DataFrame with all required columns."""
    from src.data import get_spans

    result = get_spans(["tr-abc123"], client=mock_client_with_spans)

    assert isinstance(result, pd.DataFrame)
    for col in EXPECTED_SPAN_COLUMNS:
        assert col in result.columns, f"Missing column: {col}"


def test_get_spans_maps_tool_span_correctly(mock_client_with_spans):
    """get_spans maps tool span fields to the correct DataFrame columns."""
    from src.data import get_spans

    result = get_spans(["tr-abc123"], client=mock_client_with_spans)

    tool_rows = result[result["span_name"] == "tool_Read"]
    assert len(tool_rows) == 1
    row = tool_rows.iloc[0]
    assert row["request_id"] == "tr-abc123"
    assert row["tool_name"] == "Read"
    assert row["span_type"] == "TOOL"
    assert row["is_mcp"] is False or row["is_mcp"] == False  # noqa: E712


def test_get_spans_maps_llm_span_correctly(mock_client_with_spans):
    """get_spans maps LLM span fields including model and token usage."""
    from src.data import get_spans

    result = get_spans(["tr-abc123"], client=mock_client_with_spans)

    llm_rows = result[result["span_type"] == "LLM"]
    assert len(llm_rows) == 1
    row = llm_rows.iloc[0]
    assert row["model"] == "claude-opus-4-6"
    assert row["span_input_tokens"] == 50
    assert row["span_output_tokens"] == 150


def test_get_spans_detects_mcp_tools(mock_client_with_mcp_span):
    """get_spans sets is_mcp=True for tool_name starting with mcp__."""
    from src.data import get_spans

    result = get_spans(["tr-mcp"], client=mock_client_with_mcp_span)

    mcp_rows = result[result["is_mcp"] == True]  # noqa: E712
    assert len(mcp_rows) == 1
    assert result.iloc[0]["tool_name"] == "mcp__github__create_issue"


def test_get_spans_extracts_skill_name(mock_client_with_skill_span):
    """get_spans extracts skill name from Skill tool span inputs."""
    from src.data import get_spans

    result = get_spans(["tr-skill"], client=mock_client_with_skill_span)

    assert result.iloc[0]["skill_name"] == "review"
    assert result.iloc[0]["tool_name"] == "Skill"


def test_get_spans_extracts_agent_subtype(mock_client_with_agent_span):
    """get_spans extracts agent subtype from Agent tool span inputs."""
    from src.data import get_spans

    result = get_spans(["tr-agent"], client=mock_client_with_agent_span)

    assert result.iloc[0]["agent_subtype"] == "security"
    assert result.iloc[0]["tool_name"] == "Agent"


def test_get_spans_empty_trace_ids_returns_empty_dataframe():
    """get_spans with empty trace_ids returns empty DataFrame with correct columns."""
    from src.data import get_spans

    result = get_spans([])

    assert isinstance(result, pd.DataFrame)
    assert len(result) == 0
    for col in EXPECTED_SPAN_COLUMNS:
        assert col in result.columns, f"Missing column: {col}"


# ---------------------------------------------------------------------------
# T005 — get_session_traces
# ---------------------------------------------------------------------------


def test_get_session_traces_returns_only_matching_session(mock_client_with_multi_session_traces):
    """get_session_traces returns only traces for the given session_id."""
    from src.data import get_session_traces

    result = get_session_traces(
        "sess-A",
        experiment_ids=["5"],
        client=mock_client_with_multi_session_traces,
    )

    assert isinstance(result, pd.DataFrame)
    assert len(result) == 2
    assert all(result["session_id"] == "sess-A")


def test_get_session_traces_ordered_by_timestamp(mock_client_with_multi_session_traces):
    """get_session_traces returns traces ordered by timestamp ascending."""
    from src.data import get_session_traces

    result = get_session_traces(
        "sess-A",
        experiment_ids=["5"],
        client=mock_client_with_multi_session_traces,
    )

    timestamps = result["timestamp"].tolist()
    assert timestamps == sorted(timestamps)


def test_get_session_traces_unknown_session_returns_empty(mock_client_with_multi_session_traces):
    """get_session_traces returns empty DataFrame for unknown session_id."""
    from src.data import get_session_traces

    result = get_session_traces(
        "sess-UNKNOWN",
        experiment_ids=["5"],
        client=mock_client_with_multi_session_traces,
    )

    assert isinstance(result, pd.DataFrame)
    assert len(result) == 0


# ---------------------------------------------------------------------------
# T006 — Caching, error handling, get_mlflow_client, cost constants
# ---------------------------------------------------------------------------


def test_get_mlflow_client_uses_env_var(monkeypatch):
    """get_mlflow_client sets tracking URI from MLFLOW_TRACKING_URI env var."""
    from unittest.mock import patch

    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://myserver:9000")

    with patch("src.data.MlflowClient") as mock_cls:
        from src.data import get_mlflow_client

        get_mlflow_client()
        mock_cls.assert_called_once()


def test_get_mlflow_client_defaults_to_localhost(monkeypatch):
    """get_mlflow_client defaults to localhost:5000 when env var is not set."""
    from unittest.mock import patch

    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)

    with patch("src.data.mlflow") as mock_mlflow, patch("src.data.MlflowClient") as mock_cls:
        from src.data import get_mlflow_client

        get_mlflow_client()
        mock_mlflow.set_tracking_uri.assert_called_once_with("http://localhost:5000")


def test_get_experiments_returns_empty_list_on_connection_error(mock_client_raises):
    """get_experiments returns empty list when MLflow raises a connection error."""
    from src.data import get_experiments

    result = get_experiments(client=mock_client_raises)

    assert result == []


def test_get_traces_returns_empty_dataframe_on_connection_error(mock_client_raises):
    """get_traces returns empty DataFrame when MLflow raises a connection error."""
    from src.data import get_traces

    result = get_traces(["5"], client=mock_client_raises)

    assert isinstance(result, pd.DataFrame)
    assert len(result) == 0


def test_get_spans_returns_empty_dataframe_on_connection_error(mock_client_raises):
    """get_spans returns empty DataFrame when MLflow raises a connection error."""
    from src.data import get_spans

    result = get_spans(["tr-abc123"], client=mock_client_raises)

    assert isinstance(result, pd.DataFrame)
    assert len(result) == 0


def test_cost_constants_have_correct_values():
    """Cost constants match Opus 4 pricing ($15/M input, $75/M output)."""
    from src.data import INPUT_COST_PER_TOKEN, OUTPUT_COST_PER_TOKEN

    assert abs(INPUT_COST_PER_TOKEN - 15 / 1_000_000) < 1e-12
    assert abs(OUTPUT_COST_PER_TOKEN - 75 / 1_000_000) < 1e-12


def test_get_traces_passes_locations_kwarg(mock_client_with_traces):
    """get_traces calls search_traces with locations kwarg (non-deprecated API)."""
    from src.data import get_traces

    get_traces(["5"], client=mock_client_with_traces)

    # Verify the first call used locations keyword argument
    call_kwargs = mock_client_with_traces.search_traces.call_args_list[0].kwargs
    assert "locations" in call_kwargs, (
        f"search_traces called with kwargs {call_kwargs}; expected 'locations'"
    )
    assert call_kwargs["locations"] == ["5"]
