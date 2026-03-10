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
    "timestamp",
    "duration_ms",
    "input_tokens",
    "output_tokens",
    "total_tokens",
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
