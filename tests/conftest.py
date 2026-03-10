"""Shared pytest fixtures for the data layer tests."""
from __future__ import annotations

from unittest.mock import MagicMock

import pytest


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_experiment(experiment_id: str, name: str) -> MagicMock:
    exp = MagicMock()
    exp.experiment_id = experiment_id
    exp.name = name
    return exp


def _make_trace(
    request_id: str,
    experiment_id: str,
    timestamp_ms: int,
    execution_time_ms: int,
    status: str,
    token_usage: dict | None = None,
    request_metadata: dict | None = None,
) -> MagicMock:
    """Build a mock MLflow Trace object matching the real structure."""
    trace = MagicMock()
    trace.info = MagicMock()
    trace.info.request_id = request_id
    trace.info.experiment_id = experiment_id
    trace.info.timestamp_ms = timestamp_ms
    trace.info.execution_time_ms = execution_time_ms
    trace.info.status = status
    trace.info.token_usage = token_usage or {}
    trace.info.request_metadata = request_metadata or {}
    return trace


# ---------------------------------------------------------------------------
# Fixtures — experiments
# ---------------------------------------------------------------------------


@pytest.fixture()
def mock_client():
    """MlflowClient mock with two experiments and sample trace data."""
    client = MagicMock()
    client.search_experiments.return_value = [
        _make_experiment("1", "experiment-alpha"),
        _make_experiment("2", "experiment-beta"),
    ]
    return client


@pytest.fixture()
def mock_client_empty():
    """MlflowClient mock with no experiments and no traces."""
    client = MagicMock()
    client.search_experiments.return_value = []
    client.search_traces.return_value = []
    return client


# ---------------------------------------------------------------------------
# Fixtures — traces
# ---------------------------------------------------------------------------

# Timestamp: 2024-01-15 12:00:00 UTC → 1705320000000 ms
_TRACE_TS_MS = 1705320000000

_FULL_METADATA = {
    "mlflow.trace.session": "sess-001",
    "mlflow.traceInputs": "A" * 600,  # longer than 500 to test truncation
    "mlflow.traceOutputs": "B" * 600,
    "mlflow.source.git.repoURL": "https://github.com/test/repo",
    "mlflow.source.git.branch": "main",
    "mlflow.trace.working_directory": "/home/user/project",
}


@pytest.fixture()
def mock_client_with_traces():
    """MlflowClient mock with a single complete trace."""
    client = MagicMock()
    client.search_traces.return_value = [
        _make_trace(
            request_id="tr-abc123",
            experiment_id="5",
            timestamp_ms=_TRACE_TS_MS,
            execution_time_ms=12345,
            status="OK",
            token_usage={"input_tokens": 100, "output_tokens": 200, "total_tokens": 300},
            request_metadata=_FULL_METADATA,
        )
    ]
    return client


@pytest.fixture()
def mock_client_with_traces_no_metadata():
    """MlflowClient mock with a trace that has no token_usage or metadata."""
    client = MagicMock()
    client.search_traces.return_value = [
        _make_trace(
            request_id="tr-bare",
            experiment_id="5",
            timestamp_ms=_TRACE_TS_MS,
            execution_time_ms=5000,
            status="OK",
            token_usage=None,
            request_metadata=None,
        )
    ]
    return client


# Timestamps: 2024-01-10 = 1704844800000, 2024-01-15 = 1705320000000
_TS_OLDER_MS = 1704844800000
_TS_NEWER_MS = 1705320000000


@pytest.fixture()
def mock_client_with_two_traces():
    """MlflowClient mock with two traces at different timestamps."""
    client = MagicMock()
    client.search_traces.return_value = [
        _make_trace(
            request_id="tr-older",
            experiment_id="5",
            timestamp_ms=_TS_OLDER_MS,
            execution_time_ms=1000,
            status="OK",
        ),
        _make_trace(
            request_id="tr-newer",
            experiment_id="5",
            timestamp_ms=_TS_NEWER_MS,
            execution_time_ms=2000,
            status="OK",
        ),
    ]
    return client
