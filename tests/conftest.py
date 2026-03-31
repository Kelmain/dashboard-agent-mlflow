"""Shared pytest fixtures for the data layer tests."""
from __future__ import annotations

from unittest.mock import MagicMock

import pytest

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


class FakePagedList(list):
    """Mimics mlflow.store.entities.paged_list.PagedList with a token attribute."""

    def __init__(self, items: list, token: str | None = None):
        super().__init__(items)
        self.token = token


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
    cost: dict | None = None,
    spans: list | None = None,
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
    trace.info.cost = cost
    trace.data = MagicMock()
    trace.data.spans = spans or []
    return trace


def _add_default_experiments(client: MagicMock) -> None:
    """Add a default search_experiments return value with experiment '5'."""
    client.search_experiments.return_value = [
        _make_experiment("5", "test-project"),
    ]


# ---------------------------------------------------------------------------
# Fixtures — experiments
# ---------------------------------------------------------------------------


@pytest.fixture
def mock_client():
    """MlflowClient mock with two experiments and sample trace data."""
    client = MagicMock()
    client.search_experiments.return_value = [
        _make_experiment("1", "experiment-alpha"),
        _make_experiment("2", "experiment-beta"),
    ]
    return client


@pytest.fixture
def mock_client_empty():
    """MlflowClient mock with no experiments and no traces."""
    client = MagicMock()
    client.search_experiments.return_value = []
    client.search_traces.return_value = FakePagedList([])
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


@pytest.fixture
def mock_client_with_traces():
    """MlflowClient mock with a single complete trace."""
    client = MagicMock()
    _add_default_experiments(client)
    client.search_traces.return_value = FakePagedList([
        _make_trace(
            request_id="tr-abc123",
            experiment_id="5",
            timestamp_ms=_TRACE_TS_MS,
            execution_time_ms=12345,
            status="OK",
            token_usage={"input_tokens": 100, "output_tokens": 200, "total_tokens": 300, "cache_read_input_tokens": 42},
            request_metadata=_FULL_METADATA,
        )
    ])
    return client


@pytest.fixture
def mock_client_with_cost_traces():
    """MlflowClient mock with a trace that includes MLflow-tracked cost."""
    client = MagicMock()
    _add_default_experiments(client)
    client.search_traces.return_value = FakePagedList([
        _make_trace(
            request_id="tr-cost1",
            experiment_id="5",
            timestamp_ms=_TRACE_TS_MS,
            execution_time_ms=10000,
            status="OK",
            token_usage={"input_tokens": 100, "output_tokens": 200, "total_tokens": 300},
            cost={"input_cost": 0.0015, "output_cost": 0.015, "total_cost": 0.0165},
        )
    ])
    return client


@pytest.fixture
def mock_client_with_cache_in_spans():
    """MlflowClient mock with cache token data in LLM span message usage."""
    client = MagicMock()
    _add_default_experiments(client)

    # LLM span with assistant messages containing cache usage (real MLflow structure)
    llm_span = _make_span(
        name="llm",
        span_type="LLM",
        inputs={
            "messages": [
                {"role": "user", "content": "hello"},
                {
                    "id": "msg_001",
                    "role": "assistant",
                    "content": [{"type": "text", "text": "hi"}],
                    "usage": {
                        "input_tokens": 5,
                        "cache_creation_input_tokens": 100,
                        "cache_read_input_tokens": 500,
                        "output_tokens": 20,
                    },
                },
                {"role": "user", "content": "next question"},
                {
                    "id": "msg_002",
                    "role": "assistant",
                    "content": [{"type": "text", "text": "answer"}],
                    "usage": {
                        "input_tokens": 3,
                        "cache_creation_input_tokens": 200,
                        "cache_read_input_tokens": 700,
                        "output_tokens": 30,
                    },
                },
            ],
        },
    )

    client.search_traces.return_value = FakePagedList([
        _make_trace(
            request_id="tr-cache1",
            experiment_id="5",
            timestamp_ms=_TRACE_TS_MS,
            execution_time_ms=10000,
            status="OK",
            token_usage={"input_tokens": 100, "output_tokens": 200, "total_tokens": 300},
            spans=[llm_span],
        )
    ])
    return client


@pytest.fixture
def mock_client_with_traces_no_metadata():
    """MlflowClient mock with a trace that has no token_usage or metadata."""
    client = MagicMock()
    _add_default_experiments(client)
    client.search_traces.return_value = FakePagedList([
        _make_trace(
            request_id="tr-bare",
            experiment_id="5",
            timestamp_ms=_TRACE_TS_MS,
            execution_time_ms=5000,
            status="OK",
            token_usage=None,
            request_metadata=None,
        )
    ])
    return client


# Timestamps: 2024-01-10 = 1704844800000, 2024-01-15 = 1705320000000
_TS_OLDER_MS = 1704844800000
_TS_NEWER_MS = 1705320000000


@pytest.fixture
def mock_client_with_two_traces():
    """MlflowClient mock with two traces at different timestamps."""
    client = MagicMock()
    _add_default_experiments(client)
    client.search_traces.return_value = FakePagedList([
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
    ])
    return client


# ---------------------------------------------------------------------------
# Fixtures — spans
# ---------------------------------------------------------------------------


def _make_span(
    name: str,
    span_type: str,
    attributes: dict | None = None,
    inputs: dict | None = None,
    outputs: dict | None = None,
    parent_id: str | None = None,
    status: str = "OK",
    start_time_ns: int = 0,
) -> MagicMock:
    """Build a mock MLflow Span object."""
    span = MagicMock()
    span.name = name
    span.span_type = span_type
    merged_attrs = attributes.copy() if attributes else {}
    if "mlflow.spanStartTimeNs" not in merged_attrs:
        merged_attrs["mlflow.spanStartTimeNs"] = start_time_ns
    span.attributes = merged_attrs
    span.inputs = inputs or {}
    span.outputs = outputs or {}
    span.parent_id = parent_id
    span.status = status
    return span


def _make_trace_with_spans(trace_id: str, spans: list) -> MagicMock:
    """Build a mock MLflow Trace object with span data."""
    trace = MagicMock()
    trace.data = MagicMock()
    trace.data.spans = spans
    return trace


@pytest.fixture
def mock_client_with_spans():
    """MlflowClient mock with a trace containing a TOOL span and an LLM span."""
    tool_span = _make_span(
        name="tool_Read",
        span_type="TOOL",
        attributes={"tool_name": "Read", "tool_id": "t-001"},
    )
    llm_span = _make_span(
        name="llm",
        span_type="LLM",
        attributes={
            "model": "claude-opus-4-6",
            "mlflow.chat.tokenUsage": {"input_tokens": 50, "output_tokens": 150},
        },
    )
    client = MagicMock()
    client.get_trace.return_value = _make_trace_with_spans("tr-abc123", [tool_span, llm_span])
    return client


@pytest.fixture
def mock_client_with_mcp_span():
    """MlflowClient mock with a trace containing an MCP tool span."""
    mcp_span = _make_span(
        name="tool_mcp__github__create_issue",
        span_type="TOOL",
        attributes={"tool_name": "mcp__github__create_issue"},
    )
    client = MagicMock()
    client.get_trace.return_value = _make_trace_with_spans("tr-mcp", [mcp_span])
    return client


@pytest.fixture
def mock_client_with_skill_span():
    """MlflowClient mock with a trace containing a Skill tool span."""
    skill_span = _make_span(
        name="tool_Skill",
        span_type="TOOL",
        attributes={"tool_name": "Skill"},
        inputs={"skill": "review", "args": "--staged"},
    )
    client = MagicMock()
    client.get_trace.return_value = _make_trace_with_spans("tr-skill", [skill_span])
    return client


@pytest.fixture
def mock_client_with_agent_span():
    """MlflowClient mock with a trace containing an Agent tool span."""
    agent_span = _make_span(
        name="tool_Agent",
        span_type="TOOL",
        attributes={"tool_name": "Agent"},
        inputs={"subagent_type": "security", "description": "Run a security audit"},
    )
    client = MagicMock()
    client.get_trace.return_value = _make_trace_with_spans("tr-agent", [agent_span])
    return client


# ---------------------------------------------------------------------------
# Fixtures — session traces (T005)
# ---------------------------------------------------------------------------

# sess-A: two traces at t=100000 and t=200000
# sess-B: one trace at t=150000
_SESS_A_META = {"mlflow.trace.session": "sess-A"}
_SESS_B_META = {"mlflow.trace.session": "sess-B"}


@pytest.fixture
def mock_client_raises():
    """MlflowClient mock that raises a connection error on any call."""
    client = MagicMock()
    client.search_experiments.side_effect = Exception("Connection refused")
    client.search_traces.side_effect = Exception("Connection refused")
    client.get_trace.side_effect = Exception("Connection refused")
    return client


@pytest.fixture
def mock_client_with_multi_session_traces():
    """MlflowClient mock with traces from two sessions (A x2, B x1)."""
    client = MagicMock()
    _add_default_experiments(client)
    client.search_traces.return_value = FakePagedList([
        _make_trace(
            request_id="tr-a1",
            experiment_id="5",
            timestamp_ms=200000,
            execution_time_ms=1000,
            status="OK",
            request_metadata=_SESS_A_META,
        ),
        _make_trace(
            request_id="tr-b1",
            experiment_id="5",
            timestamp_ms=150000,
            execution_time_ms=500,
            status="OK",
            request_metadata=_SESS_B_META,
        ),
        _make_trace(
            request_id="tr-a2",
            experiment_id="5",
            timestamp_ms=100000,
            execution_time_ms=800,
            status="OK",
            request_metadata=_SESS_A_META,
        ),
    ])
    return client
