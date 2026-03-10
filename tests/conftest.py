"""Shared pytest fixtures for the data layer tests."""
from __future__ import annotations

from unittest.mock import MagicMock

import pytest


def _make_experiment(experiment_id: str, name: str) -> MagicMock:
    exp = MagicMock()
    exp.experiment_id = experiment_id
    exp.name = name
    return exp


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
