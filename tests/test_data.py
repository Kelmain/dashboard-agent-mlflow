"""Tests for src/data.py — MLflow data layer."""
from __future__ import annotations

from unittest.mock import MagicMock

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
