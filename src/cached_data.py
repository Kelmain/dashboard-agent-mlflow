"""Cached wrappers around src.data for use in Streamlit pages.

These functions apply st.cache_data(ttl=300) to the core data layer.
Import from this module in page files, not from src.data directly.
"""
from __future__ import annotations

from datetime import date

import pandas as pd
import streamlit as st

from src.data import (
    INPUT_COST_PER_TOKEN,
    OUTPUT_COST_PER_TOKEN,
    get_experiments as _get_experiments,
    get_mlflow_client,
    get_session_traces as _get_session_traces,
    get_spans as _get_spans,
    get_traces as _get_traces,
)

__all__ = [
    "INPUT_COST_PER_TOKEN",
    "OUTPUT_COST_PER_TOKEN",
    "get_experiments_cached",
    "get_mlflow_client",
    "get_session_traces_cached",
    "get_spans_cached",
    "get_traces_cached",
]


@st.cache_data(ttl=300)
def get_experiments_cached() -> list[dict]:
    """Cached wrapper for get_experiments()."""
    client = get_mlflow_client()
    return _get_experiments(client=client)


@st.cache_data(ttl=300)
def get_traces_cached(
    experiment_ids: tuple[str, ...],
    date_range: tuple[date, date] | None = None,
) -> pd.DataFrame:
    """Cached wrapper for get_traces().

    Args:
        experiment_ids: Tuple of experiment IDs (tuple is hashable for caching).
        date_range: Optional (start_date, end_date) inclusive filter.

    Returns:
        DataFrame from get_traces().
    """
    client = get_mlflow_client()
    return _get_traces(list(experiment_ids), date_range=date_range, client=client)


@st.cache_data(ttl=300)
def get_spans_cached(trace_ids: tuple[str, ...]) -> pd.DataFrame:
    """Cached wrapper for get_spans().

    Args:
        trace_ids: Tuple of trace request_ids (tuple is hashable for caching).

    Returns:
        DataFrame from get_spans().
    """
    client = get_mlflow_client()
    return _get_spans(list(trace_ids), client=client)


@st.cache_data(ttl=300)
def get_session_traces_cached(
    session_id: str,
    experiment_ids: tuple[str, ...] | None = None,
) -> pd.DataFrame:
    """Cached wrapper for get_session_traces().

    Args:
        session_id: Session identifier to filter by.
        experiment_ids: Tuple of experiment IDs or None for all experiments.

    Returns:
        DataFrame from get_session_traces().
    """
    client = get_mlflow_client()
    exp_ids = list(experiment_ids) if experiment_ids is not None else None
    return _get_session_traces(session_id, experiment_ids=exp_ids, client=client)
