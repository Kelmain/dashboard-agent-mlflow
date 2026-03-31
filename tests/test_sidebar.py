"""Tests for sidebar filter persistence across page navigation."""
from __future__ import annotations

from contextlib import contextmanager
from datetime import date
from unittest.mock import MagicMock, patch

import streamlit as st

from src.sidebar import render_sidebar

_EXPERIMENTS = [
    {"id": "1", "name": "exp-alpha"},
    {"id": "2", "name": "exp-beta"},
]


@contextmanager
def _mock_streamlit_sidebar():
    """Patch st.sidebar as a no-op context manager and suppress UI calls."""

    class _FakeSidebar:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        header = staticmethod(lambda *a, **kw: None)
        success = staticmethod(lambda *a, **kw: None)
        error = staticmethod(lambda *a, **kw: None)
        divider = staticmethod(lambda *a, **kw: None)
        caption = staticmethod(lambda *a, **kw: None)

    with (
        patch.object(st, "sidebar", _FakeSidebar()),
        patch.object(st, "header"),
        patch.object(st, "success"),
        patch.object(st, "error"),
        patch.object(st, "divider"),
        patch.object(st, "caption"),
    ):
        yield


@contextmanager
def _run_sidebar(
    experiments: list[dict],
    *,
    preset_state: dict | None = None,
):
    """Run render_sidebar with mocked Streamlit, returning widget call kwargs.

    Args:
        experiments: List of experiment dicts to return from get_experiments_cached.
        preset_state: Optional session_state values to pre-populate (simulates
            navigating from another page that already set filters).

    Yields:
        dict mapping widget label → kwargs dict passed to that widget.
    """
    calls: dict[str, dict] = {}

    def spy_multiselect(*args, **kwargs):
        calls["Experiments"] = kwargs
        return kwargs.get("default", [])

    def spy_date_input(*args, **kwargs):
        label = args[0] if args else kwargs.get("label", "")
        calls[label] = kwargs
        return kwargs.get("value")

    state = preset_state or {}

    with (
        patch("src.sidebar.get_experiments_cached", return_value=experiments),
        patch("src.sidebar.get_mlflow_client", return_value=MagicMock()),
        _mock_streamlit_sidebar(),
        patch.object(st, "multiselect", side_effect=spy_multiselect),
        patch.object(st, "date_input", side_effect=spy_date_input),
        patch.dict(st.session_state, state, clear=(preset_state is None)),
    ):
        render_sidebar()
        yield calls


def test_first_render_defaults_to_all_experiments() -> None:
    """On first visit (no session state), all experiments should be selected."""
    with _run_sidebar(_EXPERIMENTS) as calls:
        pass
    assert calls["Experiments"]["default"] == ["exp-alpha", "exp-beta"]


def test_first_render_sets_persistent_state() -> None:
    """After first render, persistent session_state keys must be populated."""
    with _run_sidebar(_EXPERIMENTS):
        # Check inside context — patch.dict restores original state on exit
        assert "persist_experiments" in st.session_state
        assert "persist_start_date" in st.session_state
        assert "persist_end_date" in st.session_state


def test_existing_experiment_selection_survives_page_switch() -> None:
    """When session_state has persist_experiments, sidebar uses it as default."""
    preset = {"persist_experiments": ["exp-alpha"]}
    with _run_sidebar(_EXPERIMENTS, preset_state=preset) as calls:
        pass
    # The default passed to multiselect must be the persisted value, not all experiments
    assert calls["Experiments"]["default"] == ["exp-alpha"]


def test_existing_date_selection_survives_page_switch() -> None:
    """When session_state has persist_start_date/end_date, sidebar uses them."""
    preset = {
        "persist_start_date": date(2025, 6, 1),
        "persist_end_date": date(2025, 6, 15),
    }
    with _run_sidebar(_EXPERIMENTS, preset_state=preset) as calls:
        pass
    assert calls["Start date"]["value"] == date(2025, 6, 1)
    assert calls["End date"]["value"] == date(2025, 6, 15)
