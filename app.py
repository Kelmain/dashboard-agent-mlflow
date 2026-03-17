"""Claude Code Trace Dashboard — Streamlit multipage entry point."""
from __future__ import annotations

import streamlit as st

from src.sidebar import render_sidebar

st.set_page_config(
    page_title="Claude Code Dashboard",
    layout="wide",
    page_icon="📊",
)

render_sidebar()

# ---------------------------------------------------------------------------
# Home page content
# ---------------------------------------------------------------------------

st.title("Claude Code Trace Dashboard")
st.markdown("Select a page from the sidebar to explore your traces.")
