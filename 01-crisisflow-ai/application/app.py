"""CrisisFlow AI Streamlit entry point."""
import sqlite3
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from application import pages, workspace
from shared.config import ConfigurationError, Settings
from shared.storage import Store

PAGES = {
    "Overview": pages.overview,
    "Incident Analysis": pages.analysis,
    "Batch Processing": pages.batch,
    "Incident Registry": pages.registry,
    "LLM Evaluation": pages.evaluation,
    "AI Monitoring": pages.monitoring,
}


def main():
    st.set_page_config(page_title="CrisisFlow AI", layout="wide", initial_sidebar_state="expanded")
    with st.sidebar:
        st.title("CrisisFlow AI")
        st.caption("Multilingual Disaster Intelligence Workspace")
        page = st.radio("Workspace", list(PAGES), label_visibility="collapsed", key="page")
        st.divider()
        st.caption("Research prototype · Human review required")
        st.caption("No emergency dispatch or validated triage.")
    try:
        settings = Settings.load()
        store = Store(workspace.DATABASE)
        budget = workspace.budget(settings, workspace.attempts_used())
        records = store.records()
    except (ConfigurationError, sqlite3.Error, OSError, ValueError):
        st.error("Unable to read local settings or storage. Check the project configuration.")
        return
    with st.sidebar:
        st.caption("Operating mode")
        st.write("Offline fixtures" if not budget["available"] else "One live verification enabled")
        used = budget["used"]
        st.caption(f"Ledger · {used} / 8 attempts" if used is not None else "Ledger unavailable")
    st.title(page)
    st.caption("Synthetic research workspace · Verify all results before use")
    PAGES[page](store, records, settings, budget)


if __name__ == "__main__":
    main()
