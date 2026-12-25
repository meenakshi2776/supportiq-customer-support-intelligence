import pytest
import streamlit as st

from supportiq.data import live

FEED = (
    b"date,message\n"
    b"2026-12-25 06:47:38,Test ticket: our flight was delayed by four hours and nobody could help\n"
    b'2026-12-25 20:10:00,"Thank you, the crew were wonderful!"\n'
)


@pytest.fixture(autouse=True)
def feed(monkeypatch):
    """Tests never use the network. Change feed["content"] to an exception or other bytes."""
    state = {"content": FEED}

    def fetch(url: str = "") -> bytes:
        if isinstance(state["content"], Exception):
            raise state["content"]
        return state["content"]

    monkeypatch.setattr(live, "fetch_feed", fetch)
    st.cache_data.clear()
    return state
