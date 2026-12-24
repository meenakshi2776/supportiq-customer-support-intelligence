"""Small building blocks shared by the pages."""

import re
from html import escape

import pandas as pd
import streamlit as st

from supportiq import config
from supportiq.data.clean import load_tickets
from supportiq.ml.predict import ModelUnavailable, TicketAnalyser
from supportiq.ui.theme import PRIORITY_COLOURS, SENTIMENT_COLOURS

_STRONG_LANGUAGE = re.compile(
    r"(fuck|shit|bitch|asshole|bastard|cunt|dick(?!in|ey|en|ie|ey|son)|retard|whore|slut)(\w*)", re.I
)


def soften(text: str) -> str:
    """Mask strong language on screen. The stored text is unchanged."""
    return _STRONG_LANGUAGE.sub(lambda m: m[0][0] + "*" * (len(m[0]) - 1), text)


@st.cache_data(show_spinner="Loading tickets")
def _read_tickets() -> pd.DataFrame:
    tickets = load_tickets()
    tickets["message"] = tickets["message"].map(soften)
    return tickets


ORIGINAL, UPLOADED = "Original dataset", "Your upload"


def showing_upload() -> bool:
    """True when the reporting pages should use the uploaded tickets."""
    return st.session_state.get("source") == UPLOADED and "upload" in st.session_state


def get_tickets() -> pd.DataFrame:
    """Tickets for the reporting pages: the original dataset or this visitor's upload."""
    if showing_upload():
        return st.session_state.upload["tickets"]
    try:
        return _read_tickets()
    except FileNotFoundError as error:
        st.error(str(error))
        st.stop()


@st.cache_data
def read_report(name: str) -> dict:
    import json

    return json.loads((config.REPORT_DIR / name).read_text(encoding="utf-8"))


def get_report(name: str) -> dict:
    try:
        return read_report(name)
    except FileNotFoundError:
        st.error(f"reports/{name} is missing. Run `python -m supportiq.pipeline` to create it.")
        st.stop()


@st.cache_resource(show_spinner="Loading models")
def _load_analyser() -> TicketAnalyser:
    return TicketAnalyser.load()


def get_analyser() -> TicketAnalyser:
    try:
        return _load_analyser()
    except ModelUnavailable as error:
        st.error(str(error))
        st.stop()


def page_header(title: str, lede: str) -> None:
    st.title(title, anchor=False)
    st.html(f'<p class="siq-lede">{escape(lede)}</p>')


def upload_notice() -> None:
    if showing_upload():
        st.info(
            f"Showing your upload, “{st.session_state.upload['name']}”. Sentiment and category are model "
            "predictions, not labels checked by people.",
            icon=":material/upload_file:",
        )


def empty_state(message: str) -> None:
    st.info(message, icon=":material/filter_alt_off:")
    st.stop()


def flow_row(name: str, note: str, counts: dict[str, int], colours: dict[str, str]) -> str:
    """One labelled bar split into shares. Every segment has a text label."""
    total = sum(counts.values()) or 1
    shown = {label: count for label, count in counts.items() if count}
    # The bar is strictly proportional. Labels sit in their own row so that a
    # thin segment is never widened to fit its text.
    bar = "".join(
        f'<i style="flex:{count} 1 0;background:{colours[label]}"></i>' for label, count in shown.items()
    )
    labels = "".join(
        f'<div style="flex:{count} 1 0"><b>{count:,}</b>'
        f'<span><i class="siq-dot" style="background:{colours[label]}"></i>'
        f"{escape(label)}, {count / total:.0%}</span></div>"
        for label, count in shown.items()
    )
    return (
        f'<div class="siq-flow-row"><div class="siq-flow-name">{escape(name)}'
        f'<span>{escape(note)}</span></div><div><div class="siq-flow-bar">{bar}</div>'
        f'<div class="siq-flow-labels">{labels}</div></div></div>'
    )


def facts(items: list[tuple[str, str, str]]) -> None:
    """Definition list. Items are (label, value, note); values may hold trusted HTML."""
    st.html(
        '<dl class="siq-facts">'
        + "".join(
            f"<div><dt>{escape(label)}</dt><dd>{value}"
            f"{f'<small>{escape(note)}</small>' if note else ''}</dd></div>"
            for label, value, note in items
        )
        + "</dl>"
    )


def confidence_text(value: float) -> str:
    """Whole percent, never "100%": no prediction is certain."""
    return ">99% confidence" if value > 0.99 else f"{value:.0%} confidence"


def dot(label: str) -> str:
    colour = (SENTIMENT_COLOURS | PRIORITY_COLOURS)[label]
    return f'<span class="siq-dot" style="background:{colour}"></span>{escape(label)}'


def points_table(reasons: list[tuple[str, int]], score: int) -> None:
    rows = "".join(f"<tr><td>{escape(reason)}</td><td>+{points}</td></tr>" for reason, points in reasons)
    st.html(
        f'<table class="siq-points">{rows}<tr><td><strong>Total</strong></td><td>{score}</td></tr></table>'
    )


def comparable_airlines(tickets: pd.DataFrame) -> list[str]:
    """Airlines with enough tickets to compare."""
    counts = tickets["airline"].value_counts()
    return sorted(counts[counts >= config.MIN_AIRLINE_TICKETS].index)


def airline_filter(tickets: pd.DataFrame, key: str) -> pd.DataFrame:
    options = ["All airlines", *comparable_airlines(tickets)]
    choice = st.selectbox("Airline", options, key=key)
    return tickets if choice == options[0] else tickets[tickets["airline"] == choice]
