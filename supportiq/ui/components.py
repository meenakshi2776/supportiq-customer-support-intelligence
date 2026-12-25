"""Small building blocks shared by the pages."""

import re
from datetime import datetime
from html import escape
from zoneinfo import ZoneInfo

import pandas as pd
import streamlit as st

from supportiq import config
from supportiq.data import live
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


ORIGINAL, LIVE, UPLOADED = "Original dataset", "Live tickets", "Your upload"


def active_source() -> str:
    """The data shown on the reporting pages."""
    source = st.session_state.get("source", ORIGINAL)
    return ORIGINAL if source == UPLOADED and "upload" not in st.session_state else source


def showing_predictions() -> bool:
    """True for data without human labels: live tickets and uploads."""
    return active_source() != ORIGINAL


@st.cache_data(ttl=config.LIVE_CACHE_SECONDS, show_spinner="Reading live tickets")
def read_live() -> tuple[pd.DataFrame | None, datetime]:
    """Live tickets and the time they were read. Shared by all visitors for a short time."""
    tickets = live.load_live_tickets(_load_analyser())
    if tickets is not None:
        tickets["message"] = tickets["message"].map(soften)
    return tickets, datetime.now(ZoneInfo(config.LIVE_TIME_ZONE))


def get_live() -> tuple[pd.DataFrame | None, datetime]:
    get_analyser()
    try:
        return read_live()
    except live.LiveFeedError as error:
        st.error(
            f"{error} Try again in a few minutes. The other data still works.", icon=":material/cloud_off:"
        )
        st.stop()


def get_tickets() -> pd.DataFrame:
    """Tickets for the reporting pages, from the source chosen in the sidebar."""
    source = active_source()
    if source == UPLOADED:
        return st.session_state.upload["tickets"]
    if source == LIVE:
        tickets, _ = get_live()
        if tickets is None:
            st.info("No live tickets have been approved yet. Choose another source in the sidebar.")
            st.stop()
        return tickets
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


def source_notice() -> None:
    """Say on every report when the labels are predictions."""
    if showing_predictions():
        live_data = active_source() == LIVE
        name = "live tickets" if live_data else f"your upload, “{st.session_state.upload['name']}”"
        st.info(
            f"Showing {name}. Sentiment and category are model predictions, not labels checked by people.",
            icon=":material/sensors:" if live_data else ":material/upload_file:",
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


def prediction_summary(tickets: pd.DataFrame) -> None:
    """Sentiment and priority shares for predicted tickets."""
    st.html(
        '<div class="siq-flow">'
        + flow_row(
            "Sentiment",
            "Predicted by the model",
            {s: int((tickets["sentiment"] == s).sum()) for s in config.SENTIMENTS},
            SENTIMENT_COLOURS,
        )
        + flow_row(
            "Priority",
            "Set by rules",
            {p: int((tickets["priority"] == p).sum()) for p in config.PRIORITIES},
            PRIORITY_COLOURS,
        )
        + "</div>"
    )


def prediction_table(tickets: pd.DataFrame, with_date: bool = False) -> None:
    columns = ["message", "sentiment", "category", "priority", "department", "needs_review"]
    st.dataframe(
        tickets[["ticket_id", *(["created_at"] if with_date else []), *columns]],
        hide_index=True,
        height=min(38 + 35 * len(tickets), 400),
        column_config={
            "ticket_id": st.column_config.TextColumn("Ticket", width=75),
            "created_at": st.column_config.DatetimeColumn("Received", format="D MMM, HH:mm", width=105),
            "message": st.column_config.TextColumn("Message", width=320 if with_date else 385),
            "sentiment": st.column_config.TextColumn("Sentiment", width=80),
            "category": st.column_config.TextColumn("Category", width=145),
            "priority": st.column_config.TextColumn("Priority", width=70),
            "department": st.column_config.TextColumn("Department", width=165),
            "needs_review": st.column_config.CheckboxColumn("Check", width=60),
        },
    )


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
