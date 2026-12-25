import pandas as pd
import streamlit as st

from supportiq import config
from supportiq.ui import charts
from supportiq.ui.components import (
    airline_filter,
    flow_row,
    get_tickets,
    page_header,
    showing_predictions,
    source_notice,
)
from supportiq.ui.insights import overview_findings
from supportiq.ui.theme import PRIORITY_COLOURS, SENTIMENT_COLOURS

tickets = get_tickets()

title, control = st.columns([3, 1], vertical_alignment="bottom")
with title:
    page_header(
        "Overview",
        "How customers felt, what they complained about and what needs attention first.",
    )
selected = tickets
if showing_predictions():
    source_notice()
else:
    with control:
        selected = airline_filter(tickets, "overview_airline")

complaints = selected[selected["sentiment"] == "Negative"]
start, end = selected["created_at"].min(), selected["created_at"].max()
if pd.isna(start):
    period = ""
elif start.date() == end.date():
    period = f", {end.day} {end:%B %Y}"
elif (start.year, start.month) == (end.year, end.month):
    period = f", {start.day} to {end.day} {end:%B %Y}"
else:
    period = f", {start.day} {start:%B %Y} to {end.day} {end:%B %Y}"
st.subheader(f"{len(selected):,} {'ticket' if len(selected) == 1 else 'tickets'}{period}", anchor=False)
st.html(
    '<div class="siq-flow">'
    + flow_row(
        "Sentiment",
        "Predicted by the model" if showing_predictions() else "Labelled by people",
        {s: int((selected["sentiment"] == s).sum()) for s in config.SENTIMENTS},
        SENTIMENT_COLOURS,
    )
    + flow_row(
        "Priority",
        "Set by rules",
        {p: int((selected["priority"] == p).sum()) for p in config.PRIORITIES},
        PRIORITY_COLOURS,
    )
    + "</div>"
)

left, right = st.columns([1.15, 1], gap="large")
with left:
    st.subheader("Complaints by category", anchor=False)
    counts = complaints["category"].value_counts().rename_axis("Category").reset_index(name="Tickets")
    if counts.empty:
        st.info("No negative tickets, so there are no complaints to count.")
    else:
        st.altair_chart(charts.bars(counts, "Category", "Tickets", len(complaints)), theme=None)
    st.caption(
        "Negative tickets only."
        if showing_predictions()
        else "Negative tickets only. “Unspecified complaint” means the labellers could not tell the reason."
    )
with right:
    st.subheader("What stands out", anchor=False)
    st.html(
        '<ul class="siq-findings">'
        + "".join(f"<li>{finding}</li>" for finding in overview_findings(selected))
        + "</ul>"
    )

st.subheader("Highest-priority tickets", anchor=False)
top = selected.sort_values(["priority_score", "created_at"], ascending=False).head(8)
st.dataframe(
    top[["ticket_id", "message", "category", "department", "priority_score"]],
    hide_index=True,
    column_config={
        "ticket_id": st.column_config.TextColumn("Ticket", width=80),
        "message": st.column_config.TextColumn("Message", width=560),
        "category": st.column_config.TextColumn("Category", width=130),
        "department": st.column_config.TextColumn("Department", width=160),
        "priority_score": st.column_config.NumberColumn("Points", width=70),
    },
)
