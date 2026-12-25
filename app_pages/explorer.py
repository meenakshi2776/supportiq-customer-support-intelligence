from html import escape

import pandas as pd
import streamlit as st

from supportiq import config
from supportiq.ml.predict import GENERAL_ENQUIRY
from supportiq.ml.priority import score_priority
from supportiq.ui.components import (
    LIVE,
    UPLOADED,
    active_source,
    confidence_text,
    dot,
    empty_state,
    facts,
    get_tickets,
    page_header,
    points_table,
    showing_predictions,
    source_notice,
)

tickets = get_tickets()
uploaded = showing_predictions()
page_header("Ticket explorer", "Search every ticket and open any one for details.")
source_notice()

# Each data source keeps its own filters, because their options differ.
P = {LIVE: "live_", UPLOADED: "u_"}.get(active_source(), "")
FILTERS = tuple(P + name for name in ("q", "f_category", "f_sentiment", "f_priority", "f_airline"))
extra = GENERAL_ENQUIRY if uploaded else config.UNSPECIFIED


def clear_filters() -> None:
    st.session_state[FILTERS[0]] = ""
    for key in FILTERS[1:]:
        st.session_state[key] = []


query = st.text_input(
    "Search messages or ticket numbers", key=P + "q", placeholder=f"refund, {tickets['ticket_id'].iloc[0]}"
)
a, b, c, *rest = st.columns(3 if uploaded else 4)
category = a.multiselect("Category", [*config.CATEGORIES, extra, config.NO_COMPLAINT], key=P + "f_category")
sentiment = b.multiselect("Sentiment", config.SENTIMENTS, key=P + "f_sentiment")
priority = c.multiselect("Priority", config.PRIORITIES, key=P + "f_priority")
airline = (
    [] if uploaded else rest[0].multiselect("Airline", sorted(tickets["airline"].unique()), key="f_airline")
)

found = tickets
for column, chosen in {
    "category": category,
    "sentiment": sentiment,
    "priority": priority,
    "airline": airline,
}.items():
    if chosen:
        found = found[found[column].isin(chosen)]
if words := query.split():
    text = found["ticket_id"] + " " + found["message"]
    for word in words:
        matches = text.str.contains(word, case=False, regex=False)
        found, text = found[matches], text[matches]

active = any(st.session_state.get(key) for key in FILTERS)
if found.empty:
    st.button("Clear filters", on_click=clear_filters)
    empty_state("No tickets match. Try fewer words or remove a filter.")

found = found.sort_values("created_at", ascending=False).reset_index(drop=True)
count, clear, export = st.columns([4, 1, 1], vertical_alignment="center")
count.markdown(f"**{len(found):,}** of {len(tickets):,} tickets")
clear.button("Clear filters", on_click=clear_filters, disabled=not active, width="stretch")
export.download_button(
    "Export CSV",
    found.drop(columns=["airline", "tone"] if uploaded else ["group"]).to_csv(index=False).encode("utf-8"),
    file_name="supportiq-tickets.csv",
    mime="text/csv",
    width="stretch",
)

event = st.dataframe(
    found[
        ["ticket_id", "created_at", "message", "sentiment", "category", "priority"]
        + (["department"] if uploaded else ["airline"])
    ],
    hide_index=True,
    height=390,
    on_select="rerun",
    selection_mode="single-row",
    key=f"table-{P}{hash((query, *category, *sentiment, *priority, *airline))}",
    column_config={
        "ticket_id": st.column_config.TextColumn("Ticket", width=75),
        "created_at": st.column_config.DatetimeColumn(
            "Received", format="D MMM YYYY" if uploaded else "D MMM, HH:mm", width=105
        ),
        "message": st.column_config.TextColumn("Message", width=385),
        "sentiment": st.column_config.TextColumn("Sentiment", width=80),
        "category": st.column_config.TextColumn("Category", width=145),
        "priority": st.column_config.TextColumn("Priority", width=70),
        "airline": st.column_config.TextColumn("Airline", width=95),
        "department": st.column_config.TextColumn("Department", width=165),
    },
)

rows = event.selection.rows
if not rows or rows[0] >= len(found):
    st.caption("Select a row to see the full ticket.")
    st.stop()

ticket = found.iloc[rows[0]]
st.subheader(f"Ticket {ticket['ticket_id']}", anchor=False)
st.html(f'<p class="siq-message">{escape(ticket["message"])}</p>')
received = ticket["created_at"]
if uploaded:
    sentiment_note = f"Predicted, {confidence_text(ticket['sentiment_confidence'])}"
    if ticket["category"] in config.CATEGORIES:
        category_note = f"Predicted, {confidence_text(ticket['category_confidence'])}"
    else:
        category_note = "No clear complaint topic"
else:
    sentiment_note = f"Label confidence {ticket['sentiment_label_confidence']:.0%}"
    category_note = "Labelled by people"
details = [
    ("Sentiment", dot(ticket["sentiment"]), sentiment_note),
    ("Category", escape(ticket["category"]), category_note),
    ("Priority", dot(ticket["priority"]), f"{ticket['priority_score']} points, set by rules"),
    ("Department", escape(ticket["department"]), "Follows from the category"),
]
if pd.notna(received):
    details.append(
        (
            "Received",
            f"{received:%d %b %Y, %H:%M}",
            {LIVE: "India time", UPLOADED: ""}.get(active_source(), "US Pacific time"),
        )
    )
if not uploaded:
    details.append(("Airline", escape(ticket["airline"]), ""))
facts(details)

left, right = st.columns(2, gap="large")
with left:
    if uploaded:
        st.markdown("**Does it need a check?**")
        if ticket["needs_review"]:
            st.write("Yes. The models were unsure about this message, so have someone confirm the result.")
        else:
            st.write("The models were reasonably sure. They can still be wrong.")
    else:
        st.markdown("**Would the models agree?**")
        checks = [("sentiment", ticket["predicted_sentiment"])]
        if ticket["category"] in config.CATEGORIES:
            checks.append(("category", ticket["predicted_category"]))
        for name, predicted in checks:
            verdict = "matches the label" if predicted == ticket[name] else f"label is {ticket[name]}"
            st.markdown(f"Predicted {name}: {predicted} ({verdict})")
        st.caption("Predicted by a copy of the model that was not trained on this customer.")
with right:
    st.markdown("**Priority points**")
    tone = ticket["tone"] if uploaded else ticket["sentiment"]
    result = score_priority(ticket["message"], tone, ticket["category"])
    if result.reasons:
        points_table(result.reasons, result.score)
    else:
        st.write("No rule matched.")
