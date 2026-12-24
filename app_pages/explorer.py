from html import escape

import streamlit as st

from supportiq import config
from supportiq.ml.priority import score_priority
from supportiq.ui.components import dot, empty_state, facts, get_tickets, page_header, points_table

tickets = get_tickets()
page_header("Ticket explorer", "Search the full ticket history and open any ticket for details.")

FILTERS = ("q", "f_category", "f_sentiment", "f_priority", "f_airline")


def clear_filters() -> None:
    st.session_state.q = ""
    for key in FILTERS[1:]:
        st.session_state[key] = []


query = st.text_input("Search messages or ticket numbers", key="q", placeholder="refund, T-00412")
a, b, c, d = st.columns(4)
category = a.multiselect(
    "Category", [*config.CATEGORIES, config.UNSPECIFIED, config.NO_COMPLAINT], key="f_category"
)
sentiment = b.multiselect("Sentiment", config.SENTIMENTS, key="f_sentiment")
priority = c.multiselect("Priority", config.PRIORITIES, key="f_priority")
airline = d.multiselect("Airline", sorted(tickets["airline"].unique()), key="f_airline")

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
    found.drop(columns=["group"]).to_csv(index=False).encode("utf-8"),
    file_name="supportiq-tickets.csv",
    mime="text/csv",
    width="stretch",
)

event = st.dataframe(
    found[["ticket_id", "created_at", "message", "sentiment", "category", "priority", "airline"]],
    hide_index=True,
    height=390,
    on_select="rerun",
    selection_mode="single-row",
    key=f"table-{hash((query, *category, *sentiment, *priority, *airline))}",
    column_config={
        "ticket_id": st.column_config.TextColumn("Ticket", width=75),
        "created_at": st.column_config.DatetimeColumn("Received", format="D MMM, HH:mm", width=105),
        "message": st.column_config.TextColumn("Message", width=385),
        "sentiment": st.column_config.TextColumn("Sentiment", width=80),
        "category": st.column_config.TextColumn("Category", width=145),
        "priority": st.column_config.TextColumn("Priority", width=70),
        "airline": st.column_config.TextColumn("Airline", width=95),
    },
)

rows = event.selection.rows
if not rows or rows[0] >= len(found):
    st.caption("Select a row to see the full ticket.")
    st.stop()

ticket = found.iloc[rows[0]]
st.subheader(f"Ticket {ticket['ticket_id']}", anchor=False)
st.html(f'<p class="siq-message">{escape(ticket["message"])}</p>')
facts(
    [
        (
            "Sentiment",
            dot(ticket["sentiment"]),
            f"Label confidence {ticket['sentiment_label_confidence']:.0%}",
        ),
        ("Category", escape(ticket["category"]), "Labelled by people"),
        ("Priority", dot(ticket["priority"]), f"{ticket['priority_score']} points, set by rules"),
        ("Department", escape(ticket["department"]), "Follows from the category"),
        ("Received", f"{ticket['created_at']:%d %b %Y, %H:%M}", "US Pacific time"),
        ("Airline", escape(ticket["airline"]), ""),
    ]
)

left, right = st.columns(2, gap="large")
with left:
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
    result = score_priority(ticket["message"], ticket["sentiment"], ticket["category"])
    if result.reasons:
        points_table(result.reasons, result.score)
    else:
        st.write("No rule matched.")
