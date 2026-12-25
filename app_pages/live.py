import streamlit as st

from supportiq import config
from supportiq.ui.components import (
    LIVE,
    get_live,
    page_header,
    prediction_summary,
    prediction_table,
    read_live,
)

page_header(
    "Live tickets",
    "Tickets people send through the public form, analysed once they are approved.",
)

a, b, _ = st.columns([1.1, 1, 3])
a.link_button(
    "Submit a ticket",
    config.LIVE_FORM_URL,
    type="primary",
    icon=":material/open_in_new:",
    width="stretch",
)
if b.button("Refresh", icon=":material/refresh:", width="stretch"):
    read_live.clear()
st.caption(
    "These are demo submissions, not complaints to a real airline. A person approves each ticket before it "
    "appears here, and Google can then take a few minutes to publish it. Do not include personal details."
)

tickets, read_at = get_live()
if tickets is None:
    st.info(
        "No tickets have been approved yet. Submit the first one with the button above.",
        icon=":material/inbox:",
    )
    st.stop()

count = "1 ticket" if len(tickets) == 1 else f"{len(tickets):,} tickets"
st.subheader(f"{count}, last read at {read_at:%H:%M} India time", anchor=False)
prediction_summary(tickets)
prediction_table(tickets.sort_values("created_at", ascending=False), with_date=True)
st.caption(
    "Sentiment and category are model predictions. “Check” marks tickets the models were unsure about."
)
if st.button("Open in explorer"):
    st.session_state.source = LIVE
    st.switch_page("app_pages/explorer.py")
