import streamlit as st

from supportiq import config
from supportiq.data.upload import (
    UploadError,
    build_tickets,
    guess_date_column,
    guess_message_column,
    read_csv,
)
from supportiq.ui.components import UPLOADED, flow_row, get_analyser, page_header, soften
from supportiq.ui.theme import PRIORITY_COLOURS, SENTIMENT_COLOURS

page_header(
    "Upload tickets",
    "Analyse your own support tickets from a CSV file, then explore them on the reporting pages.",
)


def remove_upload() -> None:
    st.session_state.pop("upload", None)
    st.session_state.pop("source", None)


@st.cache_data(show_spinner=False, max_entries=4, ttl=600)
def parse(content: bytes):
    return read_csv(content)


file = st.file_uploader(
    f"CSV file with one ticket per row, up to {config.MAX_UPLOAD_ROWS:,} rows", type="csv", key="csv_file"
)
st.download_button(
    "Download sample CSV",
    config.SAMPLE_UPLOAD_PATH.read_bytes(),
    file_name="sample_tickets.csv",
    mime="text/csv",
    icon=":material/download:",
)
st.caption(
    "The sample messages were written for this demo. Your file is analysed in memory for this visit only "
    "and is never added to the original dataset. Links, emails and phone numbers are masked, but masking can "
    "miss some, so remove personal details you do not have permission to use."
)

if file is not None:
    try:
        table = parse(file.getvalue())
    except UploadError as problem:
        st.error(str(problem), icon=":material/error:")
        st.stop()

    st.subheader("Check the columns", anchor=False)
    columns = list(table.columns)
    a, b = st.columns(2)
    message_column = a.selectbox(
        "Customer message",
        columns,
        index=columns.index(guess_message_column(table)),
        key=f"message-{file.file_id}",
    )
    no_date = "No date column"
    date_guess = guess_date_column(table)
    date_choice = b.selectbox(
        "Date received",
        [no_date, *columns],
        index=columns.index(date_guess) + 1 if date_guess else 0,
        key=f"date-{file.file_id}",
    )
    day_first = True
    if date_choice != no_date:
        order = b.radio(
            "Dates such as 03/04/2026 mean",
            ["3 April", "4 March"],
            horizontal=True,
            help="Dates that start with the year are always read correctly.",
        )
        day_first = order == "3 April"
    st.dataframe(table.head(3), hide_index=True)

    if st.button(f"Analyse {len(table):,} tickets", type="primary"):
        analyser = get_analyser()
        try:
            with st.spinner("Analysing tickets"):
                tickets, summary = build_tickets(
                    table,
                    analyser,
                    message_column,
                    None if date_choice == no_date else date_choice,
                    day_first,
                )
        except UploadError as problem:
            st.error(str(problem), icon=":material/error:")
            st.stop()
        tickets["message"] = tickets["message"].map(soften)
        st.session_state.upload = {"tickets": tickets, "summary": summary, "name": file.name}
        st.session_state.source = UPLOADED
        # Rerun so the data switch in the sidebar appears straight away.
        st.rerun()

if "upload" not in st.session_state:
    st.stop()

upload = st.session_state.upload
tickets, summary = upload["tickets"], upload["summary"]
st.divider()
st.subheader(f"{summary['tickets']:,} tickets analysed from {upload['name']}", anchor=False)

skipped = []
if summary["no_text"]:
    skipped.append(f"{summary['no_text']:,} without readable text")
if summary["too_long"]:
    skipped.append(f"{summary['too_long']:,} longer than {config.MAX_MESSAGE_CHARS:,} characters")
if skipped:
    st.warning(f"Rows left out: {', '.join(skipped)}.", icon=":material/rule:")
if summary["dates_missing"]:
    st.warning(
        f"{summary['dates_missing']:,} tickets have no readable date, so the trend chart leaves them out.",
        icon=":material/event_busy:",
    )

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
review = int(tickets["needs_review"].sum())
if review:
    st.write(
        f"**{review:,} of {len(tickets):,} tickets need a human check** because the models were unsure or "
        "did not know the words."
    )
st.caption(
    "The models learned from English tweets to airlines. "
    "For other industries, the categories will often be wrong."
)

st.dataframe(
    tickets[["ticket_id", "message", "sentiment", "category", "priority", "department", "needs_review"]],
    hide_index=True,
    height=min(38 + 35 * len(tickets), 400),
    column_config={
        "ticket_id": st.column_config.TextColumn("Ticket", width=75),
        "message": st.column_config.TextColumn("Message", width=385),
        "sentiment": st.column_config.TextColumn("Sentiment", width=80),
        "category": st.column_config.TextColumn("Category", width=145),
        "priority": st.column_config.TextColumn("Priority", width=70),
        "department": st.column_config.TextColumn("Department", width=165),
        "needs_review": st.column_config.CheckboxColumn("Check", width=60),
    },
)
a, b, c, _ = st.columns([1.2, 1.2, 1.2, 2])
a.download_button(
    "Download results",
    tickets.drop(columns=["airline", "tone"]).to_csv(index=False).encode("utf-8-sig"),
    file_name="supportiq-results.csv",
    mime="text/csv",
    width="stretch",
)
if b.button("Open in explorer", width="stretch"):
    st.session_state.source = UPLOADED
    st.switch_page("app_pages/explorer.py")
c.button("Remove upload", on_click=remove_upload, width="stretch")
