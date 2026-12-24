import pandas as pd
import streamlit as st

from supportiq import config
from supportiq.ui import charts
from supportiq.ui.components import airline_filter, comparable_airlines, empty_state, get_tickets, page_header
from supportiq.ui.insights import common_phrases
from supportiq.ui.theme import PRIORITY_COLOURS, SENTIMENT_COLOURS

tickets = get_tickets()
page_header("Analytics", "Follow complaint trends and compare categories, airlines and priorities.")

ALL = "All complaints"
a, b, c, d = st.columns(4)
with a:
    selected = airline_filter(tickets, "analytics_airline")
category = b.selectbox("Category", [ALL, *config.CATEGORIES, config.UNSPECIFIED])
step = c.selectbox("Group by", ["Day", "6 hours", "Hour"], index=1)
measure = d.selectbox("Measure", ["Share of all tickets", "Number of complaints"])

complaints = selected[selected["sentiment"] == "Negative"]
focus = complaints if category == ALL else complaints[complaints["category"] == category]
if focus.empty:
    empty_state("No complaints match this airline and category. Choose another combination.")

st.subheader("Complaint trend", anchor=False)
frequency = {"Day": "D", "6 hours": "6h", "Hour": "h"}[step]
everything = selected.set_index("created_at").resample(frequency).size().rename("tickets")
series = focus.set_index("created_at").resample(frequency).size().rename("complaints")
data = pd.concat([everything, series], axis=1).fillna(0).rename_axis("period").reset_index()
data["share"] = data["complaints"] / data["tickets"].where(data["tickets"] > 0)
if measure == "Share of all tickets":
    # A share of a handful of tickets is noise, so thin periods are left out.
    floor = 10
    chart_data = data[data["tickets"] >= floor]
    note = f"Periods with fewer than {floor} tickets are left out."
    column, percent = "share", True
else:
    chart_data, column, percent, note = data, "complaints", False, ""
if chart_data.empty:
    st.info("Too few tickets per period for a share. Group by day or switch the measure.")
else:
    st.altair_chart(charts.trend(chart_data, column, measure, percent, step == "Day"), theme=None)
st.caption(
    "Times are US Pacific. American Airlines tweets were only collected from 22 February, so total "
    "volume jumps on that day. Share of all tickets is the safer comparison. " + note
)

left, right = st.columns(2, gap="large")
with left:
    st.subheader("Most common issues", anchor=False)
    counts = complaints["category"].value_counts().rename_axis("Category").reset_index(name="Tickets")
    st.altair_chart(charts.bars(counts, "Category", "Tickets", len(complaints)), theme=None)
with right:
    st.subheader("Phrases customers repeat", anchor=False)
    phrases = common_phrases(focus["message"], 9)
    if phrases.empty:
        st.info("Too few tickets to find repeated phrases.")
    else:
        st.altair_chart(charts.bars(phrases, "Phrase", "Tickets"), theme=None)
        st.caption(f"Two-word phrases by number of tickets. Selection: {category.lower()}.")

st.subheader("Sentiment by airline", anchor=False)
airlines = comparable_airlines(tickets)
compared = tickets[tickets["airline"].isin(airlines)]
by_airline = compared.groupby(["airline", "sentiment"]).size().reset_index(name="tickets")
st.altair_chart(
    charts.share_bars(by_airline, "airline", "sentiment", config.SENTIMENTS, SENTIMENT_COLOURS),
    theme=None,
)
st.caption(
    "Not affected by the filters above. American is based on three days of tweets, the others on about eight."
)

st.subheader("What each airline's customers complain about", anchor=False)
negative = compared[compared["sentiment"] == "Negative"]
grid = negative.groupby(["category", "airline"]).size().reset_index(name="tickets")
grid["share"] = grid["tickets"] / grid.groupby("airline")["tickets"].transform("sum")
grid["text"] = grid["share"].map("{:.0%}".format)
rows = negative["category"].value_counts().index.tolist()
st.altair_chart(
    charts.heatmap(
        grid,
        "airline",
        "category",
        "share",
        "text",
        airlines,
        rows,
        tooltip=["airline:N", "category:N", "tickets:Q", "text:N"],
        maximum=float(grid["share"].max()),
    ),
    theme=None,
)
st.caption("Share of each airline's complaints. Every column adds up to 100%, apart from rounding.")

left, right = st.columns([1.2, 1], gap="large")
with left:
    st.subheader("Priority by category", anchor=False)
    levels = complaints.groupby(["category", "priority"]).size().reset_index(name="tickets")
    st.altair_chart(
        charts.share_bars(levels, "category", "priority", config.PRIORITIES, PRIORITY_COLOURS),
        theme=None,
    )
    st.caption("Priority comes from fixed rules, so part of this pattern reflects the rules themselves.")
with right:
    st.subheader("High-priority tickets by department", anchor=False)
    queue = (
        selected[selected["priority"] == "High"]["department"]
        .value_counts()
        .rename_axis("Department")
        .reset_index(name="Tickets")
    )
    if queue.empty:
        st.info("No high-priority tickets for this airline.")
    else:
        st.altair_chart(
            charts.bars(queue, "Department", "Tickets", colour=PRIORITY_COLOURS["High"]), theme=None
        )
