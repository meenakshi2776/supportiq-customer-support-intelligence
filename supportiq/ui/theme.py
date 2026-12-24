"""Colours and page styling."""

import streamlit as st

INK = "#14262b"
MUTED = "#566a6f"
LINE = "#d8e0e1"
BAR = "#3d6470"
SENTIMENT_COLOURS = {"Negative": "#c2452d", "Neutral": "#8fa0a3", "Positive": "#1f8a70"}
PRIORITY_COLOURS = {"High": "#3a3f7d", "Medium": "#7d82c4", "Low": "#a9ade0"}
SEQUENTIAL = ["#f2f5f5", "#a9c3c9", "#7fa9b3", "#1b5e6b", "#10333a"]

_CSS = """
<style>
[data-testid="stMainBlockContainer"] { max-width: 1240px; padding-top: 2.6rem; padding-bottom: 4rem; }
[data-testid="stSidebarHeader"] img { height: 2.3rem; max-width: none; }
h1 { letter-spacing: -0.02em; padding-bottom: 0.2rem !important; }
h2, h3 { letter-spacing: -0.01em; }
.siq-lede { color: #566a6f; max-width: 68ch; margin: 0 0 .4rem; line-height: 1.5; }

.siq-flow { margin: .4rem 0 .6rem; }
.siq-flow-row { display: grid; grid-template-columns: 9.5rem 1fr; gap: 1rem; align-items: start;
  padding: .85rem 0; border-top: 1px solid #d8e0e1; }
.siq-flow-row:last-child { border-bottom: 1px solid #d8e0e1; }
.siq-flow-name { font-weight: 650; line-height: 1.3; }
.siq-flow-name span { display: block; font-weight: 400; color: #566a6f; font-size: .86rem; }
.siq-flow-bar { display: flex; gap: 2px; height: 1.5rem; border-radius: 4px; overflow: hidden; }
.siq-flow-labels { display: flex; gap: .8rem; margin-top: .4rem; }
.siq-flow-labels div { min-width: 6.4rem; }
.siq-flow-labels b { display: block; font-family: "Schibsted Grotesk", sans-serif;
  font-size: 1.35rem; line-height: 1.2; }
.siq-flow-labels span { color: #566a6f; font-size: .86rem; }

.siq-findings { list-style: none; margin: 0 !important; padding: 0 !important; }
.siq-findings li { padding: .7rem 0 !important; margin: 0 !important; border-top: 1px solid #d8e0e1;
  line-height: 1.5; }
.siq-findings li:first-child { border-top: 0; padding-top: .1rem; }

.siq-facts { display: grid; grid-template-columns: repeat(auto-fit, minmax(11rem, 1fr));
  gap: 0 1.6rem; margin: 0 0 .6rem !important; padding: 0 !important; }
.siq-facts div { border-top: 1px solid #d8e0e1; padding: .65rem 0 .8rem; }
.siq-facts dt { color: #566a6f; font-size: .86rem; font-weight: 400; }
.siq-facts dd { margin: .1rem 0 0 !important; font-weight: 650; font-size: 1.12rem; line-height: 1.3; }
.siq-facts small { display: block; color: #566a6f; font-weight: 400; font-size: .84rem; }
.siq-dot { display: inline-block; width: .65rem; height: .65rem; border-radius: 2px; margin-right: .4rem; }

.siq-message { font-size: 1.12rem; line-height: 1.75; max-width: 70ch; margin: .2rem 0 .5rem;
  overflow-wrap: anywhere; }
.siq-message mark { color: inherit; padding: .12em .1em; border-radius: 2px; }
.siq-points { width: 100%; border-collapse: collapse; max-width: 34rem; }
.siq-points td { border: 0; border-top: 1px solid #d8e0e1; padding: .45rem 0; }
.siq-points td:last-child { text-align: right; font-variant-numeric: tabular-nums; font-weight: 650; }

/* The table toolbar would sit on top of the Export button. */
[class*="st-key-table-"] [data-testid="stElementToolbar"] { display: none; }

@media (max-width: 640px) {
  .siq-flow-row { grid-template-columns: 1fr; gap: .5rem; }
  .siq-flow-labels b { font-size: 1.1rem; }
}
</style>
"""


def apply_theme() -> None:
    st.html(_CSS)
