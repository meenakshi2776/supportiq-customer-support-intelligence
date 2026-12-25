"""SupportIQ entry point. Run with: streamlit run app.py"""

import streamlit as st

from supportiq import config
from supportiq.ui.components import LIVE, ORIGINAL, UPLOADED, active_source
from supportiq.ui.theme import apply_theme

STATIC = config.ROOT / "static"


def use_chosen_source() -> None:
    st.session_state.source = st.session_state.source_switch


st.set_page_config(page_title="SupportIQ", page_icon=str(STATIC / "icon.svg"), layout="wide")
apply_theme()
st.logo(str(STATIC / "logo-light.svg"), size="large", icon_image=str(STATIC / "icon.svg"))

pages = {
    "Reporting": [
        st.Page("app_pages/overview.py", title="Overview", icon=":material/dashboard:", default=True),
        st.Page("app_pages/analytics.py", title="Analytics", icon=":material/monitoring:"),
    ],
    "Tickets": [
        st.Page("app_pages/analyse.py", title="Ticket analysis", icon=":material/rate_review:"),
        st.Page("app_pages/live.py", title="Live tickets", icon=":material/sensors:"),
        st.Page("app_pages/upload.py", title="Upload tickets", icon=":material/upload_file:"),
        st.Page("app_pages/explorer.py", title="Ticket explorer", icon=":material/search:"),
    ],
    "Reference": [
        st.Page("app_pages/performance.py", title="Model performance", icon=":material/fact_check:"),
        st.Page("app_pages/about.py", title="About", icon=":material/info:"),
    ],
}
page = st.navigation(pages)
with st.sidebar:
    # Pages also change the source, so the switch is set from it on every run.
    st.session_state.source_switch = active_source()
    st.radio(
        "Data shown in reports",
        [ORIGINAL, LIVE, *([UPLOADED] if "upload" in st.session_state else [])],
        key="source_switch",
        on_change=use_chosen_source,
    )
    st.caption(
        {
            ORIGINAL: "Public tweets to US airlines, 16 to 24 February 2015, labelled by people.",
            LIVE: "Demo tickets sent through the public form, with predicted labels.",
            UPLOADED: "Your uploaded tickets, with predicted labels.",
        }[active_source()]
    )
page.run()
