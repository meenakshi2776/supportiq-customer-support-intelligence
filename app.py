"""SupportIQ entry point. Run with: streamlit run app.py"""

import streamlit as st

from supportiq import config
from supportiq.ui.theme import apply_theme

STATIC = config.ROOT / "static"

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
        st.Page("app_pages/explorer.py", title="Ticket explorer", icon=":material/search:"),
    ],
    "Reference": [
        st.Page("app_pages/performance.py", title="Model performance", icon=":material/fact_check:"),
        st.Page("app_pages/about.py", title="About", icon=":material/info:"),
    ],
}
page = st.navigation(pages)
with st.sidebar:
    st.caption("Data: public tweets to US airlines, 16 to 24 February 2015. Not live.")
page.run()
