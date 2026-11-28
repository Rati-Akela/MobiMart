"""MobiMart dashboard entry point:  streamlit run app.py"""

import streamlit as st

from dashboard import eol_page, forecast, inventory_page, overview, transfers_page
from mobimart import config as C

st.set_page_config(page_title="MobiMart", page_icon=":material/smartphone:", layout="wide")

with st.sidebar:
    st.header("Planning scenario")
    safety = st.slider(
        "Safety stock",
        min_value=0,
        max_value=50,
        value=int(C.SAFETY_STOCK_PCT * 100),
        step=5,
        format="%d%%",
        help="Extra stock held on top of forecast demand. Inventory, transfers and markdowns all recompute.",
    )
    st.caption("The Inventory, Transfers and End of life pages react to this slider.")

pct = safety / 100

pages = [
    st.Page(overview.render, title="Overview", icon=":material/dashboard:", url_path="overview", default=True),
    st.Page(forecast.render, title="Forecast", icon=":material/show_chart:", url_path="forecast"),
    st.Page(lambda: inventory_page.render(pct), title="Inventory", icon=":material/inventory_2:", url_path="inventory"),
    st.Page(
        lambda: transfers_page.render(pct), title="Transfers", icon=":material/local_shipping:", url_path="transfers"
    ),
    st.Page(lambda: eol_page.render(pct), title="End of life", icon=":material/sell:", url_path="end-of-life"),
]
st.navigation(pages).run()
