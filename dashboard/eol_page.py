"""End-of-life page: markdown candidates for models that have been replaced."""

from __future__ import annotations

import altair as alt
import streamlit as st

from . import loaders as L
from .ui import BLUE, ORANGE, inr, kpi_row, num, page_header, show


def render(safety_pct: float) -> None:
    page_header(
        "End-of-life markdowns",
        "Models with a launched successor. Only stock that transfers cannot place elsewhere is marked down.",
    )
    eol = L.scenario(safety_pct)["eol"]
    md = eol[eol["recommendation"] == "MARKDOWN"]

    kpi_row(
        [
            ("EOL models", num(eol["model_id"].nunique()), "Models that have a successor"),
            ("Markdown lines", num(len(md)), "Store-model pairs to mark down"),
            ("Units to mark down", num(md["markdown_units"].sum()), "Excess left after transfers"),
            ("Capital at risk", inr(md["capital_at_risk"].sum()), "Units x list price"),
        ]
    )
    if md.empty:
        st.success("No markdowns needed at this safety-stock level.")
        return

    by_model = md.groupby(["model_id", "successor_model"], as_index=False).agg(
        markdown_units=("markdown_units", "sum"), capital_at_risk=("capital_at_risk", "sum")
    )
    st.subheader("Capital at risk by model")
    chart = (
        alt.Chart(by_model)
        .mark_bar(color=ORANGE)
        .encode(
            x=alt.X("model_id:N", sort="-y", title=None, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("capital_at_risk:Q", title="Capital at risk (INR)", axis=alt.Axis(format="~s")),
            tooltip=[
                "model_id",
                "successor_model",
                alt.Tooltip("markdown_units:Q", format=","),
                alt.Tooltip("capital_at_risk:Q", format=",.0f"),
            ],
        )
    )
    show(chart, 300)

    st.subheader("Markdown by store")
    by_store = md.groupby("store_id", as_index=False)["markdown_units"].sum()
    chart = (
        alt.Chart(by_store)
        .mark_bar(color=BLUE)
        .encode(
            x=alt.X("store_id:N", sort="-y", title=None),
            y=alt.Y("markdown_units:Q", title="Units"),
            tooltip=["store_id", alt.Tooltip("markdown_units:Q", format=",")],
        )
    )
    show(chart, 260)

    st.subheader("Recommendation list")
    cols = [
        "store_id",
        "model_id",
        "successor_model",
        "excess_inventory",
        "shipped_out",
        "markdown_units",
        "price",
        "capital_at_risk",
    ]
    st.dataframe(md[cols].sort_values("capital_at_risk", ascending=False), width="stretch", hide_index=True)
    st.download_button("Download CSV", md[cols].to_csv(index=False), "eol_markdowns.csv", "text/csv")
