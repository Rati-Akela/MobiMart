"""Overview page: headline KPIs, sales trend, segment mix, product lifecycle."""

from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from . import loaders as L
from .ui import BLUE, GRAY, SEGMENT_SCALE, inr, kpi_row, num, page_header, show


def render() -> None:
    page_header(
        "MobiMart overview",
        "A year of simulated sales (Sep 2025 - Aug 2026) across 25 stores and 60 phone models.",
    )
    sales, prods = L.sales(), L.products()
    comp = L.comparison().set_index("Model")

    best = comp.loc["Random Forest", "MAE"]
    base = comp.loc["28-Day Baseline", "MAE"]
    kpi_row(
        [
            ("Revenue", inr(sales["revenue"].sum()), "Sum of units x selling price, full year"),
            ("Units sold", num(sales["units_sold"].sum()), None),
            ("Stores / models", f"{sales['store_id'].nunique()} / {sales['model_id'].nunique()}", None),
            (
                "Forecast MAE",
                f"{best:.3f}",
                f"Units per store-model-day, Random Forest on the Jul-Aug 2026 hold-out. "
                f"Best simple baseline (28-day mean): {base:.3f}.",
            ),
        ]
    )

    left, right = st.columns([3, 2])
    with left:
        st.subheader("Monthly units sold")
        monthly = (
            sales.assign(month=sales["date"].dt.to_period("M").dt.to_timestamp())
            .groupby(["month", "segment"], observed=True, as_index=False)["units_sold"]
            .sum()
        )
        chart = (
            alt.Chart(monthly)
            .mark_bar()
            .encode(
                x=alt.X("month:T", title=None, axis=alt.Axis(format="%b %y")),
                y=alt.Y("units_sold:Q", title="Units"),
                color=alt.Color("segment:N", scale=SEGMENT_SCALE, title=None),
                tooltip=["month:T", "segment", alt.Tooltip("units_sold:Q", format=",")],
            )
        )
        show(chart)
        st.caption("Festival season (Oct-Nov) triples demand; the planner has to see that coming.")
    with right:
        st.subheader("Revenue by segment")
        seg = sales.groupby("segment", observed=True, as_index=False)["revenue"].sum()
        seg["share"] = seg["revenue"] / seg["revenue"].sum()
        chart = (
            alt.Chart(seg)
            .mark_bar()
            .encode(
                y=alt.Y("segment:N", sort=list(SEGMENT_SCALE.domain), title=None),
                x=alt.X("share:Q", title="Share of revenue", axis=alt.Axis(format="%")),
                color=alt.Color("segment:N", scale=SEGMENT_SCALE, legend=None),
                tooltip=["segment", alt.Tooltip("revenue:Q", format=",.0f"), alt.Tooltip("share:Q", format=".1%")],
            )
        )
        show(chart)
        st.caption("Flagship and Premium sell fewer units but dominate revenue.")

    st.subheader("Product lifecycle: what a successor launch does")
    pairs = prods[prods["successor_model"].notna()].sort_values("launch_date")
    pick = st.selectbox(
        "Model that gets replaced",
        pairs["model_id"],
        format_func=lambda m: f"{m} -> {pairs.set_index('model_id').loc[m, 'successor_model']}",
    )
    successor = pairs.set_index("model_id").loc[pick, "successor_model"]
    launch = prods.set_index("model_id").loc[successor, "launch_date"]
    weekly = (
        sales[sales["model_id"] == pick]
        .assign(week=lambda d: d["date"].dt.to_period("W").dt.start_time)
        .groupby("week", as_index=False)["units_sold"]
        .sum()
    )
    weekly = weekly[weekly["week"] < weekly["week"].max()]  # drop the partial last week
    line = (
        alt.Chart(weekly)
        .mark_line(color=BLUE)
        .encode(x=alt.X("week:T", title=None), y=alt.Y("units_sold:Q", title="Units / week (all stores)"))
    )
    rule = (
        alt.Chart(pd.DataFrame({"d": [launch], "label": [f"{successor} launches"]}))
        .mark_rule(color=GRAY, strokeDash=[5, 4])
        .encode(x="d:T")
    )
    text = (
        alt.Chart(pd.DataFrame({"d": [launch], "label": [f"{successor} launches"]}))
        .mark_text(align="left", dx=6, dy=-4, baseline="bottom", color=GRAY)
        .encode(x="d:T", y=alt.value(12), text="label")
    )
    show(line + rule + text, 280)
    st.caption(
        "Sales of the old model drop by half once its successor is on shelves. "
        "That stock is what the End-of-Life page flags for markdown."
    )
