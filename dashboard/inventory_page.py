"""Inventory page: requirement vs on-hand, excess and shortage, by store and segment."""

from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from . import loaders as L
from .ui import BLUE, ORANGE, SEGMENT_SCALE, kpi_row, num, page_header, show


def render(safety_pct: float) -> None:
    page_header(
        "Inventory plan",
        f"Required stock = forecast demand + {safety_pct:.0%} safety stock. Change the safety level in the sidebar.",
    )
    alloc = L.scenario(safety_pct)["alloc"]

    segs = st.multiselect("Segments", list(SEGMENT_SCALE.domain), default=list(SEGMENT_SCALE.domain))
    view = alloc[alloc["segment"].isin(segs)]
    if view.empty:
        st.warning("Pick at least one segment.")
        return

    req, cur = view["recommended_inventory"].sum(), view["current_inventory"].sum()
    kpi_row(
        [
            ("Required", num(req), "Forecast demand plus safety stock"),
            ("On hand", num(cur), "Simulated current stock"),
            ("Excess", num(view["excess_inventory"].sum()), "Units above requirement, summed over store-model cells"),
            (
                "Shortage",
                num(view["shortage_inventory"].sum()),
                "Units below requirement, summed over store-model cells",
            ),
        ]
    )

    st.subheader("Net position by store")
    by_store = view.groupby(["store_id", "city"], as_index=False)[["excess_inventory", "shortage_inventory"]].sum()
    long = pd.concat(
        [
            by_store.assign(kind="Excess", units=by_store["excess_inventory"]),
            by_store.assign(kind="Shortage", units=-by_store["shortage_inventory"]),
        ]
    )
    chart = (
        alt.Chart(long)
        .mark_bar()
        .encode(
            x=alt.X("store_id:N", title=None, sort=sorted(by_store["store_id"])),
            y=alt.Y("units:Q", title="Units (shortage below zero)"),
            color=alt.Color("kind:N", scale=alt.Scale(domain=["Excess", "Shortage"], range=[BLUE, ORANGE]), title=None),
            tooltip=["store_id", "city", "kind", alt.Tooltip("units:Q", format=",")],
        )
    )
    show(chart, 300)

    st.subheader("Where the gaps sit: store x segment")
    heat = view.groupby(["store_id", "segment"], as_index=False)["inventory_gap"].sum()
    limit = float(heat["inventory_gap"].abs().max()) or 1.0
    chart = (
        alt.Chart(heat)
        .mark_rect()
        .encode(
            x=alt.X("segment:N", sort=list(SEGMENT_SCALE.domain), title=None, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("store_id:N", title=None),
            color=alt.Color(
                "inventory_gap:Q",
                scale=alt.Scale(domain=[-limit, 0, limit], range=[ORANGE, "#F8FAFC", BLUE]),
                title="Net units",
            ),
            tooltip=["store_id", "segment", alt.Tooltip("inventory_gap:Q", format="+,")],
        )
    )
    show(chart, 520)
    st.caption("Blue = overstocked, orange = short. Cells with both signs cancel here, so see the table below.")

    st.subheader("Store x model detail")
    cols = [
        "store_id",
        "city",
        "model_id",
        "segment",
        "forecast_demand",
        "safety_stock",
        "recommended_inventory",
        "current_inventory",
        "excess_inventory",
        "shortage_inventory",
    ]
    st.dataframe(view[cols].sort_values("shortage_inventory", ascending=False), width="stretch", hide_index=True)
    st.download_button("Download CSV", view[cols].to_csv(index=False), "inventory_allocation.csv", "text/csv")
