"""Transfers page: store-to-store rebalancing recommendations."""

from __future__ import annotations

import altair as alt
import streamlit as st

from . import loaders as L
from .ui import BLUE, SEGMENT_SCALE, kpi_row, num, page_header, show


def render(safety_pct: float) -> None:
    page_header(
        "Store-to-store transfers",
        "Move surplus units to stores that are short before buying anything new.",
    )
    s = L.scenario(safety_pct)
    alloc, transfers = s["alloc"], s["transfers"]
    if transfers.empty:
        st.info("No transfers needed at this safety-stock level.")
        return

    moved = int(transfers["transfer_quantity"].sum())
    shortage = int(alloc["shortage_inventory"].sum())
    kpi_row(
        [
            ("Shipments", num(len(transfers)), "One row = one model sent from one store to another"),
            ("Units moved", num(moved), None),
            (
                "Shortage covered",
                f"{moved / shortage:.0%}" if shortage else "n/a",
                "Share of total shortage met from internal stock",
            ),
            ("Still to procure", num(max(shortage - moved, 0)), "Shortage that internal surplus cannot cover"),
        ]
    )

    prods = L.products().set_index("model_id")["segment"]
    t = transfers.assign(segment=transfers["model_id"].map(prods))

    c1, c2, c3 = st.columns(3)
    segs = c1.multiselect("Segment", list(SEGMENT_SCALE.domain), default=list(SEGMENT_SCALE.domain))
    senders = c2.multiselect("From store", sorted(t["from_store"].unique()))
    receivers = c3.multiselect("To store", sorted(t["to_store"].unique()))
    t = t[t["segment"].isin(segs)]
    if senders:
        t = t[t["from_store"].isin(senders)]
    if receivers:
        t = t[t["to_store"].isin(receivers)]
    if t.empty:
        st.warning("No transfers match these filters.")
        return

    st.subheader("Flows between stores")
    flow = t.groupby(["from_store", "to_store"], as_index=False)["transfer_quantity"].sum()
    order = sorted(set(flow["from_store"]) | set(flow["to_store"]))
    chart = (
        alt.Chart(flow)
        .mark_rect()
        .encode(
            x=alt.X("to_store:N", sort=order, title="To store"),
            y=alt.Y("from_store:N", sort=order, title="From store", axis=alt.Axis(labelOverlap=False)),
            color=alt.Color("transfer_quantity:Q", scale=alt.Scale(range=["#DBEAFE", BLUE, "#1E3A8A"]), title="Units"),
            tooltip=["from_store", "to_store", alt.Tooltip("transfer_quantity:Q", format=",")],
        )
    )
    show(chart, 640)

    st.subheader("Shipment list")
    st.dataframe(
        t.sort_values("transfer_quantity", ascending=False),
        width="stretch",
        hide_index=True,
        column_config={"transfer_quantity": st.column_config.NumberColumn("Units", format="%d")},
    )
    st.download_button("Download CSV", t.to_csv(index=False), "inventory_transfers.csv", "text/csv")
