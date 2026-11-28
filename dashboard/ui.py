"""Shared formatting, palette and small UI helpers."""

from __future__ import annotations

import altair as alt
import streamlit as st

BLUE = "#2563EB"
ORANGE = "#EA580C"
GRAY = "#94A3B8"
INK = "#1E293B"
SEGMENT_COLORS = {"Budget": "#93C5FD", "Mid-range": "#60A5FA", "Premium": "#2563EB", "Flagship": "#1E3A8A"}
SEGMENT_SCALE = alt.Scale(domain=list(SEGMENT_COLORS), range=list(SEGMENT_COLORS.values()))


def inr(n: float) -> str:
    """Indian-style money: lakh / crore."""
    n = float(n)
    if abs(n) >= 1e7:
        return f"₹{n / 1e7:,.1f} Cr"
    if abs(n) >= 1e5:
        return f"₹{n / 1e5:,.1f} L"
    return f"₹{n:,.0f}"


def num(n: float) -> str:
    return f"{n:,.0f}"


def kpi_row(items: list[tuple[str, str, str | None]]) -> None:
    """items: (label, value, optional helper text)."""
    for col, (label, value, help_) in zip(st.columns(len(items)), items, strict=True):
        col.metric(label, value, help=help_, border=True)


def style(chart: alt.Chart, height: int = 320) -> alt.Chart:
    return (
        chart.properties(height=height)
        .configure_view(strokeWidth=0)
        .configure_axis(gridColor="#E2E8F0", domainColor="#CBD5E1", labelColor=INK, titleColor=INK)
        .configure_legend(labelColor=INK, titleColor=INK, orient="top")
    )


def show(chart: alt.Chart, height: int = 320) -> None:
    st.altair_chart(style(chart, height), width="stretch")


def page_header(title: str, caption: str) -> None:
    st.title(title)
    st.caption(caption)
