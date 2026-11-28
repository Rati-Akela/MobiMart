"""Forecast page: model comparison, actual vs predicted, feature importance."""

from __future__ import annotations

import altair as alt
import streamlit as st

from . import loaders as L
from .ui import BLUE, GRAY, ORANGE, kpi_row, page_header, show


def render() -> None:
    page_header(
        "Demand forecast",
        "Models are trained on Sep 2025 - Jun 2026 and scored on the unseen Jul - Aug 2026 window.",
    )
    comp, preds = L.comparison(), L.predictions()
    best_base = comp[comp["Model"].str.contains("Baseline")].sort_values("MAE").iloc[0]
    rf = comp[comp["Model"] == "Random Forest"].iloc[0]
    seven = comp[comp["Model"] == "7-Day Baseline"].iloc[0]

    kpi_row(
        [
            ("Random Forest MAE", f"{rf['MAE']:.3f}", "Mean absolute error, units per store-model-day"),
            ("Random Forest RMSE", f"{rf['RMSE']:.3f}", None),
            (
                "MAE vs 7-day mean",
                f"-{(1 - rf['MAE'] / seven['MAE']):.1%}",
                "Change in error against the 7-day rolling mean",
            ),
            (
                "MAE vs best baseline",
                f"-{(1 - rf['MAE'] / best_base['MAE']):.1%}",
                f"Best baseline: {best_base['Model']}",
            ),
        ]
    )

    left, right = st.columns(2)
    with left:
        st.subheader("Model comparison")
        long = comp.melt("Model", var_name="metric", value_name="error")
        chart = (
            alt.Chart(long)
            .mark_bar()
            .encode(
                x=alt.X("metric:N", title=None, axis=alt.Axis(labelAngle=0)),
                xOffset="Model:N",
                y=alt.Y("error:Q", title="Error (lower is better)"),
                color=alt.Color(
                    "Model:N",
                    scale=alt.Scale(
                        domain=list(comp["Model"]),
                        range=[GRAY, "#CBD5E1", BLUE, "#7C93C9"][: len(comp)],
                    ),
                    title=None,
                    legend=alt.Legend(columns=2),
                ),
                tooltip=["Model", "metric", alt.Tooltip("error:Q", format=".4f")],
            )
        )
        show(chart, 300)
    with right:
        st.subheader("What drives the forecast")
        imp = L.importance().head(8)
        chart = (
            alt.Chart(imp)
            .mark_bar(color=BLUE)
            .encode(
                y=alt.Y("feature:N", sort="-x", title=None),
                x=alt.X("importance:Q", title="Share of importance", axis=alt.Axis(format="%")),
                tooltip=["feature", alt.Tooltip("importance:Q", format=".1%")],
            )
        )
        show(chart, 300)

    st.info(
        "**Reading this fairly.** Every model is scored on the same Jul-Aug rows. The Random Forest "
        "only pulls ahead of the 7-day mean once it is given two facts a planner would know in advance: "
        "whether it is festival season and whether the successor model has launched. "
        "The data is synthetic with random day-to-day noise, so there is a floor on how low any model can go.",
        icon=":material/info:",
    )

    st.subheader("Actual vs forecast")
    stores = sorted(preds["store_id"].unique())
    c1, c2 = st.columns(2)
    store = c1.selectbox("Store", stores)
    models = sorted(preds.loc[preds["store_id"] == store, "model_id"].unique())
    model = c2.selectbox("Model", models, index=0)
    one = preds[(preds["store_id"] == store) & (preds["model_id"] == model)]
    long = one.melt("date", ["units_sold", "baseline", "forecast"], var_name="series", value_name="units").replace(
        {"units_sold": "Actual", "baseline": "7-day baseline", "forecast": "Random Forest"}
    )
    chart = (
        alt.Chart(long)
        .mark_line()
        .encode(
            x=alt.X("date:T", title=None),
            y=alt.Y("units:Q", title="Units / day", scale=alt.Scale(zero=False)),
            color=alt.Color(
                "series:N",
                scale=alt.Scale(domain=["Actual", "7-day baseline", "Random Forest"], range=[GRAY, ORANGE, BLUE]),
                title=None,
            ),
            strokeWidth=alt.condition(alt.datum.series == "Actual", alt.value(1.5), alt.value(2.5)),
            tooltip=["date:T", "series", alt.Tooltip("units:Q", format=".1f")],
        )
    )
    show(chart, 300)

    st.subheader("Error by segment")
    seg = (
        preds.assign(
            RF=(preds["units_sold"] - preds["forecast"]).abs(),
            Baseline=(preds["units_sold"] - preds["baseline"]).abs(),
        )
        .groupby("segment", as_index=False)[["RF", "Baseline"]]
        .mean()
        .rename(columns={"RF": "Random Forest", "Baseline": "7-day baseline"})
    )
    st.dataframe(seg.set_index("segment").round(3), width="stretch", column_config={"segment": "Segment"})
