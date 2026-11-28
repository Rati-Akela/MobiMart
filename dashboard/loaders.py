"""Cached readers for the pipeline outputs, plus the what-if recomputation."""

from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from mobimart import config as C
from mobimart import inventory

DATA = C.DATA_DIR


@st.cache_data(show_spinner=False)
def products() -> pd.DataFrame:
    return pd.read_csv(DATA / "products.csv", parse_dates=["launch_date"])


@st.cache_data(show_spinner=False)
def stores() -> pd.DataFrame:
    return pd.read_csv(DATA / "stores.csv")


@st.cache_data(show_spinner="Loading sales history...")
def sales() -> pd.DataFrame:
    """Daily sales joined with product and store attributes."""
    df = pd.read_csv(
        DATA / "sales_history.csv",
        parse_dates=["date"],
        dtype={"store_id": "category", "model_id": "category"},
    )
    df = df.merge(products()[["model_id", "model_name", "segment"]], on="model_id")
    return df.merge(stores()[["store_id", "city"]], on="store_id")


@st.cache_data(show_spinner=False)
def predictions() -> pd.DataFrame:
    return pd.read_csv(DATA / "test_predictions.csv", parse_dates=["date"])


@st.cache_data(show_spinner=False)
def comparison() -> pd.DataFrame:
    return pd.read_csv(DATA / "model_comparison.csv")


@st.cache_data(show_spinner=False)
def importance() -> pd.DataFrame:
    return pd.read_csv(DATA / "feature_importance.csv")


@st.cache_data(show_spinner=False)
def metrics() -> dict:
    return json.loads((DATA / "metrics.json").read_text())


@st.cache_data(show_spinner=False)
def base_plan() -> pd.DataFrame:
    """Forecast demand and on-hand stock per store x model (safety stock is applied on top)."""
    cols = ["store_id", "model_id", "segment", "forecast_demand", "current_inventory"]
    return pd.read_csv(DATA / "final_inventory_allocation.csv", usecols=cols)


@st.cache_data(show_spinner=False)
def scenario(safety_pct: float) -> dict[str, pd.DataFrame]:
    """Recompute allocation, transfers and EOL markdowns for a given safety-stock level."""
    alloc = inventory.compute_gaps(base_plan(), safety_pct)
    alloc = alloc.merge(stores()[["store_id", "city"]], on="store_id")
    transfers = inventory.recommend_transfers(alloc)
    eol = inventory.eol_recommendations(alloc, products(), transfers)
    return {"alloc": alloc, "transfers": transfers, "eol": eol}
