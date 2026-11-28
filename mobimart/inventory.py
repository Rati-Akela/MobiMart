"""Inventory planning: requirement, excess/shortage, store-to-store transfers, EOL markdowns."""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C


def aggregate_forecast(predictions: pd.DataFrame) -> pd.DataFrame:
    """Sum rounded, non-negative daily forecasts into one demand figure per store x model."""
    p = predictions.assign(forecast_demand=predictions["forecast"].clip(lower=0).round().astype(int))
    return p.groupby(["store_id", "model_id", "segment"], as_index=False)["forecast_demand"].sum()


def simulate_current_inventory(plan: pd.DataFrame, seed: int = C.SEED) -> pd.Series:
    """Stand-in for a real stock feed: on-hand units = recommendation x U(0.7, 1.3)."""
    rng = np.random.default_rng(seed)
    factor = rng.uniform(*C.CURRENT_STOCK_RANGE, size=len(plan))
    base = plan["forecast_demand"] * (1 + C.SAFETY_STOCK_PCT)  # fixed reference, independent of what-ifs
    return pd.Series((base * factor).round().astype(int), index=plan.index, name="current_inventory")


def compute_gaps(df: pd.DataFrame, safety_pct: float = C.SAFETY_STOCK_PCT) -> pd.DataFrame:
    """Add safety stock, recommended inventory and the excess / shortage columns."""
    out = df.copy()
    out["safety_stock"] = (out["forecast_demand"] * safety_pct).round().astype(int)
    out["recommended_inventory"] = out["forecast_demand"] + out["safety_stock"]
    out["inventory_gap"] = out["current_inventory"] - out["recommended_inventory"]
    out["excess_inventory"] = out["inventory_gap"].clip(lower=0)
    out["shortage_inventory"] = (-out["inventory_gap"]).clip(lower=0)
    return out


def recommend_transfers(alloc: pd.DataFrame) -> pd.DataFrame:
    """Greedy rebalancing, model by model: largest shortage is served from the largest excess.

    Largest-first keeps the number of shipments low. Total moved per model always equals
    min(total excess, total shortage), so no stock is invented or over-shipped.
    """
    moves = []
    for model_id, g in alloc.groupby("model_id", sort=True):
        short = g[g["shortage_inventory"] > 0].sort_values(["shortage_inventory", "store_id"], ascending=[False, True])
        excess = g[g["excess_inventory"] > 0].sort_values(["excess_inventory", "store_id"], ascending=[False, True])
        supply = dict(zip(excess["store_id"], excess["excess_inventory"].astype(int), strict=True))
        for to_store, need in zip(short["store_id"], short["shortage_inventory"].astype(int), strict=True):
            for from_store in list(supply):
                if need == 0:
                    break
                qty = min(need, supply[from_store])
                if qty > 0:
                    moves.append((model_id, from_store, to_store, qty))
                    supply[from_store] -= qty
                    need -= qty
                if supply[from_store] == 0:
                    del supply[from_store]
    return pd.DataFrame(moves, columns=["model_id", "from_store", "to_store", "transfer_quantity"])


def eol_recommendations(alloc: pd.DataFrame, products: pd.DataFrame, transfers: pd.DataFrame) -> pd.DataFrame:
    """For models being replaced by a successor: mark down only stock transfers cannot absorb."""
    eol = products.loc[products["successor_model"].notna(), ["model_id", "price", "successor_model"]]
    out = alloc[alloc["model_id"].isin(eol["model_id"])].merge(eol, on="model_id", how="left")

    shipped = transfers.groupby(["from_store", "model_id"], as_index=False)["transfer_quantity"].sum()
    shipped = shipped.rename(columns={"from_store": "store_id", "transfer_quantity": "shipped_out"})
    out = out.merge(shipped, on=["store_id", "model_id"], how="left")
    out["shipped_out"] = out["shipped_out"].fillna(0).astype(int)

    out["markdown_units"] = out["excess_inventory"] - out["shipped_out"]
    out["recommendation"] = np.where(out["markdown_units"] > 0, "MARKDOWN", "NORMAL")
    out["capital_at_risk"] = out["markdown_units"] * out["price"]
    return out.reset_index(drop=True)


def kpis(alloc: pd.DataFrame, transfers: pd.DataFrame, eol: pd.DataFrame) -> dict[str, int]:
    md = eol[eol["recommendation"] == "MARKDOWN"]
    return {
        "required_inventory": int(alloc["recommended_inventory"].sum()),
        "current_inventory": int(alloc["current_inventory"].sum()),
        "excess_inventory": int(alloc["excess_inventory"].sum()),
        "shortage_inventory": int(alloc["shortage_inventory"].sum()),
        "transfer_quantity": int(transfers["transfer_quantity"].sum()),
        "transfer_recommendations": int(len(transfers)),
        "eol_markdown_units": int(md["markdown_units"].sum()),
        "eol_markdown_recommendations": int(len(md)),
        "eol_capital_at_risk": int(md["capital_at_risk"].sum()),
    }
