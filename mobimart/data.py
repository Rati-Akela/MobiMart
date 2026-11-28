"""Seeded synthetic data generation: product catalogue and daily store-level sales."""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C


def generate_products(seed: int = C.SEED) -> pd.DataFrame:
    """Build the 60-model catalogue with prices, launch dates and successor links."""
    rng = np.random.default_rng(seed)
    first, last = pd.Timestamp("2025-01-01"), pd.Timestamp("2026-08-01")
    span = (last - first).days

    rows, n = [], 1
    for segment, plan in C.PRODUCT_PLAN.items():
        for i in range(plan["count"]):
            rows.append(
                {
                    "model_id": f"P{n:03d}",
                    "model_name": f"Mobi {segment[:2].upper()} {i + 1}",
                    "price": int(rng.integers(plan["min_price"], plan["max_price"] + 1)),
                    "segment": segment,
                    "launch_date": first + pd.Timedelta(days=int(rng.integers(0, span + 1))),
                }
            )
            n += 1
    products = pd.DataFrame(rows).set_index("model_id", drop=False).rename_axis(None)

    # A successor always launches 4-10 months after the model it replaces, and never after the
    # end of the sales window, so every successor pair has a visible cannibalisation effect.
    cap = pd.Timestamp(C.SALES_END) - pd.Timedelta(days=10)
    for old, new in C.SUCCESSOR_PAIRS.items():
        old_launch = pd.Timestamp("2025-01-01") + pd.Timedelta(days=int(rng.integers(0, 330)))
        gap = int(rng.integers(120, 300))
        products.loc[old, "launch_date"] = old_launch
        products.loc[new, "launch_date"] = min(old_launch + pd.Timedelta(days=gap), cap)

    products["successor_model"] = pd.Series(C.SUCCESSOR_PAIRS)
    products["launch_date"] = pd.to_datetime(products["launch_date"]).dt.date
    return products.sort_values(["launch_date", "model_id"]).reset_index(drop=True)[
        ["model_id", "model_name", "price", "segment", "launch_date", "successor_model"]
    ]


def festival_factor(dates: pd.DatetimeIndex) -> np.ndarray:
    """Demand multiplier per date (festival season boosts demand)."""
    return np.where(dates.month.isin(C.FESTIVAL_MONTHS), C.FESTIVAL_FACTOR, 1.0)


def generate_sales(products: pd.DataFrame, stores: pd.DataFrame, seed: int = C.SEED) -> pd.DataFrame:
    """Simulate daily units sold for every (date, store, model).

    expected = base[segment] * store_factor[store segment, product segment]
               * festival(date) * cannibalisation(model, date) * U(0.8, 1.2)
    """
    rng = np.random.default_rng(seed + 1)
    dates = pd.date_range(C.SALES_START, C.SALES_END, freq="D")
    products = products.sort_values("model_id").reset_index(drop=True)
    stores = stores.reset_index(drop=True)

    base = products["segment"].map(C.BASE_DEMAND).to_numpy(float)  # (P,)
    store_factor = np.array(
        [[C.STORE_FACTORS[s][p] for p in products["segment"]] for s in stores["customer_segment"]]
    )  # (S, P)

    # (D, P): 0.5 once the successor has launched, else 1
    launch = pd.to_datetime(products.set_index("model_id")["launch_date"])
    cannibal = np.ones((len(dates), len(products)))
    for j, row in products.iterrows():
        successor = row["successor_model"]
        if pd.notna(successor):
            cannibal[dates >= launch[successor], j] = C.CANNIBALIZATION_FACTOR

    noise = rng.uniform(*C.NOISE_RANGE, size=(len(dates), len(stores), len(products)))
    expected = (
        base[None, None, :]
        * store_factor[None, :, :]
        * festival_factor(dates)[:, None, None]
        * cannibal[:, None, :]
        * noise
    )
    units = np.maximum(0, np.rint(expected)).astype(np.int32)

    d_idx, s_idx, p_idx = np.meshgrid(
        np.arange(len(dates)), np.arange(len(stores)), np.arange(len(products)), indexing="ij"
    )
    price = products["price"].to_numpy()[p_idx.ravel()]
    return pd.DataFrame(
        {
            "date": dates[d_idx.ravel()],
            "store_id": stores["store_id"].to_numpy()[s_idx.ravel()],
            "model_id": products["model_id"].to_numpy()[p_idx.ravel()],
            "units_sold": units.ravel(),
            "selling_price": price,
            "revenue": units.ravel().astype(np.int64) * price,
        }
    )
