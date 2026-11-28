import pandas as pd
import pytest

from mobimart import inventory


def make_alloc(rows):
    df = pd.DataFrame(rows, columns=["store_id", "model_id", "segment", "forecast_demand", "current_inventory"])
    return inventory.compute_gaps(df, safety_pct=0.0)


def test_compute_gaps_algebra():
    df = pd.DataFrame(
        {"store_id": ["A", "B"], "model_id": ["M", "M"], "forecast_demand": [100, 100], "current_inventory": [90, 130]}
    )
    out = inventory.compute_gaps(df, 0.2)
    assert out["safety_stock"].tolist() == [20, 20]
    assert out["recommended_inventory"].tolist() == [120, 120]
    assert out["shortage_inventory"].tolist() == [30, 0]
    assert out["excess_inventory"].tolist() == [0, 10]
    assert (out["excess_inventory"] * out["shortage_inventory"] == 0).all()


def test_transfer_example():
    alloc = make_alloc(
        [
            ("A", "M1", "Budget", 100, 160),  # +60
            ("B", "M1", "Budget", 100, 130),  # +30
            ("C", "M1", "Budget", 100, 40),  # -60
            ("D", "M1", "Budget", 100, 90),  # -10
        ]
    )
    t = inventory.recommend_transfers(alloc)
    assert t["transfer_quantity"].sum() == 70  # shortage 70 < excess 90
    assert set(t["to_store"]) == {"C", "D"}
    assert t[t["to_store"] == "C"]["transfer_quantity"].sum() == 60


def test_transfers_conserve_stock_on_real_scale(products):
    import numpy as np

    rng = np.random.default_rng(0)
    rows = [
        (f"S{s:02d}", m, "Budget", int(d), int(d * 1.2 * f))
        for m in ["P001", "P002", "P003"]
        for s, d, f in zip(range(25), rng.integers(50, 400, 25), rng.uniform(0.7, 1.3, 25), strict=True)
    ]
    alloc = inventory.compute_gaps(
        pd.DataFrame(rows, columns=["store_id", "model_id", "segment", "forecast_demand", "current_inventory"])
    )
    t = inventory.recommend_transfers(alloc)

    assert (t["from_store"] != t["to_store"]).all()
    assert (t["transfer_quantity"] > 0).all()
    for model, g in alloc.groupby("model_id"):
        moved = t[t["model_id"] == model]["transfer_quantity"].sum()
        assert moved == min(g["excess_inventory"].sum(), g["shortage_inventory"].sum())
    sent = t.groupby(["from_store", "model_id"])["transfer_quantity"].sum()
    received = t.groupby(["to_store", "model_id"])["transfer_quantity"].sum()
    ex = alloc.set_index(["store_id", "model_id"])
    for (store, model), qty in sent.items():
        assert qty <= ex.loc[(store, model), "excess_inventory"]
    for (store, model), qty in received.items():
        assert qty <= ex.loc[(store, model), "shortage_inventory"]


def test_no_transfers_when_balanced():
    alloc = make_alloc([("A", "M", "Budget", 10, 10), ("B", "M", "Budget", 10, 10)])
    assert inventory.recommend_transfers(alloc).empty


def test_eol_only_marks_down_stock_transfers_cannot_place(products):
    old = "P001"
    new = products.set_index("model_id").loc[old, "successor_model"]
    alloc = make_alloc(
        [
            ("A", old, "Budget", 100, 200),  # +100 excess
            ("B", old, "Budget", 100, 60),  # -40 short -> absorbs 40 from A
            ("A", "P010", "Budget", 100, 300),  # not an EOL model
        ]
    )
    t = inventory.recommend_transfers(alloc)
    eol = inventory.eol_recommendations(alloc, products, t)

    assert set(eol["model_id"]) == {old}
    a = eol.set_index("store_id").loc["A"]
    assert (a["excess_inventory"], a["shipped_out"], a["markdown_units"]) == (100, 40, 60)
    assert a["recommendation"] == "MARKDOWN"
    assert a["capital_at_risk"] == 60 * a["price"]
    assert eol.set_index("store_id").loc["B", "recommendation"] == "NORMAL"
    assert a["successor_model"] == new
    assert (eol["markdown_units"] >= 0).all()


def test_simulated_inventory_is_seeded_and_bounded():
    plan = pd.DataFrame({"forecast_demand": [100] * 500})
    a, b = inventory.simulate_current_inventory(plan, 1), inventory.simulate_current_inventory(plan, 1)
    assert a.equals(b)
    assert a.between(0.7 * 120 - 1, 1.3 * 120 + 1).all()


@pytest.mark.parametrize("pct", [0.0, 0.2, 0.5])
def test_higher_safety_stock_never_lowers_requirement(pct):
    df = pd.DataFrame({"store_id": ["A"], "model_id": ["M"], "forecast_demand": [100], "current_inventory": [100]})
    assert inventory.compute_gaps(df, pct)["recommended_inventory"].iloc[0] == 100 + round(100 * pct)
