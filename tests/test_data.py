import pandas as pd

from mobimart import config as C
from mobimart import data


def test_catalogue_shape_and_prices(products):
    assert len(products) == 60
    assert products["model_id"].is_unique
    assert products["segment"].value_counts().to_dict() == {s: p["count"] for s, p in C.PRODUCT_PLAN.items()}
    for segment, plan in C.PRODUCT_PLAN.items():
        prices = products.loc[products["segment"] == segment, "price"]
        assert prices.between(plan["min_price"], plan["max_price"]).all()


def test_successor_launches_after_original(products):
    p = products.set_index("model_id")
    launch = pd.to_datetime(p["launch_date"])
    assert set(products.loc[products["successor_model"].notna(), "model_id"]) == set(C.SUCCESSOR_PAIRS)
    for old, new in C.SUCCESSOR_PAIRS.items():
        assert launch[new] > launch[old]
        assert launch[new] <= pd.Timestamp(C.SALES_END)


def test_generation_is_reproducible(stores):
    a, b = data.generate_products(7), data.generate_products(7)
    pd.testing.assert_frame_equal(a, b)
    assert not a.equals(data.generate_products(8))


def test_sales_shape_and_integrity(sales, products, stores):
    assert len(sales) == 365 * len(stores) * len(products)
    assert sales["date"].min() == pd.Timestamp(C.SALES_START)
    assert sales["date"].max() == pd.Timestamp(C.SALES_END)
    assert (sales["units_sold"] >= 0).all()
    assert (sales["revenue"] == sales["units_sold"] * sales["selling_price"]).all()
    assert not sales.duplicated(["date", "store_id", "model_id"]).any()


def test_festival_season_lifts_demand(sales):
    monthly = sales.groupby(sales["date"].dt.month)["units_sold"].sum()
    normal = monthly.drop([10, 11]).mean()
    assert 2.5 < monthly[[10, 11]].mean() / normal < 3.5


def test_successor_launch_halves_old_model_sales(sales, products):
    p = products.set_index("model_id")
    old, new = "P001", C.SUCCESSOR_PAIRS["P001"]
    launch = pd.Timestamp(p.loc[new, "launch_date"])
    s = sales[sales["model_id"] == old]
    # compare like with like: exclude festival months where demand triples
    s = s[~s["date"].dt.month.isin(C.FESTIVAL_MONTHS)]
    before, after = s[s["date"] < launch]["units_sold"].mean(), s[s["date"] >= launch]["units_sold"].mean()
    assert 0.4 < after / before < 0.6
