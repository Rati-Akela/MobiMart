import numpy as np
import pandas as pd
import pytest

from mobimart import config as C
from mobimart import forecast


@pytest.fixture(scope="module")
def small():
    """3 stores x 4 models over May-Aug 2026 so the Jul-1 split has train and test rows."""
    rng = np.random.default_rng(0)
    dates = pd.date_range("2026-04-01", "2026-08-31")
    stores, models = ["S01", "S02", "S03"], ["P001", "P002", "P003", "P004"]
    idx = pd.MultiIndex.from_product([dates, stores, models], names=["date", "store_id", "model_id"])
    sales = idx.to_frame(index=False)
    sales["units_sold"] = rng.poisson(5, len(sales))
    sales["selling_price"] = 10_000
    sales["revenue"] = sales["units_sold"] * 10_000
    products = pd.DataFrame(
        {
            "model_id": models,
            "segment": ["Budget"] * 4,
            "price": [10_000] * 4,
            "launch_date": pd.to_datetime(["2025-01-01", "2026-06-15", "2025-01-01", "2025-01-01"]),
            "successor_model": ["P002", None, None, None],
        }
    )
    return sales, products


def test_rolling_feature_uses_only_past_days(small):
    df = forecast.build_features(*small)
    one = df[(df["store_id"] == "S01") & (df["model_id"] == "P001")].reset_index(drop=True)
    assert one["rolling_7d"].iloc[:7].isna().all()
    expected = one["units_sold"].iloc[10:17].mean()  # days 10..16
    assert one["rolling_7d"].iloc[17] == pytest.approx(expected)


def test_flags(small):
    df = forecast.build_features(*small)
    assert df["is_festival"].eq(0).all()  # Apr-Aug has no festival month
    p001 = df[df["model_id"] == "P001"]
    assert p001.loc[p001["date"] < "2026-06-15", "successor_live"].eq(0).all()
    assert p001.loc[p001["date"] >= "2026-06-15", "successor_live"].eq(1).all()
    assert df.loc[df["model_id"] == "P003", "successor_live"].eq(0).all()


def test_split_has_no_overlap(small):
    df = forecast.build_features(*small)
    train, test = forecast.split_train_test(df)
    assert train["date"].max() < pd.Timestamp(C.TEST_START) <= test["date"].min()
    assert len(train) + len(test) == len(df)


def test_design_matrix_columns_match_between_splits(small):
    df = forecast.build_features(*small)
    train, test = forecast.split_train_test(df)
    levels = forecast.category_levels(df)
    assert list(forecast.design_matrix(train, levels).columns) == list(forecast.design_matrix(test, levels).columns)


def test_comparison_table_predictions_and_importance(small):
    df = forecast.build_features(*small)
    out = forecast.evaluate_models(df)
    comp = out["comparison"]
    assert list(comp["Model"]) == ["7-Day Baseline", "28-Day Baseline", "Random Forest", "Hist. Gradient Boosting"]
    assert (comp["MAE"] > 0).all() and (comp["RMSE"] >= comp["MAE"]).all()
    pred = out["predictions"]
    assert pred["date"].min() >= pd.Timestamp(C.TEST_START)
    assert pred["forecast"].notna().all()
    assert out["importance"]["importance"].sum() == pytest.approx(1.0)
    assert "rolling_7d" in set(out["importance"]["feature"])


def test_metrics_helper():
    m = forecast.metrics([1, 2, 3], [1, 2, 5])
    assert m["MAE"] == pytest.approx(2 / 3)
    assert m["RMSE"] == pytest.approx(np.sqrt(4 / 3))
