"""Demand forecasting: feature engineering, model training and evaluation."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

from . import config as C

CATEGORICAL = ["store_id", "model_id", "segment"]
NUMERIC = [
    "price",
    "day_of_week",
    "month",
    "week_of_year",
    "day_of_month",
    "is_festival",  # known in advance (calendar)
    "successor_live",  # known in advance (launch plan): 1 once the replacing model is on sale
    "rolling_7d",
]


def build_features(sales: pd.DataFrame, products: pd.DataFrame) -> pd.DataFrame:
    """Attach product attributes, calendar/launch flags and trailing means (no leakage)."""
    df = sales.merge(products[["model_id", "segment", "price"]], on="model_id", how="left")
    df = df.sort_values(["store_id", "model_id", "date"]).reset_index(drop=True)
    df["day_of_week"] = df["date"].dt.day_of_week
    df["month"] = df["date"].dt.month
    df["week_of_year"] = df["date"].dt.isocalendar().week.astype(int)
    df["day_of_month"] = df["date"].dt.day
    df["is_festival"] = df["month"].isin(C.FESTIVAL_MONTHS).astype(int)

    successor_launch = products.set_index("model_id")["successor_model"].map(
        pd.to_datetime(products.set_index("model_id")["launch_date"])
    )
    df["successor_live"] = (df["date"] >= df["model_id"].map(successor_launch)).astype(int)

    # shift(1) so a day's own sales never feed its own feature
    grouped = df.groupby(["store_id", "model_id"])["units_sold"]
    df["rolling_7d"] = grouped.transform(lambda s: s.shift(1).rolling(C.ROLLING_WINDOW).mean())
    df["rolling_28d"] = grouped.transform(lambda s: s.shift(1).rolling(28).mean())  # baseline only
    return df


def split_train_test(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Time-based split: train strictly before TEST_START, test on/after it."""
    train = df[df["date"] < C.TEST_START]
    test = df[df["date"] >= C.TEST_START]
    return train, test


def design_matrix(df: pd.DataFrame, categories: dict[str, list[str]]) -> pd.DataFrame:
    """One-hot encode with a fixed category list so train/test columns always line up."""
    X = df[NUMERIC].copy()
    for col in CATEGORICAL:
        cat = pd.Categorical(df[col], categories=categories[col])
        X = X.join(pd.get_dummies(cat, prefix=col, dtype=int).set_index(df.index))
    return X


def category_levels(df: pd.DataFrame) -> dict[str, list[str]]:
    return {col: sorted(df[col].unique()) for col in CATEGORICAL}


def metrics(y_true, y_pred) -> dict[str, float]:
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
    }


def train_random_forest(X: pd.DataFrame, y: pd.Series) -> RandomForestRegressor:
    return RandomForestRegressor(**C.RF_PARAMS).fit(X, y)


def train_hist_gb(X: pd.DataFrame, y: pd.Series) -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(max_iter=300, learning_rate=0.08, random_state=C.SEED).fit(X, y)


def evaluate_models(df: pd.DataFrame) -> dict:
    """Train on the past, score on the held-out window; every model is scored on the SAME rows.

    Returns the fitted Random Forest (used for planning), a comparison table, per-row test
    predictions and grouped feature importances.
    """
    train, test = split_train_test(df)
    train = train.dropna(subset=["rolling_7d"])
    test = test.dropna(subset=["rolling_7d"])

    levels = category_levels(df)
    X_train, X_test = design_matrix(train, levels), design_matrix(test, levels)
    y_train, y_test = train["units_sold"], test["units_sold"]

    rf = train_random_forest(X_train, y_train)
    hgb = train_hist_gb(X_train, y_train)
    rf_pred, hgb_pred = rf.predict(X_test), hgb.predict(X_test)

    comparison = pd.DataFrame(
        [
            {"Model": "7-Day Baseline", **metrics(y_test, test["rolling_7d"])},
            {"Model": "28-Day Baseline", **metrics(y_test, test["rolling_28d"])},
            {"Model": "Random Forest", **metrics(y_test, rf_pred)},
            {"Model": "Hist. Gradient Boosting", **metrics(y_test, hgb_pred)},
        ]
    )

    predictions = test[["date", "store_id", "model_id", "segment", "price", "units_sold"]].copy()
    predictions["baseline"] = test["rolling_7d"].round(2)
    predictions["forecast"] = rf_pred.round(3)

    return {
        "model": rf,
        "comparison": comparison,
        "predictions": predictions,
        "importance": grouped_importance(rf, X_train.columns),
    }


def grouped_importance(model: RandomForestRegressor, columns) -> pd.DataFrame:
    """Collapse one-hot columns back to their parent feature."""
    imp = pd.Series(model.feature_importances_, index=columns)
    parent = {c: c for c in columns}
    for col in CATEGORICAL:
        for c in columns:
            if c.startswith(col + "_"):
                parent[c] = col
    grouped = imp.groupby(imp.index.map(parent)).sum().sort_values(ascending=False)
    return grouped.rename_axis("feature").reset_index(name="importance")
