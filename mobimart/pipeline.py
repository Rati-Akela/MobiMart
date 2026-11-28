"""End-to-end pipeline: generate data -> forecast -> plan inventory -> write CSV outputs.

python -m mobimart.pipeline            # regenerate everything into data/
python -m mobimart.pipeline --seed 7   # different (but still reproducible) simulation
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import pandas as pd

from . import config as C
from . import data, forecast, inventory


def run(data_dir: Path = C.DATA_DIR, seed: int = C.SEED, save_model: Path | None = None) -> dict:
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    stores = pd.read_csv(data_dir / "stores.csv")

    products = data.generate_products(seed)
    sales = data.generate_sales(products, stores, seed)
    products.to_csv(data_dir / "products.csv", index=False)
    sales.to_csv(data_dir / "sales_history.csv", index=False)

    features = forecast.build_features(sales, products)
    result = forecast.evaluate_models(features)
    result["comparison"].to_csv(data_dir / "model_comparison.csv", index=False)
    result["predictions"].to_csv(data_dir / "test_predictions.csv", index=False)
    result["importance"].to_csv(data_dir / "feature_importance.csv", index=False)
    if save_model:
        import joblib

        joblib.dump(result["model"], save_model, compress=3)

    plan = inventory.aggregate_forecast(result["predictions"])
    plan["current_inventory"] = inventory.simulate_current_inventory(plan, seed)
    alloc = inventory.compute_gaps(plan)
    transfers = inventory.recommend_transfers(alloc)
    eol = inventory.eol_recommendations(alloc, products, transfers)

    alloc[["store_id", "model_id", "segment", "forecast_demand", "safety_stock", "recommended_inventory"]].to_csv(
        data_dir / "store_model_forecast.csv", index=False
    )
    alloc.to_csv(data_dir / "final_inventory_allocation.csv", index=False)
    transfers.to_csv(data_dir / "inventory_transfers.csv", index=False)
    eol.to_csv(data_dir / "eol_markdown_recommendations.csv", index=False)
    (
        alloc.groupby("model_id", as_index=False)["recommended_inventory"]
        .sum()
        .rename(columns={"recommended_inventory": "total_required_inventory"})
        .to_csv(data_dir / "model_inventory_requirement.csv", index=False)
    )
    (
        alloc.groupby("store_id", as_index=False)["recommended_inventory"]
        .sum()
        .sort_values("recommended_inventory", ascending=False)
        .to_csv(data_dir / "store_inventory_requirement.csv", index=False)
    )

    summary = {
        "seed": seed,
        "sales_rows": int(len(sales)),
        "units_sold": int(sales["units_sold"].sum()),
        "revenue": int(sales["revenue"].sum()),
        "models": result["comparison"].set_index("Model").round(4).to_dict("index"),
        **inventory.kpis(alloc, transfers, eol),
    }
    (data_dir / "metrics.json").write_text(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=C.SEED)
    ap.add_argument("--data-dir", type=Path, default=C.DATA_DIR)
    ap.add_argument("--save-model", type=Path, help="optional path for the fitted Random Forest (.joblib)")
    args = ap.parse_args()
    t0 = time.time()
    summary = run(args.data_dir, args.seed, args.save_model)
    print(json.dumps(summary, indent=2))
    print(f"done in {time.time() - t0:.0f}s -> {args.data_dir}")


if __name__ == "__main__":
    main()
