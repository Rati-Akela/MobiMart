"""The committed CSVs, metrics.json and README must tell the same story."""

import json

import pandas as pd
import pytest

from mobimart import config as C
from mobimart import inventory

D = C.DATA_DIR


@pytest.fixture(scope="module")
def m():
    return json.loads((D / "metrics.json").read_text())


@pytest.fixture(scope="module")
def alloc():
    return pd.read_csv(D / "final_inventory_allocation.csv")


def test_metrics_json_matches_csvs(m, alloc):
    transfers = pd.read_csv(D / "inventory_transfers.csv")
    eol = pd.read_csv(D / "eol_markdown_recommendations.csv")
    assert inventory.kpis(alloc, transfers, eol) == {k: m[k] for k in inventory.kpis(alloc, transfers, eol)}


def test_comparison_csv_matches_metrics_json(m):
    comp = pd.read_csv(D / "model_comparison.csv").set_index("Model")
    for name, vals in m["models"].items():
        assert comp.loc[name, "MAE"] == pytest.approx(vals["MAE"], abs=1e-4)
        assert comp.loc[name, "RMSE"] == pytest.approx(vals["RMSE"], abs=1e-4)


def test_sales_file_is_complete():
    sales = pd.read_csv(D / "sales_history.csv", usecols=["date", "units_sold"])
    assert len(sales) == 547_500
    assert sales["date"].min() == C.SALES_START and sales["date"].max() == C.SALES_END


def test_readme_quotes_current_numbers(m):
    readme = (C.ROOT / "README.md").read_text()
    for key in [
        "required_inventory",
        "excess_inventory",
        "shortage_inventory",
        "transfer_quantity",
        "transfer_recommendations",
    ]:
        assert f"{m[key]:,}" in readme, f"README is missing the current {key}: {m[key]:,}"
    for name, vals in m["models"].items():
        assert f"{vals['MAE']:.4f}" in readme, f"README is missing MAE for {name}"


def test_dashboard_default_scenario_equals_pipeline_output(alloc):
    from dashboard import loaders  # noqa: PLC0415

    fresh = loaders.scenario.__wrapped__(C.SAFETY_STOCK_PCT)["alloc"]
    for col in ["recommended_inventory", "excess_inventory", "shortage_inventory"]:
        assert fresh[col].sum() == alloc[col].sum()
