"""Project-wide constants: paths, product plan, demand assumptions, model settings."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"

SEED = 42

# --- Simulation window -------------------------------------------------------------------
SALES_START = "2025-09-01"
SALES_END = "2026-08-31"
TEST_START = "2026-07-01"  # forecast / planning window = Jul-Aug 2026

# --- Product catalogue -------------------------------------------------------------------
PRODUCT_PLAN = {
    "Budget": {"count": 20, "min_price": 6_000, "max_price": 15_000},
    "Mid-range": {"count": 20, "min_price": 15_001, "max_price": 30_000},
    "Premium": {"count": 12, "min_price": 30_001, "max_price": 70_000},
    "Flagship": {"count": 8, "min_price": 70_001, "max_price": 150_000},
}
SEGMENTS = list(PRODUCT_PLAN)

# old model -> the newer model that replaces (and cannibalises) it
SUCCESSOR_PAIRS = {
    "P001": "P002",
    "P003": "P004",
    "P005": "P006",
    "P021": "P022",
    "P023": "P024",
    "P025": "P026",
    "P041": "P042",
    "P043": "P044",
    "P053": "P054",
    "P055": "P056",
    "P057": "P058",
}

# --- Demand model (synthetic) --------------------------------------------------------------
BASE_DEMAND = {"Budget": 8, "Mid-range": 6, "Premium": 3, "Flagship": 2}  # units / store / day

# store customer segment -> product segment -> multiplier
STORE_FACTORS = {
    "Budget": {"Budget": 1.5, "Mid-range": 1.1, "Premium": 0.7, "Flagship": 0.5},
    "Mid-range": {"Budget": 1.1, "Mid-range": 1.4, "Premium": 1.0, "Flagship": 0.7},
    "Premium": {"Budget": 0.7, "Mid-range": 1.0, "Premium": 1.4, "Flagship": 1.5},
}
FESTIVAL_MONTHS = (10, 11)
FESTIVAL_FACTOR = 3.0
CANNIBALIZATION_FACTOR = 0.5  # old model's demand after its successor launches
NOISE_RANGE = (0.8, 1.2)

# --- Forecast model ------------------------------------------------------------------------
RF_PARAMS = {"n_estimators": 100, "max_depth": 15, "random_state": SEED, "n_jobs": -1}
ROLLING_WINDOW = 7

# --- Inventory planning --------------------------------------------------------------------
SAFETY_STOCK_PCT = 0.20
CURRENT_STOCK_RANGE = (0.7, 1.3)  # simulated on-hand stock as a share of the recommendation
