# MobiMart: Demand Forecasting & Inventory Rebalancing

[![CI](https://github.com/Rati-Akela/MobiMart/actions/workflows/ci.yml/badge.svg)](https://github.com/Rati-Akela/MobiMart/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)

**Live demo:** _add your Streamlit link here after deploying_

MobiMart is a simulated 25-store mobile-phone retail chain with 60 models across four price segments. The project forecasts store-level demand, turns the forecast into an inventory plan, moves surplus stock between stores before buying anything new, and flags old models that need markdowns once a successor launches. Everything is explorable in an interactive dashboard.

| Overview | Inventory plan |
|---|---|
| ![Overview](docs/overview.png) | ![Inventory](docs/inventory.png) |

## What it does

1. **Simulates a year of sales** (Sep 2025 to Aug 2026, 547,500 store-model-day rows) with festival-season spikes (3x in Oct-Nov), store-segment preferences and successor cannibalisation (an old model sells half as much once its replacement launches).
2. **Forecasts daily demand** with a Random Forest, trained on Sep-Jun and tested on the unseen Jul-Aug window, against 7-day and 28-day rolling-mean baselines.
3. **Plans inventory**: forecast demand plus safety stock (default 20%) gives the requirement per store and model; compared with on-hand stock it yields excess and shortage.
4. **Recommends transfers**: a greedy matcher sends the largest surplus to the largest shortage, model by model, so stock is rebalanced before any new purchase.
5. **Flags end-of-life stock**: for models with a launched successor, only the excess that transfers cannot place elsewhere is marked down, with the capital at risk.

## Results (seed 42)

All models are scored on the **same** Jul-Aug 2026 rows (93,000 store-model-days), mean absolute error in units per day.

| Model | MAE | RMSE |
|---|---|---|
| 7-Day Baseline | 0.6423 | 0.8903 |
| 28-Day Baseline | 0.6204 | 0.8478 |
| **Random Forest** | **0.6135** | **0.8406** |
| Hist. Gradient Boosting | 0.6204 | 0.8417 |

Inventory plan for Jul-Aug 2026:

| Metric | Units |
|---|---|
| Required (forecast + 20% safety stock) | 657,771 |
| On hand (simulated) | 656,329 |
| Excess | 48,349 |
| Shortage | 49,791 |
| Moved by 1,003 store-to-store transfers | 39,359 (79% of shortage) |
| EOL stock to mark down (38 lines) | 1,041 units, about ₹2.2 Cr at list price |

### What I learned

- **Feature engineering beat algorithm choice.** With only calendar fields and the 7-day mean, the Random Forest was slightly *worse* than the 7-day baseline (MAE 0.6469 vs 0.6423). Adding two features a planner knows in advance, a festival flag and a "successor has launched" flag, made it the best model.
- **Fair evaluation matters.** An earlier version of this project scored the baseline on the whole year (including the festival jump the rolling mean lags behind) but the Random Forest only on Jul-Aug, which made the forest look about 40% better. Scored on identical rows the real gain over the best simple baseline is about 1%, and about 4.5% over the 7-day mean.
- The data is synthetic with random daily noise, so there is a floor on how low any model's error can go.

## Run it

```bash
pip install -r requirements.txt
streamlit run app.py          # dashboard, uses the data already in data/
```

Regenerate everything (about 90 seconds, fully reproducible from the seed):

```bash
python -m mobimart.pipeline --seed 42
```

Or with Docker: `docker compose up --build` then open http://localhost:8501.

Development: `pip install -r requirements-dev.txt`, then `pytest` and `ruff check . && ruff format --check .`.

## Project layout

```
app.py                 Streamlit entry point (navigation + safety-stock slider)
dashboard/             one module per page: overview, forecast, inventory, transfers, end of life
mobimart/
  config.py            all assumptions in one place (prices, demand factors, model params)
  data.py              seeded product and sales generation
  forecast.py          features, time-based split, models, evaluation
  inventory.py         requirement, gaps, transfers, EOL markdowns
  pipeline.py          end-to-end run that writes data/*.csv and metrics.json
data/                  stores.csv (input) and every generated output
tests/                 unit tests, output-consistency tests and headless UI tests
notebooks/             the original exploration notebook (archived)
```

## Design notes and limitations

- **Backtest, not a live plan.** The planning window is the Jul-Aug test period, and the forecast uses the previous 7 days of actual sales as a feature. It is a next-day model whose daily predictions are summed to size inventory, not a multi-week forward forecast.
- **Simulated stock.** On-hand inventory is the recommendation times a random factor between 0.7 and 1.3, standing in for a real stock feed.
- **Transfers ignore distance and cost.** The matcher only balances units; a production version would add logistics cost and minimum shipment sizes.
- **Models sell from day one.** Launch dates only drive successor cannibalisation, not when a model first goes on sale.
- A test fails if this README's numbers drift from `data/metrics.json`, so the results above always match the shipped data.

## Tech

Python, pandas, NumPy, scikit-learn, Streamlit, Altair, pytest, ruff, Docker, GitHub Actions.

## Author

Rati Kumari Akela
