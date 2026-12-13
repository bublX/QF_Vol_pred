# MOEX Volatility Backtests

The viewer compares held-out HAR, XGBoost, Random Forest and LightGBM forecasts
for MOEX equities using the 5-minute presets. Persistence forecasts the next
observed trading day's volatility by copying the realized volatility at the
forecast origin. The Python CLI and YAML files are the experiment entry points.
The browser reads a generated JSON snapshot.

## Generate the snapshot

From the repository root, with the Git LFS dataset and Python environment ready,
run the following commands. Use an existing `control_5m_2014_2025/rv_matrix.csv`
if it was produced with the same processing settings.

```sh
uv run python main.py --config configs/har_5m.yaml --stage process
uv run python -m web.export_data
```

The exporter runs all four presets on the shared RV matrix, matches their held-out
predictions by ticker and dates, and calculates metrics on the shared window.
It writes `web/public/data/backtests.json`, which is ignored by Git. The chart
date range and selected models control both views and the CSV download. The
Errors view shows forecast minus observed volatility in percentage points.
The comparison table ranks
the four models and persistence on the full shared test window for the selected
ticker. RMSE improvement is the percentage reduction in RMSE from persistence.

## Run the viewer

From the repository root.

```sh
cd web
bun install --frozen-lockfile
bun run --bun dev
```

Open the address printed by Vite. For a production build, run
`bun run --bun build` from `web/` after generating the snapshot.

## Manual browser check

1. Open the viewer and confirm that SBER shows observed volatility, HAR and XGBoost.
   Enable Persistence and confirm its forecast appears alongside the model forecasts.
2. Switch ticker, narrow the chart date range, and switch the ranking from RMSE
   to QLIKE. Confirm the table ranks all five methods on the full shared test window.
3. Switch to Errors. Check that the selected models and dates carry over, and
   confirm the downloaded CSV has the corresponding signed error columns.
4. Open the page at a narrow viewport and check the controls, chart and table.
