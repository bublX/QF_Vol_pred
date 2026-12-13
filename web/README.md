# MOEX Volatility Backtests

The viewer compares held-out HAR, XGBoost, Random Forest and LightGBM forecasts
for MOEX equities using the 5-minute presets. Persistence forecasts the next
observed trading day's volatility by copying the realized volatility at the
forecast origin. The Python CLI and YAML files are the experiment entry points.
The browser reads a generated JSON snapshot.

The viewer opens in Russian with the light theme by default. Use the sun/moon
button and the RU/EN switch in the header to change the theme and language.
Both preferences are saved in browser storage. Model names, tickers, metric
names and CSV output stay the same in both languages.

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
It writes `web/public/data/backtests.json`, which is ignored by Git.

The comparison period filters target dates inclusively. The ticker table ranks
all methods on those dates and recomputes RMSE, QLIKE and the percentage
reduction in RMSE from persistence. Model checkboxes affect the chart and CSV.

Errors shows forecast minus observed volatility in percentage points. RMSE shows
the trailing error in percentage points over 5, 22 (default) or 63 observations.
Each window ends on the plotted date and can start before the selected period.
Only complete windows appear. The CSV includes the window start and labels
each model column with the window length.

The All tickers tab shows full-period RMSE or QLIKE. Cell shading indicates
rank within each ticker. Each method tied for the lowest unrounded score gets
a win. Both tabs use the same ranking metric. Selecting a ticker in the heatmap
opens its full chart and preserves the overlays and chart mode.

## Run the viewer

From the repository root.

```sh
cd web
bun install --frozen-lockfile
bun run --bun dev
```

Open the address printed by Vite. For a production build, run
`bun run --bun build` from `web/` after generating the snapshot. Run `bun test`
from the same directory to check ranking logic without generating data.

## Manual browser check

1. Switch to EN and reload to check the saved language. Confirm that SBER shows observed volatility, HAR and XGBoost.
   Enable Persistence and confirm its forecast appears alongside the model forecasts.
2. Switch ticker, narrow the chart date range, and switch the ranking from RMSE
   to QLIKE. Confirm the dates and observation count update for all five methods.
3. Switch to Errors. Check that the selected models and dates carry over, and
   confirm the downloaded CSV has the corresponding signed error columns.
4. Open All tickers and confirm QLIKE is selected. Switch to RMSE and select
   TATN. Check that the full TATN window opens in Errors with RMSE selected.
5. At a narrow viewport, check that the ticker column stays visible while
   scrolling horizontally through the heatmap.
6. Switch to RU and check that the selected ticker, metric and chart mode
   stay the same. Check the calendar, axis labels and decimal separators.
7. Switch themes with a date range selected. Check both charts, the calendar
   and heatmap, then reload to confirm that the theme persists.
8. Select SBER in August 2024. Confirm Random Forest ranks first by RMSE.
   Switch the chart to RMSE, try each window and verify the CSV window dates.
   Clear the filter to restore the full comparison.
