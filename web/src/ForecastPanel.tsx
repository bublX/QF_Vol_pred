import {
  Alert,
  Button,
  Checkbox,
  Group,
  Loader,
  Paper,
  SegmentedControl,
  Select,
  Text,
  Title,
} from "@mantine/core";
import { DatePickerInput } from "@mantine/dates";
import { lazy, Suspense, useState } from "react";
import type { ReactNode } from "react";
import { formatDate } from "./backtests";
import type { Experiment, Point } from "./backtests";
import { forecastCsvUrl, forecastErrors } from "./forecastData";

interface ForecastPanelProps {
  ticker: string;
  tickers: string[];
  onTickerChange: (ticker: string) => void;
  experiments: Experiment[];
  forecasts: Point[];
}

const modelColors: Record<string, string> = {
  har: "violet.7",
  xgb: "teal.7",
  rf: "orange.8",
  lgbm: "pink.7",
  persistence: "gray.7",
};
const ForecastChart = lazy(async () => ({ default: (await import("@mantine/charts")).LineChart }));

function modelColor(id: string) {
  return modelColors[id] ?? "indigo.6";
}

export function ForecastPanel({
  ticker, tickers, onTickerChange, experiments, forecasts,
}: ForecastPanelProps) {
  const [visibleModels, setVisibleModels] = useState(
    () => experiments.slice(0, 2).map(({ id }) => id),
  );
  const [dates, setDates] = useState<[string | null, string | null]>([null, null]);
  const [showErrors, setShowErrors] = useState(false);
  const firstDate = forecasts[0].date;
  const lastDate = forecasts[forecasts.length - 1].date;
  const selectedModels = experiments.filter(({ id }) => visibleModels.includes(id));
  const points = forecasts.filter(({ date }) =>
    (!dates[0] || date >= dates[0]) && (!dates[1] || date <= dates[1]),
  );
  const modelIds = selectedModels.map(({ id }) => id);
  const modelSeries = selectedModels.map(({ id, label }) => ({
    name: id, label, color: modelColor(id), strokeDasharray: "5 3",
  }));
  const series = showErrors ? modelSeries : [
    { name: "actual", label: "Observed", color: "indigo.9" },
    ...modelSeries,
  ];
  const chartPoints = showErrors ? forecastErrors(points, modelIds) : points;
  const canShowChart = chartPoints.length > 0 && series.length > 0;
  const chartTitle = ticker + (showErrors ? " forecast errors" : " observed vs. forecast");

  return (
    <Paper className="panel" withBorder>
      <div className="chart-controls">
        <Select
          label="Ticker"
          data={tickers}
          value={ticker}
          allowDeselect={false}
          onChange={(value) => {
            if (value) {
              onTickerChange(value);
              setDates([null, null]);
            }
          }}
        />
        <DatePickerInput
          label="Chart date range"
          placeholder="Full test period"
          type="range"
          value={dates}
          onChange={setDates}
          minDate={firstDate}
          maxDate={lastDate}
          valueFormat="DD MMM YYYY"
          allowSingleDateInRange
          clearable
        />
        <Checkbox.Group label="Forecast overlays" value={visibleModels} onChange={setVisibleModels}>
          <Group gap="md" className="model-options">
            {experiments.map(({ id, label }) => (
              <Checkbox key={id} value={id} label={label} color={modelColor(id)} />
            ))}
          </Group>
        </Checkbox.Group>
      </div>

      <Group justify="space-between" align="start" className="chart-heading">
        <div>
          <Title order={2}>{chartTitle}</Title>
          <Text c="dimmed" size="sm" mt={5}>
            {showErrors
              ? "Forecast minus observed volatility (pp). Positive values mean overprediction."
              : "Realized volatility (√RV, %)"}
          </Text>
        </div>
        <Group gap="xs">
          <SegmentedControl
            aria-label="Chart view"
            size="sm"
            data={["Forecasts", "Errors"]}
            value={showErrors ? "Errors" : "Forecasts"}
            onChange={(value) => setShowErrors(value === "Errors")}
          />
          {canShowChart && (
            <Button
              component="a"
              href={forecastCsvUrl(chartPoints, modelIds, showErrors)}
              download={ticker.toLowerCase() + (showErrors ? "-forecast-errors.csv" : "-backtest.csv")}
              variant="default"
              size="sm"
            >
              Download CSV
            </Button>
          )}
        </Group>
      </Group>

      {canShowChart ? (
        <Suspense fallback={<Group h={350} role="status"><Loader size="sm" />Loading chart</Group>}>
          <ForecastChart
            className="forecast-chart"
            aria-label={chartTitle + " by target date"}
            h={350}
            data={chartPoints}
            dataKey="date"
            series={series}
            curveType="linear"
            strokeWidth={2}
            withLegend
            withDots={chartPoints.length === 1}
            valueFormatter={(value) => value.toFixed(2) + (showErrors ? " pp" : "%")}
            referenceLines={showErrors ? [{ y: 0, color: "gray.6", ifOverflow: "extendDomain" }] : undefined}
            xAxisProps={{ tickFormatter: (value: string) => formatDate(value, "short"), minTickGap: 32 }}
            tooltipProps={{
              labelFormatter: (value: ReactNode) => typeof value === "string" ? formatDate(value) : value,
            }}
            gridAxis="y"
          />
        </Suspense>
      ) : points.length === 0 ? (
        <Alert color="gray" title="No forecasts in this date range">
          Choose a range with trading observations or clear the date filter.
        </Alert>
      ) : (
        <Alert color="gray">Select at least one model to see its forecast errors.</Alert>
      )}
    </Paper>
  );
}
