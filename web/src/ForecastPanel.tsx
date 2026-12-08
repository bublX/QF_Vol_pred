import {
  Alert,
  Button,
  Checkbox,
  Group,
  Loader,
  Paper,
  Select,
  Text,
  Title,
} from "@mantine/core";
import { DatePickerInput } from "@mantine/dates";
import { lazy, Suspense, useState } from "react";
import type { ReactNode } from "react";
import { formatDate } from "./backtests";
import type { Experiment, Point } from "./backtests";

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
};
const ForecastChart = lazy(async () => ({ default: (await import("@mantine/charts")).LineChart }));

function modelColor(id: string) {
  return modelColors[id] ?? "indigo.6";
}

function csvUrl(points: Point[], experiments: Experiment[]) {
  const columns = ["date", "featureDate", "actual", ...experiments.map(({ id }) => id)];
  const lines = [
    columns.join(","),
    ...points.map((point) => columns.map((column) => point[column]).join(",")),
  ];
  return "data:text/csv;charset=utf-8," + encodeURIComponent(lines.join("\n") + "\n");
}

export function ForecastPanel({
  ticker, tickers, onTickerChange, experiments, forecasts,
}: ForecastPanelProps) {
  const [visibleModels, setVisibleModels] = useState(
    () => experiments.slice(0, 2).map(({ id }) => id),
  );
  const [dates, setDates] = useState<[string | null, string | null]>([null, null]);
  const firstDate = forecasts[0].date;
  const lastDate = forecasts[forecasts.length - 1].date;
  const selectedModels = experiments.filter(({ id }) => visibleModels.includes(id));
  const points = forecasts.filter(({ date }) =>
    (!dates[0] || date >= dates[0]) && (!dates[1] || date <= dates[1]),
  );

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
          <Title order={2}>{ticker} observed vs. forecast</Title>
          <Text c="dimmed" size="sm" mt={5}>Realized volatility (√RV, %)</Text>
        </div>
        {points.length > 0 && (
          <Button
            component="a"
            href={csvUrl(points, selectedModels)}
            download={ticker.toLowerCase() + "-backtest.csv"}
            variant="default"
            size="sm"
          >
            Download CSV
          </Button>
        )}
      </Group>

      {points.length > 0 ? (
        <Suspense fallback={<Group h={350} role="status"><Loader size="sm" />Loading chart</Group>}>
          <ForecastChart
            className="forecast-chart"
            aria-label={ticker + " observed and forecast volatility by target date"}
            h={350}
            data={points}
            dataKey="date"
            series={[
              { name: "actual", label: "Observed", color: "indigo.9" },
              ...selectedModels.map(({ id, label }) => ({
                name: id, label, color: modelColor(id), strokeDasharray: "5 3",
              })),
            ]}
            curveType="linear"
            strokeWidth={2}
            withLegend
            withDots={points.length === 1}
            valueFormatter={(value) => value.toFixed(2) + "%"}
            xAxisProps={{ tickFormatter: (value: string) => formatDate(value, "short"), minTickGap: 32 }}
            tooltipProps={{
              labelFormatter: (value: ReactNode) => typeof value === "string" ? formatDate(value) : value,
            }}
            gridAxis="y"
          />
        </Suspense>
      ) : (
        <Alert color="gray" title="No forecasts in this date range">
          Choose a range with trading observations or clear the date filter.
        </Alert>
      )}
    </Paper>
  );
}
