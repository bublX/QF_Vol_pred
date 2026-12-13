import { useLocale } from "./locale";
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
  useComputedColorScheme,
} from "@mantine/core";
import { DatePickerInput } from "@mantine/dates";
import { lazy, Suspense, useState } from "react";
import type { ReactNode } from "react";
import type { Experiment, Point } from "./backtests";
import { forecastCsvUrl, forecastErrors } from "./forecastData";

export type ChartDates = [string | null, string | null];

interface ForecastPanelProps {
  dates: ChartDates;
  onDatesChange: (dates: ChartDates) => void;
  ticker: string;
  tickers: string[];
  onTickerChange: (ticker: string) => void;
  experiments: Experiment[];
  forecasts: Point[];
}

const modelColors: Record<string, { light: string; dark: string }> = {
  har: { light: "violet.7", dark: "violet.3" },
  xgb: { light: "teal.7", dark: "teal.3" },
  rf: { light: "orange.8", dark: "orange.4" },
  lgbm: { light: "pink.7", dark: "pink.4" },
  persistence: { light: "gray.7", dark: "gray.5" },
};
const ForecastChart = lazy(async () => ({ default: (await import("@mantine/charts")).LineChart }));

export function ForecastPanel({
  ticker, tickers, onTickerChange, experiments, forecasts, dates, onDatesChange,
}: ForecastPanelProps) {
  const { t, language, formatDate, chartFormat } = useLocale();
  const scheme = useComputedColorScheme("light");
  const modelColor = (id: string) => modelColors[id]?.[scheme] ?? "indigo.5";
  const [visibleModels, setVisibleModels] = useState(
    () => experiments.slice(0, 2).map(({ id }) => id),
  );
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
    { name: "actual", label: t.observed, color: scheme === "dark" ? "blue.3" : "indigo.9" },
    ...modelSeries,
  ];
  const chartPoints = showErrors ? forecastErrors(points, modelIds) : points;
  const canShowChart = chartPoints.length > 0 && series.length > 0;
  const monthlyTicks = points.length > 120
    ? points.map(({ date }) => date).filter((date, index, dates) =>
        index === 0 || date.slice(0, 7) !== dates[index - 1].slice(0, 7),
      )
    : undefined;
  const chartTitle = ticker + " · " + (showErrors ? t.errorTitle : t.forecastTitle);

  return (
    <Paper className="panel" withBorder>
      <div className="chart-controls">
        <Select
          label={t.ticker}
          data={tickers}
          value={ticker}
          allowDeselect={false}
          onChange={(value) => {
            if (value) onTickerChange(value);
          }}
        />
        <DatePickerInput
          label={t.range}
          placeholder={t.period}
          type="range"
          value={dates}
          onChange={onDatesChange}
          minDate={firstDate}
          maxDate={lastDate}
          valueFormat="DD MMM YYYY"
          locale={language}
          clearButtonProps={{ "aria-label": t.clear }}
          allowSingleDateInRange
          clearable
        />
        <Checkbox.Group label={t.overlays} value={visibleModels} onChange={setVisibleModels}>
          <Group gap="md" className="model-options">
            {experiments.map(({ id, label }) => (
              <Checkbox key={id} value={id} label={label} color={modelColor(id)} autoContrast />
            ))}
          </Group>
        </Checkbox.Group>
      </div>

      <Group justify="space-between" align="start" className="chart-heading">
        <div>
          <Title order={2}>{chartTitle}</Title>
          <Text c="dimmed" size="sm" mt={5}>
            {showErrors
              ? t.errorHelp
              : t.volatility}
          </Text>
        </div>
        <Group gap="xs">
          <SegmentedControl
            aria-label={t.chartView}
            size="sm"
            data={[
              { value: "Forecasts", label: t.forecasts },
              { value: "Errors", label: t.errors },
            ]}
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
              {t.download}
            </Button>
          )}
        </Group>
      </Group>

      {canShowChart ? (
        <Suspense fallback={<Group h={350} role="status"><Loader size="sm" />{t.loadingChart}</Group>}>
          <ForecastChart
            className="forecast-chart"
            aria-label={chartTitle + " " + t.byDate}
            h={350}
            data={chartPoints}
            dataKey="date"
            series={series}
            curveType="linear"
            strokeWidth={2}
            withLegend
            withDots={chartPoints.length === 1}
            valueFormatter={(value) => chartFormat.format(value) + (showErrors ? " " + t.pp : "%")}
            referenceLines={showErrors ? [{ y: 0, color: "gray.6", ifOverflow: "extendDomain" }] : undefined}
            xAxisProps={{
              ticks: monthlyTicks,
              tickFormatter: (value: string) => formatDate(value, monthlyTicks ? "month" : "short"),
              minTickGap: 36,
            }}
            tooltipProps={{
              labelFormatter: (value: ReactNode) => typeof value === "string" ? formatDate(value) : value,
            }}
            yAxisProps={{ width: showErrors ? 86 : 64 }}
            gridAxis="y"
          />
        </Suspense>
      ) : points.length === 0 ? (
        <Alert color="gray" title={t.noForecasts}>
          {t.chooseDates}
        </Alert>
      ) : (
        <Alert color="gray">{t.chooseModel}</Alert>
      )}
    </Paper>
  );
}
