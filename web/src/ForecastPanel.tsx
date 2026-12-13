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
import { forecastCsvUrl, forecastErrors, type ChartMode } from "./forecastData";
import { inRange, rollingRmse, type ChartDates } from "./metrics";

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
  const { t, language, formatDate, chartFormat, scoreFormat } = useLocale();
  const scheme = useComputedColorScheme("light");
  const modelColor = (id: string) => modelColors[id]?.[scheme] ?? "indigo.5";
  const [visibleModels, setVisibleModels] = useState(
    () => experiments.slice(0, 2).map(({ id }) => id),
  );
  const [mode, setMode] = useState<ChartMode>("forecasts");
  const [days, setDays] = useState(22);
  const showErrors = mode === "errors";
  const rolling = mode === "rolling";
  const firstDate = forecasts[0].date;
  const lastDate = forecasts[forecasts.length - 1].date;
  const selectedModels = experiments.filter(({ id }) => visibleModels.includes(id));
  const points = inRange(forecasts, dates);
  const modelIds = selectedModels.map(({ id }) => id);
  const modelSeries = selectedModels.map(({ id, label }) => ({
    name: id, label, color: modelColor(id), strokeDasharray: rolling ? undefined : "5 3",
  }));
  const series = mode !== "forecasts" ? modelSeries : [
    { name: "actual", label: t.observed, color: scheme === "dark" ? "blue.3" : "indigo.9" },
    ...modelSeries,
  ];
  const chartPoints = rolling
    ? inRange(rollingRmse(forecasts, modelIds, days), dates)
    : showErrors ? forecastErrors(points, modelIds) : points;
  const canShowChart = chartPoints.length > 0 && series.length > 0;
  const monthlyTicks = chartPoints.length > 120
    ? chartPoints.map(({ date }) => date).filter((date, index, dates) =>
        index === 0 || date.slice(0, 7) !== dates[index - 1].slice(0, 7),
      )
    : undefined;
  const titles = { forecasts: t.forecastTitle, errors: t.errorTitle, rolling: t.rollingTitle };
  const hints = { forecasts: t.volatility, errors: t.errorHelp, rolling: t.rollingHelp(days) };
  const files = { forecasts: "backtest", errors: "forecast-errors", rolling: `rmse-${days}d` };
  const chartTitle = ticker + " · " + titles[mode];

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

      <div className="chart-heading">
        <Title order={2}>{chartTitle}</Title>
        <Group gap="xs">
          <SegmentedControl
            withItemsBorders={false}
            aria-label={t.chartView}
            size="xs"
            data={[
              { value: "forecasts", label: t.forecasts },
              { value: "errors", label: t.errors },
              { value: "rolling", label: t.rolling },
            ]}
            value={mode}
            onChange={(value) => setMode(value as ChartMode)}
          />
          {canShowChart && (
            <Button
              component="a"
              href={forecastCsvUrl(chartPoints, modelIds, mode, days)}
              download={`${ticker.toLowerCase()}-${files[mode]}.csv`}
              variant="default"
              size="sm"
            >
              {t.download}
            </Button>
          )}
        </Group>
        <Group className="chart-description" gap="xs">
          {rolling && (
            <SegmentedControl
              withItemsBorders={false}
              aria-label={t.rollingWindow}
              size="xs"
              data={["5", "22", "63"].map((value) => ({ value, label: t.days(value) }))}
              value={String(days)}
              onChange={(value) => setDays(Number(value))}
            />
          )}
          <Text c="dimmed" size="sm" flex="1 1 260px">
            {hints[mode]}
          </Text>
        </Group>
      </div>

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
            valueFormatter={(value) => (rolling ? scoreFormat : chartFormat).format(value)
              + (mode === "forecasts" ? "%" : " " + t.pp)}
            referenceLines={showErrors ? [{ y: 0, color: "gray.6", ifOverflow: "extendDomain" }] : undefined}
            xAxisProps={{
              ticks: monthlyTicks,
              tickFormatter: (value: string) => formatDate(value, monthlyTicks ? "month" : "short"),
              minTickGap: 36,
            }}
            tooltipProps={{
              labelFormatter: (value: ReactNode) => typeof value === "string" ? formatDate(value) : value,
            }}
            yAxisProps={{ width: mode === "forecasts" ? 64 : 90 }}
            gridAxis="y"
          />
        </Suspense>
      ) : points.length === 0 ? (
        <Alert color="gray" title={t.noForecasts}>
          {t.chooseDates}
        </Alert>
      ) : rolling && !chartPoints.length ? (
        <Alert color="gray">{t.insufficientHistory(days)}</Alert>
      ) : (
        <Alert color="gray">{t.chooseModel}</Alert>
      )}
    </Paper>
  );
}
