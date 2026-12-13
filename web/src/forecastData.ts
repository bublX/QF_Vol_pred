import type { Point } from "./backtests";

export function forecastErrors(points: Point[], modelIds: string[]): Point[] {
  return points.map((point) => {
    const errors = { ...point };
    for (const id of modelIds) {
      errors[id] = Number(point[id]) - point.actual;
    }
    return errors;
  });
}

export type ChartMode = "forecasts" | "errors" | "rolling";

export function forecastCsvUrl(points: Point[], modelIds: string[], mode: ChartMode, days: number) {
  const dateColumns = ["date", "featureDate", "actual"];
  if (mode === "rolling") dateColumns.push("windowStart");
  const columns = [...dateColumns, ...modelIds];
  const suffix = { forecasts: "", errors: "_error_pp", rolling: `_rmse_${days}d_pp` }[mode];
  const modelHeaders = modelIds.map((id) => id + suffix);
  const lines = [
    [...dateColumns, ...modelHeaders].join(","),
    ...points.map((point) => columns.map((column) => point[column]).join(",")),
  ];
  return "data:text/csv;charset=utf-8," + encodeURIComponent(lines.join("\n") + "\n");
}
