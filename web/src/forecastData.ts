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

export function forecastCsvUrl(points: Point[], modelIds: string[], showErrors: boolean) {
  const dateColumns = ["date", "featureDate", "actual"];
  const columns = [...dateColumns, ...modelIds];
  const modelHeaders = showErrors ? modelIds.map((id) => id + "_error_pp") : modelIds;
  const lines = [
    [...dateColumns, ...modelHeaders].join(","),
    ...points.map((point) => columns.map((column) => point[column]).join(",")),
  ];
  return "data:text/csv;charset=utf-8," + encodeURIComponent(lines.join("\n") + "\n");
}
