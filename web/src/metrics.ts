import type { Point, TickerResults } from "./backtests";

export type ChartDates = [string | null, string | null];

export function inRange(points: Point[], [start, end]: ChartDates) {
  return points.filter(({ date }) => (!start || date >= start) && (!end || date <= end));
}

function squaredError(point: Point, id: string) {
  return (Number(point[id]) - point.actual) ** 2;
}

export function selectedResults(results: TickerResults, dates: ChartDates): TickerResults | null {
  if (!dates[0] && !dates[1]) return results;
  const points = inRange(results.points, dates);
  if (!points.length) return null;

  const metrics: TickerResults["metrics"] = {};
  for (const id of Object.keys(results.metrics)) {
    let squared = 0;
    let loss = 0;
    for (const point of points) {
      squared += squaredError(point, id);
      // Match MetricsCalculator.qlike on variance, including its forecast floor.
      const variance = Math.max(0, Number(point[id])) ** 2;
      const ratio = point.actual ** 2 / Math.max(variance, 1e-8);
      loss += ratio - Math.log(ratio) - 1;
    }
    metrics[id] = { RMSE: Math.sqrt(squared / points.length), QLIKE: loss / points.length };
  }
  return { points, metrics };
}

export function rollingRmse(points: Point[], modelIds: string[], days: number) {
  if (!Number.isInteger(days) || days < 1) throw new RangeError("Invalid RMSE window");
  return points.slice(days - 1).map((end, start) => {
    const row: Point = { ...end, windowStart: points[start].date };
    for (const id of modelIds) {
      let sum = 0;
      for (let i = start; i < start + days; i++) sum += squaredError(points[i], id);
      row[id] = Math.sqrt(sum / days);
    }
    return row;
  });
}
