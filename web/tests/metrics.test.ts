import { expect, test } from "bun:test";
import { forecastCsvUrl } from "../src/forecastData";
import { inRange, rollingRmse, selectedResults } from "../src/metrics";

const points = [1, 4, 5, 6, 7, 8].map((day, i) => ({
  date: "2025-08-0" + day,
  featureDate: "2025-08-0" + (day - 1),
  actual: 2,
  har: i + 2,
  persistence: 1,
}));
const metrics = { har: { RMSE: 3, QLIKE: 1 }, persistence: { RMSE: 1, QLIKE: 1 } };
const results = { points, metrics };

test("inclusive target dates drive both metrics and the baseline", () => {
  const selected = selectedResults(results, ["2025-08-04", "2025-08-05"])!;
  expect(selected.points).toEqual(points.slice(1, 3));
  expect(selected.metrics.har.RMSE).toBeCloseTo(Math.sqrt(2.5), 12);
  expect(selected.metrics.persistence.RMSE).toBe(1);
  expect(selected.metrics.persistence.QLIKE).toBeCloseTo(3 - Math.log(4), 12);
  expect(selectedResults(results, ["2025-08-02", "2025-08-03"])).toBeNull();
  expect(selectedResults(results, [null, null])).toBe(results);
});

test("negative forecasts are floored only for QLIKE", () => {
  const point = { ...points[0], har: -1 };
  const selected = selectedResults({ points: [point], metrics }, [point.date, point.date])!;
  expect(selected.metrics.har.RMSE).toBe(3);
  expect(selected.metrics.har.QLIKE).toBeCloseTo(4e8 - Math.log(4e8) - 1, 5);
});

test("rolling windows use complete trailing observations across gaps and zoom boundaries", () => {
  const rows = rollingRmse(points, ["har"], 5);
  expect(rows).toHaveLength(2);
  expect(rows[0].har).toBeCloseTo(Math.sqrt(6), 12);
  const zoom = inRange(rows, [points[5].date, points[5].date]);
  expect(zoom[0].har).toBeCloseTo(Math.sqrt(11), 12);
  expect(zoom[0].windowStart).toBe(points[1].date);
  expect(points[5].har).toBe(7);
  expect(rollingRmse(points, ["har"], 22)).toEqual([]);
  const csv = decodeURIComponent(forecastCsvUrl(zoom, ["har"], "rolling", 5).split(",")[1]);
  expect(csv.split("\n")[0]).toBe("date,featureDate,actual,windowStart,har_rmse_5d_pp");
});
