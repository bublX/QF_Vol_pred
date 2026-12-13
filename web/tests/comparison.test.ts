import { expect, test } from "bun:test";
import type { Backtests } from "../src/backtests";
import { compareTickers } from "../src/comparison";

const data: Backtests = {
  experiments: ["har", "rf", "persistence"].map((id) => ({
    id, label: id, preset: null, barMinutes: 5, trainEnd: null, validationEnd: null, refit: false,
  })),
  tickers: {
    SBER: {
      points: [],
      metrics: {
        har: { RMSE: 0.3102, QLIKE: 0.2 },
        rf: { RMSE: 0.3101, QLIKE: 0.2 },
        persistence: { RMSE: 0.4, QLIKE: 0.3 },
      },
    },
    TATN: {
      points: [],
      metrics: {
        har: { RMSE: 0.5, QLIKE: 0.5 },
        rf: { RMSE: 0.6, QLIKE: 100000 },
        persistence: { RMSE: 0.4, QLIKE: 0.1 },
      },
    },
  },
};

test("ranks within each ticker before rounding and preserves column order", () => {
  const { rows, wins } = compareTickers(data, "RMSE");
  expect(rows.map(({ cells }) => cells.map(({ rank }) => rank))).toEqual([[2, 1, 3], [2, 3, 1]]);
  expect(wins).toEqual([0, 1, 1]);
});

test("credits tied winners and ranks persistence like any other method", () => {
  const { rows, wins } = compareTickers(data, "QLIKE");
  expect(rows.map(({ cells }) => cells.map(({ rank }) => rank))).toEqual([[1, 1, 3], [2, 3, 1]]);
  expect(wins).toEqual([1, 1, 1]);
});
