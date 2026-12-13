import type { Backtests, TickerResults } from "./backtests";

export type Metric = keyof TickerResults["metrics"][string];

export function compareTickers({ experiments, tickers }: Backtests, metric: Metric) {
  const wins = experiments.map(() => 0);
  const rows = Object.entries(tickers).map(([ticker, { metrics }]) => {
    const scores = experiments.map(({ id }) => metrics[id][metric]);
    const sorted = [...scores].sort((a, b) => a - b);
    const cells = scores.map((score, index) => {
      const rank = sorted.indexOf(score) + 1;
      if (rank === 1) wins[index]++;
      return { score, rank };
    });
    return { ticker, cells };
  });
  return { rows, wins };
}
