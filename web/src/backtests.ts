export interface Experiment {
  id: string;
  label: string;
  preset: string | null;
  barMinutes: number;
  trainEnd: string | null;
  validationEnd: string | null;
  refit: boolean;
}

export interface Point {
  date: string;
  featureDate: string;
  actual: number;
  [key: string]: string | number;
}

export interface TickerResults {
  points: Point[];
  metrics: Record<string, { RMSE: number; QLIKE: number }>;
}

export interface Backtests {
  experiments: Experiment[];
  tickers: Record<string, TickerResults>;
}

export async function loadBacktests(signal: AbortSignal): Promise<Backtests> {
  const response = await fetch(import.meta.env.BASE_URL + "data/backtests.json", { signal });
  if (!response.ok) throw new Error("Missing backtest data");

  const snapshot: Backtests = await response.json();
  const tickers = Object.values(snapshot.tickers);
  if (!snapshot.experiments.length || !tickers.length || tickers.some(({ points }) => !points.length)) {
    throw new Error("Empty backtest data");
  }
  return snapshot;
}
