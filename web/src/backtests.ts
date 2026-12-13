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

const dateFormats = {
  short: new Intl.DateTimeFormat("en", {
    month: "short",
    day: "numeric",
    timeZone: "UTC",
  }),
  full: new Intl.DateTimeFormat("en", {
    year: "numeric",
    month: "short",
    day: "numeric",
    timeZone: "UTC",
  }),
};

export function formatDate(value: string, style: keyof typeof dateFormats = "full") {
  return dateFormats[style].format(new Date(value + "T00:00:00Z"));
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
