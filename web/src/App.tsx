import { Alert, Container, Group, Loader, Stack, Text, Title } from "@mantine/core";
import { useEffect, useState } from "react";
import { ForecastPanel } from "./ForecastPanel";
import { ModelComparison } from "./ModelComparison";
import { loadBacktests } from "./backtests";
import type { Backtests } from "./backtests";

function Dashboard({ data }: { data: Backtests }) {
  const tickers = Object.keys(data.tickers);
  const [ticker, setTicker] = useState(tickers.includes("SBER") ? "SBER" : tickers[0]);
  const results = data.tickers[ticker];

  return (
    <Stack gap="xl">
      <div className="page-intro">
        <div>
          <Title order={1}>Volatility backtests</Title>
          <Text c="dimmed" mt={8}>
            Next-day realized volatility forecasts for MOEX equities.
          </Text>
        </div>
        <Text className="bar-interval">{data.experiments[0].barMinutes}-minute bars</Text>
      </div>

      <ForecastPanel
        ticker={ticker}
        tickers={tickers}
        onTickerChange={setTicker}
        experiments={data.experiments}
        forecasts={results.points}
      />
      <ModelComparison experiments={data.experiments} results={results} />
    </Stack>
  );
}

export function App() {
  const [data, setData] = useState<Backtests | null>(null);
  const [error, setError] = useState(false);

  useEffect(() => {
    const request = new AbortController();
    loadBacktests(request.signal)
      .then(setData)
      .catch(() => {
        if (!request.signal.aborted) setError(true);
      });
    return () => request.abort();
  }, []);

  return (
    <>
      <header className="masthead">
        <Container size="lg" className="masthead-content">
          <span className="brand-mark" aria-hidden="true" />
          <Text fw={750}>MOEX Volatility</Text>
        </Container>
      </header>
      <Container size="lg" component="main" className="page">
        {error ? (
          <Alert title="Backtest data unavailable" color="indigo">
            Generate the results from the repository root with <code>uv run python -m web.export_data</code>,
            then reload this page. See the web README for data preparation.
          </Alert>
        ) : data ? (
          <Dashboard data={data} />
        ) : (
          <Group role="status"><Loader size="sm" /><Text>Loading backtest results</Text></Group>
        )}
      </Container>
    </>
  );
}
