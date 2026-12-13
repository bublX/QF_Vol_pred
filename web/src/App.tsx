import "dayjs/locale/ru";
import { useLocalStorage } from "@mantine/hooks";
import { LanguageContext, useLocale } from "./locale";
import { Alert, Container, Group, Loader, SegmentedControl, Stack, Tabs, Text, Title } from "@mantine/core";
import { useEffect, useState } from "react";
import { ForecastPanel } from "./ForecastPanel";
import { selectedResults, type ChartDates } from "./metrics";
import type { Metric } from "./comparison";
import { ThemeToggle } from "./ThemeToggle";
import { TickerHeatmap } from "./TickerHeatmap";
import { ModelComparison } from "./ModelComparison";
import { loadBacktests } from "./backtests";
import type { Backtests } from "./backtests";

function Dashboard({ data }: { data: Backtests }) {
  const { t } = useLocale();
  const tickers = Object.keys(data.tickers);
  const [ticker, setTicker] = useState(tickers.includes("SBER") ? "SBER" : tickers[0]);
  const results = data.tickers[ticker];
  const [view, setView] = useState<string | null>("detail");
  const [metric, setMetric] = useState<Metric>("RMSE");
  const [dates, setDates] = useState<ChartDates>([null, null]);

  const selected = selectedResults(results, dates);

  function openTicker(value: string) {
    setTicker(value);
    setDates([null, null]);
    setView("detail");
  }

  return (
    <Stack gap="xl">
      <div className="page-intro">
        <div>
          <Title order={1}>{t.title}</Title>
          <Text c="dimmed" mt={8}>
            {t.subtitle}
          </Text>
        </div>
        <Text className="bar-interval">{t.bars(data.experiments[0].barMinutes)}</Text>
      </div>

      <Tabs value={view} onChange={setView}>
        <Tabs.List mb="lg">
          <Tabs.Tab value="detail">{t.detail}</Tabs.Tab>
          <Tabs.Tab value="overview">{t.overview}</Tabs.Tab>
        </Tabs.List>
        <Tabs.Panel value="detail">
          <Stack gap="xl">
            <ForecastPanel
              ticker={ticker}
              tickers={tickers}
              onTickerChange={openTicker}
              dates={dates}
              onDatesChange={setDates}
              experiments={data.experiments}
              forecasts={results.points}
            />
            {selected && (
              <ModelComparison
                experiments={data.experiments}
                results={selected}
                metric={metric}
                onMetricChange={setMetric}
              />
            )}
          </Stack>
        </Tabs.Panel>
        <Tabs.Panel value="overview">
          <TickerHeatmap
            data={data}
            metric={metric}
            onMetricChange={setMetric}
            onOpenTicker={openTicker}
          />
        </Tabs.Panel>
      </Tabs>
    </Stack>
  );
}

export function App() {
  const [stored, setLanguage] = useLocalStorage({
    key: "moex-language", defaultValue: "ru", getInitialValueInEffect: false,
  });
  const language = stored === "en" ? "en" : "ru";

  return (
    <LanguageContext.Provider value={language}>
      <Viewer onLanguageChange={setLanguage} />
    </LanguageContext.Provider>
  );
}

function Viewer({ onLanguageChange }: { onLanguageChange: (value: string) => void }) {
  const { t, language } = useLocale();
  useEffect(() => {
    document.documentElement.lang = language;
    document.title = t.title + " · MOEX Volatility";
  }, [language, t]);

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
          <ThemeToggle />
          <SegmentedControl
            size="xs"
            aria-label={t.language}
            value={language}
            onChange={onLanguageChange}
            data={[{ label: "RU", value: "ru" }, { label: "EN", value: "en" }]}
          />
        </Container>
      </header>
      <Container size="lg" component="main" className="page">
        {error ? (
          <Alert title={t.unavailable} color="indigo">
            {t.generate} <code>uv run python -m web.export_data</code>,
            {t.reload}
          </Alert>
        ) : data ? (
          <Dashboard data={data} />
        ) : (
          <Group role="status"><Loader size="sm" /><Text>{t.loading}</Text></Group>
        )}
      </Container>
    </>
  );
}
