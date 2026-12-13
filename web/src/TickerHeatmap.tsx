import { useLocale } from "./locale";
import { Anchor, Group, Paper, Table, Text, Title, VisuallyHidden } from "@mantine/core";
import type { Backtests } from "./backtests";
import { compareTickers } from "./comparison";
import { MetricPicker } from "./MetricPicker";
import type { MetricPickerProps } from "./MetricPicker";

interface TickerHeatmapProps extends MetricPickerProps {
  data: Backtests;
  onOpenTicker: (ticker: string) => void;
}

export function TickerHeatmap({ data, metric, onMetricChange, onOpenTicker }: TickerHeatmapProps) {
  const { t, scoreFormat, language } = useLocale();
  const { rows, wins } = compareTickers(data, metric);
  const { experiments } = data;

  return (
    <Paper className="panel" withBorder>
      <Group justify="space-between" align="start">
        <div>
          <Title order={2}>{t.heatmap}</Title>
          <Text c="dimmed" size="sm" mt={5}>
            {t.period} · {metric}{metric === "RMSE" && " (" + t.pp + ")"} · {t.lower}
          </Text>
        </div>
        <MetricPicker metric={metric} onMetricChange={onMetricChange} />
      </Group>
      <Text size="sm" mt="lg">
        {t.shade}
      </Text>
      <Table.ScrollContainer minWidth={720} mt="sm">
        <Table className="heatmap" aria-label={metric + " " + t.byModel}>
          <Table.Thead>
            <Table.Tr>
              <Table.Th scope="col">{t.ticker}</Table.Th>
              {experiments.map(({ id, label }) => <Table.Th scope="col" key={id}>{label}</Table.Th>)}
            </Table.Tr>
          </Table.Thead>
          <Table.Tbody>
            {rows.map(({ ticker, cells }) => (
              <Table.Tr key={ticker}>
                <Table.Th scope="row">
                  <Anchor component="button" type="button" fw={700} size="sm"
                    onClick={() => onOpenTicker(ticker)}>
                    {ticker}
                  </Anchor>
                </Table.Th>
                {cells.map(({ score, rank }, index) => (
                  <Table.Td key={experiments[index].id} data-rank={rank} title={score.toLocaleString(language, { maximumSignificantDigits: 17 })}>
                    <VisuallyHidden>{t.rank} {rank}, </VisuallyHidden>
                    {scoreFormat.format(score)}
                  </Table.Td>
                ))}
              </Table.Tr>
            ))}
          </Table.Tbody>
          <Table.Tfoot>
            <Table.Tr>
              <Table.Th scope="row">{t.wins}</Table.Th>
              {experiments.map(({ id }, index) => (
                <Table.Td key={id}>{wins[index]} / {rows.length}</Table.Td>
              ))}
            </Table.Tr>
          </Table.Tfoot>
        </Table>
      </Table.ScrollContainer>
      <Text size="sm" c="dimmed" mt="sm">
        {t.winHelp}
        {metric === "QLIKE" && " " + t.penalty}
      </Text>
    </Paper>
  );
}
