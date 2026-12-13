import { useLocale } from "./locale";
import { Group, Paper, Table, Text, Title } from "@mantine/core";
import { MetricPicker } from "./MetricPicker";
import type { MetricPickerProps } from "./MetricPicker";
import type { Experiment, TickerResults } from "./backtests";
import type { Metric } from "./comparison";

interface ModelComparisonProps extends MetricPickerProps {
  experiments: Experiment[];
  results: TickerResults;
}

export function ModelComparison({
  experiments, results, metric, onMetricChange,
}: ModelComparisonProps) {
  const { t, language, formatDate, scoreFormat, improvementFormat } = useLocale();
  const firstDate = results.points[0].date;
  const lastDate = results.points[results.points.length - 1].date;
  const baselineRmse = results.metrics.persistence?.RMSE;
  const hasBaseline = baselineRmse !== undefined;
  function columnFormat(key: Metric) {
    const scores = new Set(experiments.map(({ id }) => results.metrics[id][key]));
    let format = scoreFormat;
    for (let digits = 4; digits <= 6; digits++) {
      if (new Set([...scores].map(format.format)).size === scores.size) break;
      format = new Intl.NumberFormat(language, {
        minimumFractionDigits: digits, maximumFractionDigits: digits,
      });
    }
    return format;
  }
  const rmseFormat = columnFormat("RMSE");
  const qlikeFormat = columnFormat("QLIKE");
  const rankedExperiments = [...experiments].sort(
    (left, right) => results.metrics[left.id][metric] - results.metrics[right.id][metric],
  );

  return (
    <Paper className="panel" withBorder>
      <Group justify="space-between" align="start">
        <div>
          <Title order={2}>{t.comparison}</Title>
          <Text c="dimmed" size="sm" mt={5}>
            {t.window} · {formatDate(firstDate)} – {formatDate(lastDate)}
            {" · "}{t.observations(results.points.length)}
          </Text>
        </div>
        <MetricPicker metric={metric} onMetricChange={onMetricChange} />
      </Group>
      <Table.ScrollContainer minWidth={hasBaseline ? 730 : 610} mt="md">
        <Table verticalSpacing="sm" highlightOnHover>
          <Table.Thead>
            <Table.Tr>
              <Table.Th>{t.model}</Table.Th>
              <Table.Th>{t.training}</Table.Th>
              <Table.Th>{t.validation}</Table.Th>
              <Table.Th aria-sort={metric === "RMSE" ? "ascending" : undefined}>RMSE ({t.pp})</Table.Th>
              {hasBaseline && <Table.Th>{t.improvement}</Table.Th>}
              <Table.Th aria-sort={metric === "QLIKE" ? "ascending" : undefined}>QLIKE</Table.Th>
            </Table.Tr>
          </Table.Thead>
          <Table.Tbody>
            {rankedExperiments.map((experiment) => {
              const { RMSE, QLIKE } = results.metrics[experiment.id];
              const improvement =
                baselineRmse !== undefined && baselineRmse > 0 && experiment.id !== "persistence"
                  ? improvementFormat.format(1 - RMSE / baselineRmse)
                  : "—";

              return (
                <Table.Tr key={experiment.id}>
                  <Table.Th scope="row">
                    <Text fw={700} size="sm">{experiment.label}</Text>
                    <Text size="xs" c="dimmed">{experiment.preset ?? t.latest}</Text>
                  </Table.Th>
                  <Table.Td>{experiment.trainEnd ? formatDate(experiment.trainEnd) : "—"}</Table.Td>
                  <Table.Td>
                    {experiment.validationEnd ? formatDate(experiment.validationEnd) : "—"}
                    {experiment.refit && <Text size="xs" c="dimmed">{t.refit}</Text>}
                  </Table.Td>
                  <Table.Td>{rmseFormat.format(RMSE)}</Table.Td>
                  {hasBaseline && <Table.Td>{improvement}</Table.Td>}
                  <Table.Td>{qlikeFormat.format(QLIKE)}</Table.Td>
                </Table.Tr>
              );
            })}
          </Table.Tbody>
        </Table>
      </Table.ScrollContainer>
      <Text c="dimmed" size="sm" mt="md">
        {t.cutoffs}
        {" "}{t.penalty}
        {hasBaseline && " " + t.baseline}
      </Text>
    </Paper>
  );
}
