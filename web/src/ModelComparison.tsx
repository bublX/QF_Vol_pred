import { Paper, Table, Text, Title } from "@mantine/core";
import { formatDate } from "./backtests";
import type { Experiment, TickerResults } from "./backtests";

interface ModelComparisonProps {
  experiments: Experiment[];
  results: TickerResults;
}

export function ModelComparison({ experiments, results }: ModelComparisonProps) {
  const firstDate = results.points[0].date;
  const lastDate = results.points[results.points.length - 1].date;

  return (
    <Paper className="panel" withBorder>
      <Title order={2}>Model comparison</Title>
      <Text c="dimmed" size="sm" mt={5}>
        Shared test window · {formatDate(firstDate)} – {formatDate(lastDate)}
        {" · "}{results.points.length} observations
      </Text>
      <Table.ScrollContainer minWidth={610} mt="md">
        <Table verticalSpacing="sm" highlightOnHover>
          <Table.Thead>
            <Table.Tr>
              <Table.Th>Model</Table.Th>
              <Table.Th>Training cutoff</Table.Th>
              <Table.Th>Validation cutoff</Table.Th>
              <Table.Th>RMSE (pp)</Table.Th>
              <Table.Th>QLIKE</Table.Th>
            </Table.Tr>
          </Table.Thead>
          <Table.Tbody>
            {experiments.map((experiment) => (
              <Table.Tr key={experiment.id}>
                <Table.Th scope="row">
                  <Text fw={700} size="sm">{experiment.label}</Text>
                  <Text size="xs" c="dimmed">{experiment.preset}</Text>
                </Table.Th>
                <Table.Td>{formatDate(experiment.trainEnd)}</Table.Td>
                <Table.Td>
                  {experiment.validationEnd ? formatDate(experiment.validationEnd) : "—"}
                  {experiment.refit && <Text size="xs" c="dimmed">Refit through validation</Text>}
                </Table.Td>
                <Table.Td>{results.metrics[experiment.id].RMSE.toFixed(3)}</Table.Td>
                <Table.Td>{results.metrics[experiment.id].QLIKE.toFixed(3)}</Table.Td>
              </Table.Tr>
            ))}
          </Table.Tbody>
        </Table>
      </Table.ScrollContainer>
      <Text c="dimmed" size="sm" mt="md">
        Cutoffs use the forecast origin. The chart dates show the next observed trading day.
      </Text>
    </Paper>
  );
}
