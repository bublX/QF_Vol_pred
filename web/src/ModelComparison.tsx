import { Group, Paper, SegmentedControl, Table, Text, Title } from "@mantine/core";
import { useState } from "react";
import { formatDate } from "./backtests";
import type { Experiment, TickerResults } from "./backtests";

interface ModelComparisonProps {
  experiments: Experiment[];
  results: TickerResults;
}

const scoreFormat = new Intl.NumberFormat("en", {
  minimumFractionDigits: 3,
  maximumFractionDigits: 3,
});
const improvementFormat = new Intl.NumberFormat("en", {
  style: "percent",
  maximumFractionDigits: 1,
  signDisplay: "exceptZero",
});

export function ModelComparison({ experiments, results }: ModelComparisonProps) {
  const [rankBy, setRankBy] = useState<"RMSE" | "QLIKE">("RMSE");
  const firstDate = results.points[0].date;
  const lastDate = results.points[results.points.length - 1].date;
  const baselineRmse = results.metrics.persistence?.RMSE;
  const hasBaseline = baselineRmse !== undefined;
  const rankedExperiments = [...experiments].sort(
    (left, right) => results.metrics[left.id][rankBy] - results.metrics[right.id][rankBy],
  );

  return (
    <Paper className="panel" withBorder>
      <Group justify="space-between" align="start">
        <div>
          <Title order={2}>Model comparison</Title>
          <Text c="dimmed" size="sm" mt={5}>
            Shared test window · {formatDate(firstDate)} – {formatDate(lastDate)}
            {" · "}{results.points.length} observations
          </Text>
        </div>
        <Group gap="xs">
          <Text size="sm" c="dimmed">Rank by</Text>
          <SegmentedControl
            aria-label="Rank models by"
            size="sm"
            data={["RMSE", "QLIKE"]}
            value={rankBy}
            onChange={(value) => setRankBy(value === "QLIKE" ? "QLIKE" : "RMSE")}
          />
        </Group>
      </Group>
      <Table.ScrollContainer minWidth={hasBaseline ? 730 : 610} mt="md">
        <Table verticalSpacing="sm" highlightOnHover>
          <Table.Thead>
            <Table.Tr>
              <Table.Th>Model</Table.Th>
              <Table.Th>Training cutoff</Table.Th>
              <Table.Th>Validation cutoff</Table.Th>
              <Table.Th aria-sort={rankBy === "RMSE" ? "ascending" : undefined}>RMSE (pp)</Table.Th>
              {hasBaseline && <Table.Th>RMSE improvement</Table.Th>}
              <Table.Th aria-sort={rankBy === "QLIKE" ? "ascending" : undefined}>QLIKE</Table.Th>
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
                    <Text size="xs" c="dimmed">{experiment.preset ?? "Latest observed volatility"}</Text>
                  </Table.Th>
                  <Table.Td>{experiment.trainEnd ? formatDate(experiment.trainEnd) : "—"}</Table.Td>
                  <Table.Td>
                    {experiment.validationEnd ? formatDate(experiment.validationEnd) : "—"}
                    {experiment.refit && <Text size="xs" c="dimmed">Refit through validation</Text>}
                  </Table.Td>
                  <Table.Td>{scoreFormat.format(RMSE)}</Table.Td>
                  {hasBaseline && <Table.Td>{improvement}</Table.Td>}
                  <Table.Td>{scoreFormat.format(QLIKE)}</Table.Td>
                </Table.Tr>
              );
            })}
          </Table.Tbody>
        </Table>
      </Table.ScrollContainer>
      <Text c="dimmed" size="sm" mt="md">
        Cutoffs use the forecast origin. The chart dates show the next observed trading day.
        {" "}QLIKE heavily penalizes zero or negative forecasts.
        {hasBaseline && " Positive RMSE improvement means a lower error than persistence."}
      </Text>
    </Paper>
  );
}
