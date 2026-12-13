import { useLocale } from "./locale";
import { Group, SegmentedControl, Text } from "@mantine/core";
import type { Metric } from "./comparison";

export interface MetricPickerProps {
  metric: Metric;
  onMetricChange: (metric: Metric) => void;
}

export function MetricPicker({ metric, onMetricChange }: MetricPickerProps) {
  const { t } = useLocale();
  return (
    <Group gap="xs">
      <Text size="sm" c="dimmed">{t.rankBy}</Text>
      <SegmentedControl
        aria-label={t.rankBy}
        size="sm"
        data={["RMSE", "QLIKE"]}
        value={metric}
        onChange={(value) => onMetricChange(value === "QLIKE" ? "QLIKE" : "RMSE")}
      />
    </Group>
  );
}
