// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// how the trial viewer writes a metric's number, unit, and limits in its requirements section

import type { MetricResult, TrialStatus } from "../../../models";

// six significant figures, which hides the last digits a unit conversion leaves uncertain
export const formatNumber = (value: number): string => String(Number(value.toPrecision(6)));

const withUnit = (value: number, metric: MetricResult): string =>
  metric.unit ? `${formatNumber(value)} ${metric.unit.name}` : formatNumber(value);

export const metricValueText = (metric: MetricResult): string =>
  metric.value === null ? "no value" : withUnit(metric.value, metric);

// such as `≥ 2 inch, ≤ 12 inch`, or nothing for a metric without limits
export function metricLimitText(metric: MetricResult): string {
  const limits: string[] = [];
  if (metric.lower !== null) limits.push(`≥ ${withUnit(metric.lower, metric)}`);
  if (metric.upper !== null) limits.push(`≤ ${withUnit(metric.upper, metric)}`);
  return limits.join(", ");
}

// a requirement's message with its metric shown as `shown`. the message Mojo writes from the value and limits is
// written again in the shown unit; one the metric worded itself is left as it is
export function messageInUnit(message: string, recorded: MetricResult | null, shown: MetricResult | null): string {
  if (!recorded || !shown || shown === recorded || recorded.message !== "") return message;
  const limits: string[] = [];
  if (shown.lower !== null) limits.push(`>= ${withUnit(shown.lower, shown)}`);
  if (shown.upper !== null) limits.push(`<= ${withUnit(shown.upper, shown)}`);
  return `${metricValueText(shown)} (must be ${limits.join(" and ")})`;
}

export function metricNamed(status: TrialStatus | null, name: string): MetricResult | null {
  return status?.metrics?.find((metric) => metric.name === name) ?? null;
}

// the metrics with no requirement of their own, which get rows after the requirements
export function metricsWithoutRequirement(status: TrialStatus | null): MetricResult[] {
  const required = new Set(status?.requirements.map((r) => r.name));
  return status?.metrics?.filter((metric) => !required.has(metric.name)) ?? [];
}
