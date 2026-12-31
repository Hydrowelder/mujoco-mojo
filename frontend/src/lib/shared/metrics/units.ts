// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// showing metrics in a unit the user picks. the menu offers the unit filter's groups, picked as the filter picks
// them, and the Dojo works out each conversion. the choice is kept per metric name, so it follows the metric from
// trial to trial and onto the Mosaic. what was recorded never changes

import type {
  CorrelationColumn,
  FilterSchema,
  MetricConversions,
  MetricResult,
  PairPoints,
  UnitConversion,
  UnitGroup,
} from "../../../models";
import { getUnitOptions } from "../../trial/signals/filter-stack";

const STORAGE_KEY = "mojo:metric-units";

// the picked unit of each metric, by name
export type MetricUnits = Record<string, string>;

export function loadMetricUnits(): MetricUnits {
  try {
    const saved: unknown = JSON.parse(localStorage.getItem(STORAGE_KEY) ?? "{}");
    if (saved === null || typeof saved !== "object" || Array.isArray(saved)) return {};
    return Object.fromEntries(Object.entries(saved).filter((e): e is [string, string] => typeof e[1] === "string"));
  } catch {
    return {};
  }
}

// `units` with `metric` shown in `unit`. picking the recorded unit forgets the metric, so it follows a job that
// records it in another
export function pickMetricUnit(units: MetricUnits, metric: string, unit: string, recorded: string): MetricUnits {
  const next = { ...units };
  if (unit === recorded) delete next[metric];
  else next[metric] = unit;
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(next));
  } catch {
    // the pick still holds for this page
  }
  return next;
}

// the unit filter's groups, for a page that has not loaded the filter schemas. none when they cannot be fetched
export async function fetchUnitGroups(): Promise<UnitGroup[]> {
  try {
    const resp = await fetch("/mosaic/api/filter-schema");
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    const schemas = (await resp.json()) as FilterSchema[];
    return schemas.find((schema) => schema.type === "unit")?.unit_groups ?? [];
  } catch (e) {
    console.warn("Could not load the unit groups:", e);
    return [];
  }
}

// `known` with the conversions of any of `units` it lacks, fetched from the Dojo. a failure leaves them as recorded
export async function withConversions(
  known: MetricConversions,
  units: (string | null | undefined)[],
): Promise<MetricConversions> {
  const missing = [...new Set(units.filter((u): u is string => !!u && !(u in known)))];
  if (missing.length === 0) return known;
  const query = new URLSearchParams(missing.map((unit) => ["unit", unit]));
  try {
    const resp = await fetch(`/mosaic/api/unit-conversions?${query.toString()}`);
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    return { ...known, ...((await resp.json()) as MetricConversions) };
  } catch (e) {
    console.warn("Could not load the unit conversions:", e);
    return known;
  }
}

// the menu of a value recorded in `recorded`: the unit filter's groups for it, holding the units it converts to
export function metricUnitGroups(
  groups: UnitGroup[] | undefined,
  known: MetricConversions,
  recorded: string | null | undefined,
): UnitGroup[] {
  const info = recorded ? known[recorded] : undefined;
  if (!recorded || !info) return [];
  const converts = new Set(info.conversions.map((c) => c.unit));
  const offered = (candidates: UnitGroup[]) =>
    candidates
      .map((group) => ({ ...group, units: group.units.filter((unit) => converts.has(unit)) }))
      .filter((group) => group.units.length > 0);
  const own = offered(getUnitOptions(groups, recorded, info.dimension));
  // the unit's own group may hold nothing else it converts to, as rpm's among the angles
  if (own.some((group) => group.units.some((unit) => unit !== recorded))) return own;
  return offered(getUnitOptions(groups, null, info.dimension));
}

// the conversion to apply to a value recorded in `recorded`, or null to show it as it is: with no pick, or one
// that does not fit this unit (the same name can measure something else in another job)
export function conversionFor(
  known: MetricConversions,
  recorded: string | null | undefined,
  picked: string | undefined,
): UnitConversion | null {
  if (!recorded || !picked || picked === recorded) return null;
  return known[recorded]?.conversions.find((c) => c.unit === picked) ?? null;
}

const convert = (value: number | null, to: UnitConversion): number | null =>
  value === null ? null : value * to.scale + to.offset;

export function convertMetric(metric: MetricResult, to: UnitConversion | null): MetricResult {
  if (!to) return metric;
  return {
    ...metric,
    value: convert(metric.value, to),
    lower: convert(metric.lower, to),
    upper: convert(metric.upper, to),
    unit: { name: to.unit },
  };
}

// a matrix column with its label and limits in the picked unit
export function convertColumn(column: CorrelationColumn, to: UnitConversion | null): CorrelationColumn {
  if (!to || column.unit === null) return column;
  return {
    ...column,
    unit: to.unit,
    label: column.label.replace(`(${column.unit})`, `(${to.unit})`),
    lower: convert(column.lower, to),
    upper: convert(column.upper, to),
  };
}

// a pair's points with the metric across in the picked unit. the input keeps its own
export function convertPair(points: PairPoints, to: UnitConversion | null): PairPoints {
  if (!to || points.output.kind !== "metric") return points;
  return {
    ...points,
    output: convertColumn(points.output, to),
    y: points.y.map((v) => v * to.scale + to.offset),
    nominal: points.nominal && { ...points.nominal, y: points.nominal.y * to.scale + to.offset },
  };
}
