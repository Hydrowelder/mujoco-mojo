// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// the Mosaic's metric bounds: what a share of all possible trials stays within, and the histogram behind them. the
// probability and confidence chosen here are the requirements' too

import type { CorrelationColumn, MetricBound, MetricValues, Share, UnitConversion } from "../../models";
import { escapeHtml } from "../shared/html";
import { evalMathExpr } from "../shared/math-expr";
import { formatNumber } from "../shared/metrics/format";
import { convertColumn } from "../shared/metrics/units";

export const percentText = (share: number): string => `${formatNumber(Number((share * 100).toPrecision(4)))}%`;

// for the boxes the requirements and the bounds share
export const SHARE_HELP = {
  coverage: "The share of all possible trials that should pass, or stay within the bounds, such as 99.73. Set your own default under Statistics in Settings.",
  confidence: "How sure to be of the verdicts and bounds. Higher takes more trials. Set your own default under Statistics in Settings.",
};

export function boundHelp(coverage: number, confidence: number, needed: number) {
  const claim = (side: string) =>
    `${percentText(coverage)} of trials should stay ${side} this value, with ${percentText(confidence)} confidence. It needs at least ${needed} trials.`;
  return {
    limits: "The metric's own limits, at least the first value and at most the second. They read differ between trials when the trials were judged by different ones.",
    under: claim("under"),
    over: claim("over"),
    trials: "How many trials the bounds come from. Those that errored, were terminated or gave no value are left out.",
    at: `The probability that a trial lands at or under this value, and its range at ${percentText(confidence)} confidence.`,
  };
}

export interface BoundsChoice {
  // the probability and confidence asked for, as shares. null follows what the job has the trials for, and 95%
  coverage: number | null;
  confidence: number | null;
  // column key of the metric whose histogram is open
  metric: string | null;
  // the value asked about for each metric, by name, in the unit it was recorded in
  values: Record<string, number>;
  // whether the requirements count errored trials as failures
  errorsFail: boolean;
  // the failures the requirements' trials are planned around. null follows the settings
  failures: number | null;
}

const STORAGE_KEY = "mojo:metric-bounds";

const isShare = (value: unknown): value is number => typeof value === "number" && value > 0 && value < 1;

// as the server limits it
const MAX_FAILURES = 10_000;

const isFailures = (value: unknown): value is number =>
  Number.isInteger(value) && (value as number) >= 0 && (value as number) <= MAX_FAILURES;

// a number of failures as typed. null when empty, and undefined while it is not a whole number that can be asked for
export function typedFailures(text: string): number | null | undefined {
  if (!text.trim()) return null;
  const value = evalMathExpr(text);
  return isFailures(value) ? value : undefined;
}

export function loadBoundsChoice(): BoundsChoice {
  const none: BoundsChoice = {
    coverage: null,
    confidence: null,
    metric: null,
    values: {},
    errorsFail: false,
    failures: null,
  };
  try {
    const saved = JSON.parse(localStorage.getItem(STORAGE_KEY) ?? "null") as Partial<BoundsChoice> | null;
    if (!saved || typeof saved !== "object") return none;
    return {
      coverage: isShare(saved.coverage) ? saved.coverage : null,
      confidence: isShare(saved.confidence) ? saved.confidence : null,
      metric: typeof saved.metric === "string" ? saved.metric : null,
      values: Object.fromEntries(
        Object.entries(saved.values ?? {}).filter((e): e is [string, number] => Number.isFinite(e[1])),
      ),
      errorsFail: saved.errorsFail === true,
      failures: isFailures(saved.failures) ? saved.failures : null,
    };
  } catch {
    return none;
  }
}

export function saveBoundsChoice(choice: BoundsChoice): BoundsChoice {
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(choice));
  } catch {
    // the choice still holds for this page
  }
  return choice;
}

export function withValue(choice: BoundsChoice, metric: string, value: number | null): BoundsChoice {
  const values = { ...choice.values };
  if (value === null) delete values[metric];
  else values[metric] = value;
  return saveBoundsChoice({ ...choice, values });
}

// a percentage as typed, such as `99.73`, as a share. a number under 1 is taken as already a share, since nobody
// asks to bound under one percent of trials. null when empty, and undefined while it is not between 0 and 100
export function typedShare(text: string): number | null | undefined {
  if (!text.trim()) return null;
  const value = evalMathExpr(text.replace(/%\s*$/, ""));
  if (value === null) return undefined;
  const share = value < 1 ? value : value / 100;
  // the division leaves digits no one typed
  return isShare(share) ? Number(share.toPrecision(12)) : undefined;
}

export const shareInput = (share: number): string => String(Number((share * 100).toPrecision(10)));

export function boundsQuery(choice: BoundsChoice): URLSearchParams {
  const query = new URLSearchParams();
  if (choice.coverage !== null) query.set("coverage", String(choice.coverage));
  if (choice.confidence !== null) query.set("confidence", String(choice.confidence));
  return query;
}

export function valuesQuery(metric: string, at: number | undefined, confidence: number): URLSearchParams {
  const query = new URLSearchParams({ metric, confidence: String(confidence) });
  if (at !== undefined) query.set("at", String(at));
  return query;
}

const convert = (value: number | null, to: UnitConversion): number | null =>
  value === null ? null : value * to.scale + to.offset;

export function convertBound(bound: MetricBound, to: UnitConversion | null): MetricBound {
  if (!to) return bound;
  return {
    ...bound,
    column: convertColumn(bound.column, to),
    under: convert(bound.under, to),
    over: convert(bound.over, to),
  };
}

export function convertValues(found: MetricValues, to: UnitConversion | null): MetricValues {
  if (!to) return found;
  return {
    ...found,
    column: convertColumn(found.column, to),
    values: found.values.map((v) => v * to.scale + to.offset),
    nominal: convert(found.nominal, to),
    at: convert(found.at, to),
  };
}

export function limitText(bound: MetricBound): string {
  if (bound.limits_vary) return "differ between trials";
  const { lower, upper } = bound.column;
  const limits: string[] = [];
  if (lower !== null) limits.push(`≥ ${formatNumber(lower)}`);
  if (upper !== null) limits.push(`≤ ${formatNumber(upper)}`);
  return limits.join(", ") || "none";
}

export const rangeText = (share: Share): string => `${percentText(share.low)} to ${percentText(share.high)}`;

// the chip of the Mosaic's tiles a bound is shown in: green when it is inside the limit, red when it is not, and
// plain without a limit to judge by
type Chip = "badge-success" | "badge-failure" | "badge-plain";

export function boundChip(bound: MetricBound, side: "under" | "over"): Chip {
  const value = bound[side];
  const limit = side === "under" ? bound.column.upper : bound.column.lower;
  if (value === null || limit === null) return "badge-plain";
  return (side === "under" ? value <= limit : value >= limit) ? "badge-success" : "badge-failure";
}

export const CHIP_TITLES: Record<Chip, string> = {
  "badge-success": "Shown to be inside the limit",
  "badge-failure": "Not inside the limit",
  "badge-plain": "No limit to judge it by",
};

export const boundText = (value: number | null, needed: number): string =>
  value === null ? `needs ${needed} trials` : formatNumber(value);

export const trialsText = (bound: MetricBound): string =>
  bound.left_out > 0 ? `${bound.trials} (${bound.left_out} left out)` : String(bound.trials);

// the probability of landing at or under a value, and of landing over it, which has the rest of the range
export function atText(found: MetricValues): string {
  const share = found.at_or_under;
  if (!share || found.at === null) return "";
  const over: Share = { ...share, probability: 1 - share.probability, low: 1 - share.high, high: 1 - share.low };
  const at = formatNumber(found.at);
  return `At or under ${at}: ${percentText(share.probability)} (${rangeText(share)}). Over ${at}: ${percentText(over.probability)} (${rangeText(over)}).`;
}

// bins by Rice's rule, as post-processing draws them
export function binCounts(values: number[]): { centers: number[]; counts: number[]; width: number } {
  if (values.length === 0) return { centers: [], counts: [], width: 0 };
  const low = Math.min(...values);
  const high = Math.max(...values);
  if (low === high) return { centers: [low], counts: [values.length], width: 1 };
  const bins = Math.max(1, Math.ceil(Number((2 * Math.cbrt(values.length)).toFixed(9))));
  const width = (high - low) / bins;
  const counts = new Array<number>(bins).fill(0);
  for (const value of values) {
    const at = Math.min(bins - 1, Math.floor((value - low) / width));
    counts[at] = (counts[at] ?? 0) + 1;
  }
  return { centers: counts.map((_, i) => low + (i + 0.5) * width), counts, width };
}

// theme colors resolved by the caller
export interface HistogramColors {
  font: string;
  grid: string;
  bar: string;
  limit: string;
  bound: string;
  nominal: string;
  asked: string;
  tooltipBg: string;
  tooltipFont: string;
}

// what a metric measured, with its limits, its bounds, the nominal trial, and the value asked about
export function histogramFigure(
  found: MetricValues,
  bound: MetricBound,
  coverage: number,
  colors: HistogramColors,
): { traces: object[]; layout: object } {
  const column: CorrelationColumn = found.column;
  const { centers, counts, width } = binCounts(found.values);
  const marks: { value: number; text: string; color: string; dash: string; width: number }[] = [];
  const mark = (value: number | null, text: string, color: string, dash: string, thickness = 2) => {
    if (value !== null) marks.push({ value, text, color, dash, width: thickness });
  };
  mark(column.lower, "limit", colors.limit, "dash");
  mark(column.upper, "limit", colors.limit, "dash");
  mark(bound.over, `${percentText(coverage)} over`, colors.bound, "solid");
  mark(bound.under, `${percentText(coverage)} under`, colors.bound, "solid");
  mark(found.nominal, "nominal", colors.nominal, "solid", 3);
  mark(found.at, "your value", colors.asked, "dashdot", 3);

  const layout = {
    autosize: true,
    margin: { l: 60, r: 20, t: 60, b: 60 },
    paper_bgcolor: "rgba(0,0,0,0)",
    plot_bgcolor: "rgba(0,0,0,0)",
    font: { color: colors.font, family: "monospace", size: 14 },
    xaxis: { gridcolor: colors.grid, zeroline: false, title: { text: escapeHtml(column.label) } },
    yaxis: { gridcolor: colors.grid, zeroline: false, title: { text: "Trials" } },
    shapes: marks.map((m) => ({
      type: "line",
      yref: "paper",
      y0: 0,
      y1: 1,
      x0: m.value,
      x1: m.value,
      line: { color: m.color, width: m.width, dash: m.dash },
    })),
    // at staggered heights, since a bound often sits close beside a limit or another bound
    annotations: marks.map((m, i) => ({
      x: m.value,
      yref: "paper",
      y: 1 + 0.07 * (i % 3),
      yanchor: "bottom",
      text: m.text,
      showarrow: false,
      font: { color: m.color, size: 13 },
    })),
    bargap: 0.05,
    hoverlabel: {
      bgcolor: colors.tooltipBg,
      font: { color: colors.tooltipFont, family: "monospace", size: 14 },
    },
  };
  const bars = {
    type: "bar",
    x: centers,
    y: counts,
    width: counts.map(() => width),
    marker: { color: colors.bar },
    hovertemplate: "%{x:.6g}: %{y} trials<extra></extra>",
  };
  return { traces: [bars], layout };
}
