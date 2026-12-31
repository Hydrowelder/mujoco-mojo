// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// the Mosaic's input distributions: what the trials drew of one input, as a histogram under its distribution's PDF or
// PMF, and as a table of the trials, filtered as the tiles are and able to hand its filter to them

import type { InputDraw, InputDraws } from "../../models";
import { formatPercentile } from "../shared/format";
import { evalMathExpr } from "../shared/math-expr";
import { binCounts } from "./metric-bounds";
import { arrangeTrials, trialNumber, type GridView, type Outcome, type TrialValues } from "./trial-grid";

const PICK_KEY = "mojo:input-distribution";

// where the table's filter is kept for the tab
export const INPUT_VIEW_KEY = "mojo:input-view";

// the `sort` of the table's view when its rows are ordered by the value drawn, and not by trial number
export const BY_VALUE = "value";

type Limits = Pick<GridView, "min" | "max" | "choice">;

// what a view lets go of when another input is picked, since limits belong to the input they were set on
export const NO_LIMITS = { min: "", max: "", choice: "" } as const;

export function loadInputPick(): string | null {
  try {
    return localStorage.getItem(PICK_KEY);
  } catch {
    return null;
  }
}

export function saveInputPick(key: string): string {
  try {
    localStorage.setItem(PICK_KEY, key);
  } catch {
    // the page still shows it
  }
  return key;
}

export const isCategorical = (found: InputDraws): boolean => found.distribution.chart_type === "categorical";

export const drawValues = (found: InputDraws): TrialValues =>
  Object.fromEntries(found.draws.map((draw) => [draw.trial, draw.value]));

export interface InputRow extends InputDraw {
  outcome: Outcome;
}

// the stretch of a numeric input's axis the chart is zoomed to
export type Zoom = readonly [low: number, high: number];

// the zoom after plotly's relayout event, which may say nothing of the value axis, as a resize does not
export function zoomAfter(
  zoom: Zoom | null,
  event: Record<string, unknown>,
  axis: "xaxis" | "yaxis" = "xaxis",
): Zoom | null {
  if (event[`${axis}.autorange`]) return null;
  const [a, b] = (event[`${axis}.range`] ?? [event[`${axis}.range[0]`], event[`${axis}.range[1]`]]) as unknown[];
  if (typeof a !== "number" || typeof b !== "number") return zoom;
  return [Math.min(a, b), Math.max(a, b)];
}

const inZoom = (value: number | string, zoom: Zoom | null): boolean =>
  zoom === null || (typeof value === "number" && value >= zoom[0] && value <= zoom[1]);

// the trials of `listed` that drew the input, as the view and the chart's zoom ask for them
export function inputRows(
  listed: readonly string[],
  found: InputDraws,
  view: GridView,
  outcomeOf: (trial: string) => Outcome,
  zoom: Zoom | null = null,
): InputRow[] {
  const draws = new Map(found.draws.filter((draw) => inZoom(draw.value, zoom)).map((draw) => [draw.trial, draw]));
  const drew = listed.filter((trial) => draws.has(trial));
  // limits are on the value drawn, whichever way the rows are ordered
  const shown = arrangeTrials(drew, { ...view, sort: BY_VALUE, failed: "" }, { outcomeOf, sorted: drawValues(found) });
  if (view.sort !== BY_VALUE) {
    const direction = view.descending ? -1 : 1;
    shown.sort((a, b) => direction * (trialNumber(a) - trialNumber(b)));
  }
  return shown.map((trial) => ({ ...draws.get(trial)!, outcome: outcomeOf(trial) }));
}

// the tiles' view that shows the table's trials. it is sorted by the input, which is what its limits are on
export const tilesView = (view: GridView, key: string): GridView => ({ ...view, sort: key, failed: "" });

// what the draws table's stat column is for, as markdown
export const DRAW_HELP = {
  stat: "How far the draw is from the middle of its distribution: in standard deviations (σ) when the distribution has a mean and a spread, and otherwise as a percentile. One past 2σ is marked.",
};

export function statText(draw: InputDraw): string {
  if (draw.z_score !== null) return `${draw.z_score >= 0 ? "+" : ""}${draw.z_score.toFixed(2)}σ`;
  return draw.percentile === null ? "-" : formatPercentile(draw.percentile);
}

export interface InputBar {
  // a number, or a categorical input's choice
  x: number | string;
  count: number;
  // the share of the draws, per unit of x for a continuous input, so it compares with the PDF or PMF
  height: number;
  width: number;
  // the least and greatest number in the bar, and the nearest ones outside it
  range: { low: number; high: number; before: number | undefined; after: number | undefined } | null;
}

// the histogram of what was drawn. the nominal trial is left out, since its value was chosen
export function inputBars(found: InputDraws): InputBar[] {
  const drawn = found.draws.filter((draw) => !draw.nominal).map((draw) => draw.value);
  if (drawn.length === 0) return [];

  if (isCategorical(found)) {
    const counts = new Map<string, number>(found.distribution.cat_labels.map((label) => [label, 0]));
    for (const value of drawn) counts.set(String(value), (counts.get(String(value)) ?? 0) + 1);
    return [...counts].map(([x, count]) => ({ x, count, height: count / drawn.length, width: 0.4, range: null }));
  }

  const values = drawn.filter((value): value is number => typeof value === "number").sort((a, b) => a - b);
  const discrete = found.distribution.chart_type === "discrete";
  let bins: { x: number; count: number }[];
  let width = 0.8;
  if (discrete) {
    const counts = new Map<number, number>();
    for (const value of values) counts.set(value, (counts.get(value) ?? 0) + 1);
    bins = [...counts].map(([x, count]) => ({ x, count }));
  } else {
    const binned = binCounts(values);
    width = binned.width;
    bins = binned.centers.map((x, i) => ({ x, count: binned.counts[i]! }));
  }

  // the values are sorted, so each bin holds the next `count` of them
  let from = 0;
  return bins.map(({ x, count }) => {
    const to = from + count;
    const range =
      count === 0 ? null : { low: values[from]!, high: values[to - 1]!, before: values[from - 1], after: values[to] };
    from = to;
    return { x, count, height: count / values.length / (discrete ? 1 : width), width, range };
  });
}

// the bar a click at `x` is on
export function barAt(bars: readonly InputBar[], x: unknown): InputBar | undefined {
  if (typeof x === "string") return bars.find((bar) => bar.x === x);
  if (typeof x !== "number") return undefined;
  return bars.find((bar) => typeof bar.x === "number" && bar.count > 0 && Math.abs(x - bar.x) <= bar.width / 2);
}

// the shortest number at or past `value` on `side` that stops short of `next`: a limit that takes in a bar and
// nothing beside it, without every digit of a draw
function shortLimit(value: number, next: number | undefined, side: -1 | 1): number {
  if (value === 0) return 0;
  const magnitude = Math.floor(Math.log10(Math.abs(value)));
  for (let digits = 3; digits < 16; digits++) {
    const scale = 10 ** (digits - 1 - magnitude);
    const round = side < 0 ? Math.floor : Math.ceil;
    const limit = Number((round(value * scale) / scale).toPrecision(digits));
    const takesIn = side * (limit - value) >= 0;
    if (takesIn && (next === undefined || side * (next - limit) > 0)) return limit;
  }
  return value;
}

// the limits that take in the numbers of a range and nothing beside it
function rangeLimits({ low, high, before, after }: NonNullable<InputBar["range"]>) {
  return { min: String(shortLimit(low, before, -1)), max: String(shortLimit(high, after, 1)), choice: "" };
}

// the limits that show a bar's trials, or nothing for an empty bar
export function barLimits(bar: InputBar): Limits | null {
  if (typeof bar.x === "string") return { ...NO_LIMITS, choice: bar.x };
  return bar.range ? rangeLimits(bar.range) : null;
}

// the view with its limits drawn in to the zoom, which is how the tiles can take it, since they have no chart
export function zoomedView(view: GridView, found: InputDraws, zoom: Zoom | null): GridView {
  if (!zoom) return view;
  const values = found.draws
    .flatMap((draw) => (typeof draw.value === "number" ? [draw.value] : []))
    .sort((a, b) => a - b);
  const shown = values.filter((value) => inZoom(value, zoom));
  const from = values.findIndex((value) => inZoom(value, zoom));
  const limits = shown.length
    ? rangeLimits({ low: shown[0]!, high: shown.at(-1)!, before: values[from - 1], after: values[from + shown.length] })
    : { min: String(zoom[0]), max: String(zoom[1]) };
  // a limit typed inside the zoom stands
  const min = evalMathExpr(view.min);
  const max = evalMathExpr(view.max);
  return {
    ...view,
    min: min !== null && min > Number(limits.min) ? view.min : limits.min,
    max: max !== null && max < Number(limits.max) ? view.max : limits.max,
  };
}

// the limits after a click on a bar. clicking the bar already shown lets them go
export function clickedLimits(view: GridView, bar: InputBar): Limits {
  const limits = barLimits(bar) ?? NO_LIMITS;
  const held = limits.min === view.min && limits.max === view.max && limits.choice === view.choice;
  return held ? NO_LIMITS : limits;
}

// as long as plotly waits to take a second click for a double-click
const DOUBLE_CLICK_MS = 300;

export interface ChartClick {
  at: number;
  // the limits as the click found them
  found: Limits;
}

// the limits after a click on the chart's bar. plotly reports both clicks of a double-click, which is for zooming out,
// so the second puts back what the first changed
export function chartClicked(
  view: GridView,
  bar: InputBar,
  last: ChartClick | null,
  at: number,
): { limits: Limits; click: ChartClick | null } {
  if (last && at - last.at < DOUBLE_CLICK_MS) return { limits: last.found, click: null };
  const { min, max, choice } = view;
  return { limits: clickedLimits(view, bar), click: { at, found: { min, max, choice } } };
}
