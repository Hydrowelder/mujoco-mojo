// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// how an optimization's scores, or another metric of its trials, are changing: a rolling average through the noise, and
// the rate each stretch of the trials is rising or falling at, with how sure that is

import { formatSigFig } from "../shared/format";
import type { Zoom } from "./input-draws";

// what the optimization section remembers: the metric shown (null is the score), how many trials the average is over
// (null is worked out from how many trials there are) and how many stretches the rates are given for
export interface TrendChoice {
  column: string | null;
  window: number | null;
  stretches: number;
}

const STORAGE_KEY = "mojo:mosaic:optimization";

export const DEFAULT_STRETCHES = 3;
export const MAX_STRETCHES = 20;

const MIN_WINDOW = 5;
const MAX_WINDOW = 200;

// a rate needs this many averages to be fitted, since a line through fewer says nothing of how sure it is
export const MIN_AVERAGES = 4;

// the fewest trials an average can take (the box's `data-min` in mosaic.html)
const LEAST_WINDOW = 2;

const isWindow = (value: unknown): value is number => Number.isInteger(value) && (value as number) >= LEAST_WINDOW;

const isStretches = (value: unknown): value is number =>
  Number.isInteger(value) && (value as number) >= 1 && (value as number) <= MAX_STRETCHES;

export function loadTrendChoice(): TrendChoice {
  const none: TrendChoice = { column: null, window: null, stretches: DEFAULT_STRETCHES };
  try {
    const saved = JSON.parse(localStorage.getItem(STORAGE_KEY) ?? "null") as Partial<TrendChoice> | null;
    if (!saved || typeof saved !== "object") return none;
    return {
      column: typeof saved.column === "string" ? saved.column : null,
      window: isWindow(saved.window) ? saved.window : null,
      stretches: isStretches(saved.stretches) ? saved.stretches : DEFAULT_STRETCHES,
    };
  } catch {
    return none;
  }
}

export function saveTrendChoice(choice: TrendChoice): TrendChoice {
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(choice));
  } catch {
    // the choice still holds for this page
  }
  return choice;
}

// a window typed in a box: null when it is empty, undefined while it is not a number of trials that can be averaged
export function typedWindow(text: string): number | null | undefined {
  if (!text.trim()) return null;
  const value = Number(text);
  return isWindow(value) ? value : undefined;
}

// a number of stretches typed in a box: null when it is empty, undefined while it is not a whole number of them
export function typedStretches(text: string): number | null | undefined {
  if (!text.trim()) return null;
  const value = Number(text);
  return isStretches(value) ? value : undefined;
}

// about thirty averages across the run, which is as many as the eye can follow
export function defaultWindow(count: number): number {
  return Math.max(MIN_WINDOW, Math.min(MAX_WINDOW, Math.round(count / 30)));
}

export interface Line {
  x: number[];
  y: number[];
}

// the mean of each run of `window` trials in a row, placed at the mean trial number of the run. a run that the trials
// do not fill is not drawn, so the line starts and ends half a window inside the trials
export function rollingMean(numbers: readonly number[], values: readonly number[], window: number): Line {
  const line: Line = { x: [], y: [] };
  const count = Math.min(numbers.length, values.length);
  if (window < 1 || count < window) return line;
  const sums = { x: 0, y: 0 };
  for (let i = 0; i < count; i++) {
    sums.x += numbers[i]!;
    sums.y += values[i]!;
    if (i >= window) {
      sums.x -= numbers[i - window]!;
      sums.y -= values[i - window]!;
    }
    if (i >= window - 1) {
      line.x.push(sums.x / window);
      line.y.push(sums.y / window);
    }
  }
  return line;
}

// the 97.5th percentile of Student's t for 1 to 30 degrees of freedom, which a line through few averages needs
const T_CRITICAL = [
  12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228, 2.201, 2.179, 2.16, 2.145, 2.131, 2.12, 2.11,
  2.101, 2.093, 2.086, 2.08, 2.074, 2.069, 2.064, 2.06, 2.056, 2.052, 2.048, 2.045, 2.042,
];

const tCritical = (degrees: number): number => T_CRITICAL[degrees - 1] ?? 1.96;

export interface Stretch {
  // the first and last trial numbers in it, and how many trials
  first: number;
  last: number;
  trials: number;
  // how many averages of `window` trials the stretch held, of the MIN_AVERAGES a rate needs
  averages: number;
  window: number;
  // the change in the value for every 100 trials and how far off that could be, or null when there were too few averages
  rate: number | null;
  error: number | null;
  // whether the rate stands out from the noise of the averages
  clear: boolean;
  // the fitted line across the stretch
  line: Line | null;
}

interface Fit {
  slope: number;
  intercept: number;
  error: number;
}

// the least squares line through the points, with the standard error of its slope
function fitLine(x: readonly number[], y: readonly number[]): Fit | null {
  const n = x.length;
  if (n < MIN_AVERAGES) return null;
  const meanX = x.reduce((a, b) => a + b, 0) / n;
  const meanY = y.reduce((a, b) => a + b, 0) / n;
  let sxx = 0;
  let sxy = 0;
  for (let i = 0; i < n; i++) {
    sxx += (x[i]! - meanX) ** 2;
    sxy += (x[i]! - meanX) * (y[i]! - meanY);
  }
  if (sxx === 0) return null;
  const slope = sxy / sxx;
  const intercept = meanY - slope * meanX;
  let residual = 0;
  for (let i = 0; i < n; i++) residual += (y[i]! - (intercept + slope * x[i]!)) ** 2;
  return { slope, intercept, error: Math.sqrt(residual / (n - 2) / sxx) };
}

// the values of a run of trials as averages of equal numbers of trials in a row, each of about `window` trials. a
// stretch is fitted through these and not the trials, since trials played against the same serves are not independent
function averages(numbers: readonly number[], values: readonly number[], window: number): Line {
  const buckets = Math.floor(numbers.length / window);
  const line: Line = { x: [], y: [] };
  for (let b = 0; b < buckets; b++) {
    const from = Math.round((b * numbers.length) / buckets);
    const to = Math.round(((b + 1) * numbers.length) / buckets);
    const size = to - from;
    line.x.push(numbers.slice(from, to).reduce((a, c) => a + c, 0) / size);
    line.y.push(values.slice(from, to).reduce((a, c) => a + c, 0) / size);
  }
  return line;
}

// how the values change over `count` stretches of equal numbers of trials, within the trial numbers of `range` when
// there is one
export function stretchTrends(
  numbers: readonly number[],
  values: readonly number[],
  window: number,
  count: number,
  range: Zoom | null = null,
): Stretch[] {
  const inView: number[] = [];
  numbers.forEach((number, i) => {
    if (i < values.length && (range === null || (number >= range[0] && number <= range[1]))) inView.push(i);
  });
  const shown = { x: inView.map((i) => numbers[i]!), y: inView.map((i) => values[i]!) };
  const stretches: Stretch[] = [];
  for (let s = 0; s < count; s++) {
    const from = Math.round((s * shown.x.length) / count);
    const to = Math.round(((s + 1) * shown.x.length) / count);
    if (to <= from) continue;
    const x = shown.x.slice(from, to);
    const y = shown.y.slice(from, to);
    const means = averages(x, y, window);
    const fit = fitLine(means.x, means.y);
    const first = x[0]!;
    const last = x[x.length - 1]!;
    stretches.push({
      first,
      last,
      trials: x.length,
      averages: means.x.length,
      window,
      rate: fit ? fit.slope * 100 : null,
      error: fit ? fit.error * 100 : null,
      clear: fit ? Math.abs(fit.slope) > tCritical(means.x.length - 2) * fit.error : false,
      line: fit ? { x: [first, last], y: [fit.intercept + fit.slope * first, fit.intercept + fit.slope * last] } : null,
    });
  }
  return stretches;
}

// what each column of the rates table is for, as markdown
export const TREND_HELP = {
  trials: "The trial numbers of one stretch. The trials in view are split into equal stretches.",
  rate: "How much the value changes for every 100 trials, from a line fitted through the stretch's averages, and the error of that change.",
  meaning: `Rising or falling when the change is larger than chance explains: more than the error times the 95% t value for the number of averages. Otherwise it reads no clear change. A line needs at least ${MIN_AVERAGES} averages, so a stretch with fewer says how many it had.`,
};

const signed = (value: number): string => (value > 0 ? `+${formatSigFig(value)}` : formatSigFig(value));

export interface StretchRow {
  trials: string;
  rate: string;
  verdict: string;
}

export function stretchRow(stretch: Stretch): StretchRow {
  const trials = stretch.first === stretch.last ? `${stretch.first}` : `${stretch.first}-${stretch.last}`;
  if (stretch.rate === null || stretch.error === null) {
    const held = `${stretch.averages} ${stretch.averages === 1 ? "average" : "averages"} of ${stretch.window} trials`;
    return { trials, rate: "no rate", verdict: `${held}, ${MIN_AVERAGES} are needed. Use fewer stretches or a smaller average.` };
  }
  const rate = `${signed(stretch.rate)} ± ${formatSigFig(stretch.error)}`;
  if (!stretch.clear) return { trials, rate, verdict: "no clear change" };
  return { trials, rate, verdict: stretch.rate > 0 ? "rising" : "falling" };
}
