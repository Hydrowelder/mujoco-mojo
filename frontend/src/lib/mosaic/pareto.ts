// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// the Mosaic's Pareto front: two metrics against each other, and the trials no other trial beats on both. which way is
// better for each is what the metric declared, or what the user picked instead

import { baseLayout, type ScoreColors } from "./score-history";

export type Direction = "minimize" | "maximize";

export interface ParetoChoice {
  // the two columns' keys, null for the first two the job has
  x: string | null;
  y: string | null;
  // the direction the user picked for a column, over the one it declared
  directions: Record<string, Direction>;
}

const STORAGE_KEY = "mojo:mosaic:pareto";

const isDirection = (value: unknown): value is Direction => value === "minimize" || value === "maximize";

export function loadParetoChoice(): ParetoChoice {
  const none: ParetoChoice = { x: null, y: null, directions: {} };
  try {
    const saved = JSON.parse(localStorage.getItem(STORAGE_KEY) ?? "null") as Partial<ParetoChoice> | null;
    if (!saved || typeof saved !== "object") return none;
    const directions: Record<string, Direction> = {};
    for (const [key, value] of Object.entries(saved.directions ?? {})) {
      if (isDirection(value)) directions[key] = value;
    }
    return {
      x: typeof saved.x === "string" ? saved.x : null,
      y: typeof saved.y === "string" ? saved.y : null,
      directions,
    };
  } catch {
    return none;
  }
}

export function saveParetoChoice(choice: ParetoChoice): ParetoChoice {
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(choice));
  } catch {
    // the choice still holds for this page
  }
  return choice;
}

// which way is better for a column: the one picked, else the one it declared, else lower, which is how most
// measurements of a design (an error, a time, a cost) read
export function directionOf(
  key: string,
  declared: Direction | null | undefined,
  choice: ParetoChoice,
): Direction {
  return choice.directions[key] ?? declared ?? "minimize";
}

export interface ParetoPoint {
  x: number;
  y: number;
}

// the indices of the points no other point beats: at least as good on both and better on one. a point that repeats
// another exactly is on the front with it
export function paretoFront(points: readonly ParetoPoint[], dx: Direction, dy: Direction): number[] {
  const sx = dx === "minimize" ? 1 : -1;
  const sy = dy === "minimize" ? 1 : -1;
  const order = points.map((_, i) => i).sort((a, b) => sx * (points[a]!.x - points[b]!.x) || sy * (points[a]!.y - points[b]!.y));
  const front: number[] = [];
  let bestY: number | undefined;
  for (const i of order) {
    const point = points[i]!;
    const last = front.length > 0 ? points[front[front.length - 1]!]! : undefined;
    const better = bestY === undefined || sy * (point.y - bestY) < 0;
    const same = last !== undefined && point.x === last.x && point.y === last.y;
    if (better || same) {
      front.push(i);
      if (better) bestY = point.y;
    }
  }
  return front.sort((a, b) => a - b);
}

export interface ParetoData {
  // a trial's folder name and its value of each metric, for the trials that have both
  trials: string[];
  x: number[];
  y: number[];
}

// the trials that have a number for both metrics, in trial order
export function pairedValues(
  trials: readonly string[],
  xs: Readonly<Record<string, unknown>>,
  ys: Readonly<Record<string, unknown>>,
  convertX: (value: number) => number = (v) => v,
  convertY: (value: number) => number = (v) => v,
): ParetoData {
  const out: ParetoData = { trials: [], x: [], y: [] };
  for (const trial of trials) {
    const x = xs[trial];
    const y = ys[trial];
    if (typeof x !== "number" || typeof y !== "number") continue;
    out.trials.push(trial);
    out.x.push(convertX(x));
    out.y.push(convertY(y));
  }
  return out;
}

const better = (direction: Direction): string => (direction === "minimize" ? "lower is better" : "higher is better");

export function paretoSummary(data: ParetoData, front: readonly number[]): string {
  if (data.trials.length === 0) return "No trial has both";
  return `${front.length} of ${data.trials.length} trial${data.trials.length === 1 ? "" : "s"} on the front`;
}

export interface ParetoAxes {
  xLabel: string;
  yLabel: string;
  dx: Direction;
  dy: Direction;
}

export function paretoFigure(
  data: ParetoData,
  front: readonly number[],
  axes: ParetoAxes,
  colors: ScoreColors,
  resets = 0,
): { traces: object[]; layout: object } | null {
  if (data.trials.length === 0) return null;
  const onFront = new Set(front);
  const rest = data.trials.map((_, i) => i).filter((i) => !onFront.has(i));
  const pick = (indices: readonly number[]) => ({
    x: indices.map((i) => data.x[i]),
    y: indices.map((i) => data.y[i]),
    customdata: indices.map((i) => data.trials[i]),
  });
  // the front as a staircase, from its end that is best in x, so the line runs along what the trials give up
  const line = [...front].sort((a, b) => (axes.dx === "minimize" ? 1 : -1) * (data.x[a]! - data.x[b]!));
  const traces: object[] = [
    {
      type: "scatter",
      mode: "markers",
      name: "other trials",
      ...pick(rest),
      marker: { color: colors.point, size: 5, opacity: 0.5 },
      hovertemplate: "%{customdata}: %{x:.4g}, %{y:.4g}<extra></extra>",
    },
    {
      type: "scatter",
      mode: "lines+markers",
      name: "front",
      ...pick(line),
      line: { color: colors.best, width: 2, shape: "hv" },
      marker: { color: colors.best, size: 8 },
      hovertemplate: "%{customdata}: %{x:.4g}, %{y:.4g}<extra></extra>",
    },
  ];
  const layout = {
    ...baseLayout(colors),
    xaxis: { title: { text: `${axes.xLabel} (${better(axes.dx)})` }, gridcolor: colors.grid, zeroline: false },
    yaxis: { title: { text: `${axes.yLabel} (${better(axes.dy)})` }, gridcolor: colors.grid, zeroline: false },
    legend: { orientation: "h", x: 0, y: 1.02, yanchor: "bottom" },
    hovermode: "closest",
    uirevision: `pareto/${resets}`,
  };
  return { traces, layout };
}
