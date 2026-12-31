// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// which of the Mosaic's tiles are shown and in what order. every trial shown stays a tile in the one grid

import { evalMathExpr } from "../shared/math-expr";
import { formatNumber } from "../shared/metrics/format";
import type { trialOutcome } from "../trial/status";

export type Outcome = ReturnType<typeof trialOutcome>;

export const OUTCOMES: readonly { outcome: Outcome; label: string }[] = [
  { outcome: "success", label: "Success" },
  { outcome: "failure", label: "Failed" },
  { outcome: "error", label: "Error" },
];

export type TrialValue = number | boolean | string;

// each trial's value in one column of the job's table, by trial folder name. a trial with none is left out
export type TrialValues = Record<string, TrialValue>;

export interface GridView {
  search: string;
  // the outcomes asked for, where none asks for all
  outcomes: Outcome[];
  // key of the column the tiles are ordered by, or "" for the trial number
  sort: string;
  descending: boolean;
  // key of the requirement whose failing trials alone are shown, or ""
  failed: string;
  // limits on the sorted column, as typed
  min: string;
  max: string;
  // the one value of the sorted column shown, such as a categorical input's choice, or ""
  choice: string;
}

export const defaultView = (): GridView => ({
  search: "",
  outcomes: [],
  sort: "",
  descending: false,
  failed: "",
  min: "",
  max: "",
  choice: "",
});

// kept for the tab, so going back from a trial finds the grid as it was left
const STORAGE_KEY = "mojo:mosaic-view";

export function loadView(storageKey = STORAGE_KEY): GridView {
  const view = defaultView();
  try {
    const saved = JSON.parse(sessionStorage.getItem(storageKey) ?? "null") as Partial<GridView> | null;
    for (const key of ["search", "sort", "failed", "min", "max", "choice"] as const) {
      const value = saved?.[key];
      if (typeof value === "string") view[key] = value;
    }
    view.descending = saved?.descending === true;
    view.outcomes = OUTCOMES.map((o) => o.outcome).filter((o) => saved?.outcomes?.includes(o));
  } catch {
    // an unreadable view starts over
  }
  return view;
}

export function saveView(view: GridView, storageKey = STORAGE_KEY): void {
  try {
    sessionStorage.setItem(storageKey, JSON.stringify(view));
  } catch {
    // the page still holds the view
  }
}

export const trialNumber = (trial: string): number => Number(trial.split("_").pop() ?? "0");

// whether anything may be hiding trials
export const isFiltered = (view: GridView): boolean =>
  [view.search, view.failed, view.min, view.max, view.choice].some((text) => text.trim() !== "") ||
  view.outcomes.length > 0;

// the outcomes picked once `outcome` is clicked
export const toggledOutcomes = (picked: readonly Outcome[], outcome: Outcome): Outcome[] =>
  picked.includes(outcome) ? picked.filter((o) => o !== outcome) : [...picked, outcome];

export interface GridData {
  outcomeOf: (trial: string) => Outcome;
  // the sorted column's values and the failed requirement's verdicts, each undefined until it has loaded
  sorted?: TrialValues | undefined;
  verdicts?: TrialValues | undefined;
}

const collator = new Intl.Collator(undefined, { numeric: true });

const compare = (a: TrialValue, b: TrialValue): number =>
  typeof a === "number" && typeof b === "number" ? a - b : collator.compare(String(a), String(b));

// the trials the view asks for, in its order
export function arrangeTrials(trials: readonly string[], view: GridView, data: GridData): string[] {
  const { sorted, verdicts } = data;
  const needle = view.search.trim().toLowerCase();
  const min = view.sort && sorted ? evalMathExpr(view.min) : null;
  const max = view.sort && sorted ? evalMathExpr(view.max) : null;

  const shown = trials.filter((trial) => {
    if (needle && !trial.toLowerCase().includes(needle)) return false;
    if (view.outcomes.length > 0 && !view.outcomes.includes(data.outcomeOf(trial))) return false;
    if (view.failed && verdicts && verdicts[trial] !== false) return false;
    if (view.choice && view.sort && sorted && String(sorted[trial]) !== view.choice) return false;
    if (min === null && max === null) return true;
    const value = sorted?.[trial];
    return typeof value === "number" && (min === null || value >= min) && (max === null || value <= max);
  });

  const direction = view.descending ? -1 : 1;
  const byNumber = (a: string, b: string) => trialNumber(a) - trialNumber(b);
  if (!view.sort || !sorted) return shown.sort((a, b) => direction * byNumber(a, b));
  return shown.sort((a, b) => {
    const x = sorted[a];
    const y = sorted[b];
    // a trial without a value goes last in either direction
    if (x === undefined || y === undefined) return Number(x === undefined) - Number(y === undefined) || byNumber(a, b);
    return direction * compare(x, y) || byNumber(a, b);
  });
}

// the trial that enter opens from the search box: the one with the number typed, else the only one shown
export function enteredTrial(shown: readonly string[], search: string): string | null {
  const text = search.trim();
  if (!text) return null;
  const numbered = /^\d+$/.test(text) ? shown.find((trial) => trialNumber(trial) === Number(text)) : undefined;
  return numbered ?? (shown.length === 1 ? shown[0]! : null);
}

export const TILES_PER_ROW = 10;
export const TILES_PER_PAGE = 100;

// the grid's `grid-template-columns`: ten tiles to a row, and fewer only where a tenth of the width is too narrow
// for the longest name. it counts on a monospace grid with a 0.5rem gap
export function gridColumns(trials: readonly string[]): string {
  const longest = trials.reduce((chars, trial) => Math.max(chars, trial.length), 0);
  // a pixel under a tenth, so that rounding never pushes the tenth tile down a row
  const tenth = `(100% - ${TILES_PER_ROW - 1} * 0.5rem) / ${TILES_PER_ROW} - 1px`;
  return `repeat(auto-fill, minmax(max(${longest}ch + 0.75rem, ${tenth}), 1fr))`;
}

export function valueText(value: TrialValue | undefined): string {
  if (value === undefined) return "no value";
  return typeof value === "number" ? formatNumber(value) : String(value);
}
