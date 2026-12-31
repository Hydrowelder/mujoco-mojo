// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// the curves fitted over a pair's plot on the Mosaic: which are picked, the point they are held to, and how they are
// drawn and described. the Dojo does the fitting

import type {
  Crossing,
  Fit,
  FitKind,
  FitPoint,
  FitReport,
  UnitConversion,
} from "../../models";
import { escapeHtml } from "../shared/html";
import { evalMathExpr } from "../shared/math-expr";

// each shape by its name, the term its button shows (as html), and the equation it fits
export const FIT_KINDS: { kind: FitKind; label: string; term: string; form: string }[] = [
  { kind: "linear", label: "Linear", term: "x", form: "y = ax + b" },
  { kind: "quadratic", label: "Quadratic", term: "x<sup>2</sup>", form: "y = ax² + bx + c" },
  { kind: "cubic", label: "Cubic", term: "x<sup>3</sup>", form: "y = ax³ + bx² + cx + d" },
  { kind: "exponential", label: "Exponential", term: "e<sup>x</sup>", form: "y = a·e^(bx)" },
  { kind: "logarithmic", label: "Logarithmic", term: "ln x", form: "y = a·ln(x) + b" },
  { kind: "power", label: "Power", term: "x<sup>b</sup>", form: "y = a·x^b" },
];

const STORAGE_KEY = "mojo:curve-fits";

export interface FitChoices {
  // the curves to fit, on every pair
  kinds: FitKind[];
  // the point each pair's curves are held to, its y in the unit the metric was recorded in
  pins: Record<string, FitPoint>;
}

const isPoint = (value: unknown): value is FitPoint => {
  const point = value as Partial<FitPoint> | null;
  return Number.isFinite(point?.x) && Number.isFinite(point?.y);
};

export function loadFitChoices(): FitChoices {
  const none: FitChoices = { kinds: [], pins: {} };
  try {
    const saved = JSON.parse(
      localStorage.getItem(STORAGE_KEY) ?? "null",
    ) as Partial<FitChoices> | null;
    if (!saved) return none;
    const picked = new Set<unknown>(
      Array.isArray(saved.kinds) ? saved.kinds : [],
    );
    return {
      kinds: FIT_KINDS.map((f) => f.kind).filter((kind) => picked.has(kind)),
      pins: Object.fromEntries(
        Object.entries(saved.pins ?? {}).filter(([, point]) => isPoint(point)),
      ),
    };
  } catch {
    return none;
  }
}

function saved(choices: FitChoices): FitChoices {
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(choices));
  } catch {
    // the choice still holds for this page
  }
  return choices;
}

export function toggleKind(choices: FitChoices, kind: FitKind): FitChoices {
  const picked = new Set(choices.kinds);
  if (!picked.delete(kind)) picked.add(kind);
  return saved({
    ...choices,
    kinds: FIT_KINDS.map((f) => f.kind).filter((k) => picked.has(k)),
  });
}

// by name, so a pair keeps its point in another job that has it
export const pairKey = (input: string, output: string): string =>
  `${input}\n${output}`;

export function withPin(
  choices: FitChoices,
  key: string,
  point: FitPoint | null,
): FitChoices {
  const pins = { ...choices.pins };
  if (point) pins[key] = point;
  else delete pins[key];
  return saved({ ...choices, pins });
}

// a stored point in the unit the metric is shown in
export const shownPin = (pin: FitPoint, to: UnitConversion | null): FitPoint =>
  to ? { x: pin.x, y: pin.y * to.scale + to.offset } : pin;

// the point typed into the two boxes, in the recorded unit. null when both are empty, which lets go of the point,
// and undefined while it is not yet two numbers
export function typedPin(
  x: string,
  y: string,
  to: UnitConversion | null,
): FitPoint | null | undefined {
  if (!x.trim() && !y.trim()) return null;
  const across = evalMathExpr(x);
  const up = evalMathExpr(y);
  if (across === null || up === null) return undefined;
  return { x: across, y: to ? (up - to.offset) / to.scale : up };
}

export function fitQuery(
  input: string,
  output: string,
  kinds: FitKind[],
  pin: FitPoint | undefined,
  unit: string | null,
): URLSearchParams {
  const query = new URLSearchParams({ source: input, output });
  for (const kind of kinds) query.append("fit", kind);
  if (pin) {
    query.set("through_x", String(pin.x));
    query.set("through_y", String(pin.y));
  }
  if (unit) query.set("unit", unit);
  return query;
}

export const fitLabel = (kind: FitKind): string =>
  FIT_KINDS.find((f) => f.kind === kind)?.label ?? kind;

export const r2Text = (r2: number | null): string =>
  r2 === null ? "-" : r2.toFixed(3);

// what each column of the fit table is for, as markdown
export const FIT_COLUMN_HELP = {
  fit: "The shape of the curve.",
  equation: "`x` is the input and `y` is the metric.",
  r2: "How much of the metric's variation the curve explains. 1 is a perfect fit.",
  adjusted_r2:
    "R² with a penalty for extra coefficients, which raise plain R² even when they only fit noise. Use this to select the best curve.",
  free_r2:
    "R² without your point. If it's much higher, the data disagrees with the point.",
  reaches:
    "Where the curve crosses a limit. About half the trials there are still past it.",
};

// the fits with the highest of a score, compared as the page writes it, so what reads as a tie is one. none for a
// single fit, which has nothing to be better than
export function bestFits(
  fits: Fit[],
  score: "r2" | "adjusted_r2",
): Set<FitKind> {
  const scores = fits
    .map((fit) => fit[score])
    .filter((value): value is number => value !== null);
  if (fits.length < 2 || scores.length === 0) return new Set();
  const best = r2Text(Math.max(...scores));
  return new Set(
    fits.filter((fit) => r2Text(fit[score]) === best).map((fit) => fit.kind),
  );
}

const number = (value: number): string => String(Number(value.toPrecision(4)));

export function crossingText(crossing: Crossing, input: string): string {
  const level = `${crossing.level} ${number(crossing.y)}`;
  if (crossing.x.length === 0) return `${level}: not within the data`;
  return `${level} at ${input} = ${crossing.x.map(number).join(", ")}`;
}

function fitTraces(fit: Fit, color: string, input: string): object[] {
  const label = fitLabel(fit.kind);
  const line = {
    name: `${label}, R² ${r2Text(fit.r2)}`,
    type: "scatter",
    mode: "lines",
    x: fit.x,
    y: fit.y,
    line: { color, width: 2 },
    hovertemplate: `${label}<br>%{x:.6g}, %{y:.6g}<extra></extra>`,
  };
  const reached = fit.crossings.flatMap((c) =>
    c.x.map((x) => ({ x, y: c.y, text: crossingText(c, input) })),
  );
  if (reached.length === 0) return [line];
  return [
    line,
    {
      name: `${label} at the limits`,
      type: "scatter",
      mode: "markers",
      x: reached.map((r) => r.x),
      y: reached.map((r) => r.y),
      text: reached.map((r) => escapeHtml(r.text)),
      marker: { color, symbol: "diamond", size: 11 },
      hovertemplate: `${label}<br>%{text}<extra></extra>`,
      showlegend: false,
    },
  ];
}

export interface FitColors {
  fits: Record<FitKind, string>;
  pin: string;
}

// a pair's figure with the fitted curves over it, where each reaches a limit, and the point they are held to
export function withFits(
  figure: { traces: object[]; layout: object },
  report: FitReport | null,
  pin: FitPoint | null,
  input: string,
  colors: FitColors,
): { traces: object[]; layout: object } {
  if (!report || report.fits.length === 0) return figure;
  const curves = report.fits.flatMap((fit) =>
    fitTraces(fit, colors.fits[fit.kind], input),
  );
  const held = pin
    ? [
        {
          name: "held to",
          type: "scatter",
          mode: "markers",
          x: [pin.x],
          y: [pin.y],
          marker: {
            color: colors.pin,
            symbol: "circle-cross-open",
            size: 15,
            line: { width: 2 },
          },
          hovertemplate: "held to<br>%{x:.6g}, %{y:.6g}<extra></extra>",
        },
      ]
    : [];
  return {
    traces: [...figure.traces, ...curves, ...held],
    layout: { ...figure.layout, showlegend: true },
  };
}
