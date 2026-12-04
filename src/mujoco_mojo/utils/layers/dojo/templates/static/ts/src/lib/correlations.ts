// the Mosaic's correlation matrix: the order of its rows, how each cell looks, and the plot of one pair

import type { Correlation, CorrelationColumn, CorrelationReport, PairPoints } from "../models";
import { escapeHtml } from "./html";

// a correlation at least this strong fills its cell with enough color to take the dark text, in either theme
const FILLED = 0.65;

// the inputs, strongest first: against the output `sortKey`, or against any output without one. an input with no
// correlation to sort by goes last
export function rankedInputs(report: CorrelationReport, sortKey: string | null): CorrelationColumn[] {
  const strength = new Map<string, number>();
  for (const pair of report.pairs) {
    if (sortKey !== null && pair.output !== sortKey) continue;
    strength.set(pair.input, Math.max(strength.get(pair.input) ?? 0, Math.abs(pair.r)));
  }
  return [...report.inputs].sort((a, b) => (strength.get(b.key) ?? -1) - (strength.get(a.key) ?? -1));
}

const PAIR_STORAGE_KEY = "mojo:correlation-pair";

// the column keys of the pair whose plot is open
export interface PairChoice {
  input: string;
  output: string;
}

export function loadPairChoice(): PairChoice | null {
  try {
    const saved = JSON.parse(localStorage.getItem(PAIR_STORAGE_KEY) ?? "null") as Partial<PairChoice> | null;
    return typeof saved?.input === "string" && typeof saved.output === "string"
      ? { input: saved.input, output: saved.output }
      : null;
  } catch {
    return null;
  }
}

// remembers the open pair for the next load of the page, or forgets it once it is closed
export function savePairChoice(choice: PairChoice | null): void {
  try {
    if (choice) localStorage.setItem(PAIR_STORAGE_KEY, JSON.stringify(choice));
    else localStorage.removeItem(PAIR_STORAGE_KEY);
  } catch {
    // the page still holds the pair
  }
}

// whether this job has the pair, which a remembered one may not
export const hasPair = (report: CorrelationReport, choice: PairChoice): boolean =>
  report.pairs.some((pair) => pair.input === choice.input && pair.output === choice.output);

export const standsOut = (pair: Correlation): boolean => Math.abs(pair.r) >= pair.noise_floor;

export const formatR = (r: number): string => `${r >= 0 ? "+" : ""}${r.toFixed(2)}`;

// the longest a column heading is drawn, in characters, before it is cut short
export const HEADING_CHARS = 32;

// a requirement's column holds whether it passed
export const headingText = (output: CorrelationColumn): string =>
  output.kind === "requirement" ? `passes ${output.name}` : output.label;

// the height of a row of headings slanted at 45 degrees, as a css length. the font is monospace, so a heading of n
// characters is n `ch` long, and slanted it rises by its length plus its line height, times sin 45
export function headingHeight(outputs: CorrelationColumn[]): string {
  const longest = Math.min(HEADING_CHARS, Math.max(0, ...outputs.map((output) => headingText(output).length)));
  return `calc((${longest}ch + 1.25rem) * 0.7071 + 0.5rem)`;
}

export interface CellLook {
  text: string;
  style: string;
  classes: string;
  title: string;
}

// cyan where the output rises with the input and rose where it falls, deeper the stronger. gray when the
// correlation is no stronger than chance
export function cellLook(
  pair: Correlation | undefined,
  input: CorrelationColumn,
  output: CorrelationColumn,
): CellLook {
  if (!pair) {
    return {
      text: "-",
      style: "",
      classes: "bg-chip/20 text-ink-muted",
      title: `${input.label} and ${output.label} do not both vary`,
    };
  }
  const title = `${output.label} against ${input.label}: ${formatR(pair.r)} over ${pair.trials} trials`;
  if (!standsOut(pair)) {
    return {
      text: formatR(pair.r),
      style: "",
      classes: "bg-chip/20 text-ink-muted",
      title: `${title}, within what chance gives (±${pair.noise_floor.toFixed(2)})`,
    };
  }
  const token = pair.r >= 0 ? "--color-correlation-up" : "--color-correlation-down";
  const share = Math.round(Math.min(Math.abs(pair.r), 1) * 100);
  return {
    text: formatR(pair.r),
    style: `background-color: color-mix(in srgb, var(${token}) ${share}%, transparent)`,
    classes: Math.abs(pair.r) >= FILLED ? "text-on-accent" : "text-ink-strong",
    title,
  };
}

export interface GridCell extends CellLook {
  output: CorrelationColumn;
  // whether there is a correlation, and so trials to plot
  found: boolean;
}

export interface GridRow {
  input: CorrelationColumn;
  cells: GridCell[];
}

// the matrix as the page draws it: a row for each input in `rankedInputs` order, a cell for each output
export function correlationGrid(report: CorrelationReport, sortKey: string | null): GridRow[] {
  const pairs = new Map(report.pairs.map((pair) => [`${pair.input}\n${pair.output}`, pair]));
  return rankedInputs(report, sortKey).map((input) => ({
    input,
    cells: report.outputs.map((output) => {
      const pair = pairs.get(`${input.key}\n${output.key}`);
      return { ...cellLook(pair, input, output), output, found: pair !== undefined };
    }),
  }));
}

// theme colors resolved by the caller
export interface PairColors {
  font: string;
  grid: string;
  pass: string;
  fail: string;
  limit: string;
  nominal: string;
  tooltipBg: string;
  tooltipFont: string;
}

// one cell's trials: the output against the input, with passes and failures told apart by color and marker, a
// metric's limits as dashed lines, and the nominal trial as a star. a requirement's two outcomes are two rows. each
// point carries its trial's name
export function pairFigure(points: PairPoints, colors: PairColors): { traces: object[]; layout: object } {
  const { input, output } = points;
  const isRequirement = output.kind === "requirement";
  const upward = (v: number): number | string => (isRequirement ? (v === 1 ? "passed" : "failed") : v);
  const y = points.y.map(upward);
  const values = [
    `${escapeHtml(input.label)}: %{x:.6g}`,
    isRequirement ? "%{y}" : `${escapeHtml(output.label)}: %{y:.6g}`,
  ];
  const hover = ["%{customdata}", ...values].join("<br>");

  const trace = (name: string, color: string, symbol: string, keep: (i: number) => boolean) => {
    const at = points.x.map((_, i) => i).filter(keep);
    return {
      name,
      type: "scatter",
      mode: "markers",
      x: at.map((i) => points.x[i]),
      y: at.map((i) => y[i]),
      customdata: at.map((i) => points.trials[i]),
      marker: { color, symbol, size: 8 },
      hovertemplate: `${hover}<extra></extra>`,
    };
  };

  const passed = points.passed;
  const traces = passed
    ? [
        trace("passed", colors.pass, "circle", (i) => passed[i] === true),
        trace("failed", colors.fail, "x", (i) => passed[i] === false),
      ]
    : [trace("trials", colors.pass, "circle", () => true)];

  const nominal = points.nominal;
  const star = nominal
    ? [
        {
          name: "nominal",
          type: "scatter",
          mode: "markers",
          x: [nominal.x],
          y: [upward(nominal.y)],
          customdata: [nominal.trial],
          marker: { color: colors.nominal, symbol: "star", size: 14 },
          hovertemplate: `${["%{customdata} (nominal, not counted)", ...values].join("<br>")}<extra></extra>`,
        },
      ]
    : [];

  const limits = isRequirement ? [] : [output.lower, output.upper].filter((v): v is number => v !== null);
  const layout = {
    autosize: true,
    margin: { l: 90, r: 20, t: 30, b: 60 },
    paper_bgcolor: "rgba(0,0,0,0)",
    plot_bgcolor: "rgba(0,0,0,0)",
    font: { color: colors.font, family: "monospace", size: 14 },
    xaxis: { gridcolor: colors.grid, zeroline: false, title: { text: escapeHtml(input.label) } },
    yaxis: {
      gridcolor: colors.grid,
      zeroline: false,
      title: { text: escapeHtml(output.label) },
      ...(isRequirement ? { type: "category", categoryorder: "array", categoryarray: ["failed", "passed"] } : {}),
    },
    shapes: limits.map((value) => ({
      type: "line",
      xref: "paper",
      x0: 0,
      x1: 1,
      y0: value,
      y1: value,
      line: { color: colors.limit, width: 1.5, dash: "dash" },
    })),
    showlegend: passed !== null || nominal !== null,
    legend: { orientation: "h", y: 1.12, x: 0 },
    hovermode: "closest",
    hoverlabel: {
      bgcolor: colors.tooltipBg,
      font: { color: colors.tooltipFont, family: "monospace", size: 14 },
      align: "left",
    },
  };
  return { traces: [...traces, ...star], layout };
}
