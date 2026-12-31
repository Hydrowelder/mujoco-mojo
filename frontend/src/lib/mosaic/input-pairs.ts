// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// the Mosaic's input pairs: which inputs together explain most of a metric, and the map of how two of them trade off

import type { Contour, CorrelationColumn, GroupRanking, RankedGroup, TradeOff, UnitConversion } from "../../models";
import { nominalStar } from "./correlations";
import { escapeHtml } from "../shared/html";
import { evalMathExpr } from "../shared/math-expr";
import { formatNumber } from "../shared/metrics/format";

export const PAIR_HELP = {
  size: "How many inputs are taken together. Bigger groups take longer to search and need more trials.",
  together: "The share of the metric's variation they explain. Each color is what the input of that color adds, and the empty rest is unexplained. Trust a group only if it's well ahead.",
  alone: "What the first input explains by itself. A big gap from the pair means you need both.",
  smaller: "What the group explains without its last input. A big gap means you need them all.",
  lines: "Each point on a line is a mix of the two inputs that gives that value. Trust it only where there are trials.",
  surface: "How much of the metric's variation the surface explains. If it's low, don't rely on the lines.",
  equation: "`x` is the input across, `y` the input up, and `z` the metric.",
};

// as in input_groups.py
export const MAX_GROUP_SIZE = 6;

export interface PairsChoice {
  // column key of the metric the groups are ranked for
  metric: string | null;
  // column keys of the two inputs whose map is open
  inputs: [string, string] | null;
  // the value to draw a line at for each metric, by name, in the unit it was recorded in
  targets: Record<string, number>;
  // how many inputs a group has
  size: number;
}

const STORAGE_KEY = "mojo:input-pairs";

const isSize = (size: unknown): size is number =>
  Number.isInteger(size) && (size as number) >= 2 && (size as number) <= MAX_GROUP_SIZE;

export function loadPairsChoice(): PairsChoice {
  const none: PairsChoice = { metric: null, inputs: null, targets: {}, size: 2 };
  try {
    const saved = JSON.parse(localStorage.getItem(STORAGE_KEY) ?? "null") as Partial<PairsChoice> | null;
    if (!saved || typeof saved !== "object") return none;
    const inputs = saved.inputs;
    return {
      metric: typeof saved.metric === "string" ? saved.metric : null,
      inputs: Array.isArray(inputs) && inputs.length === 2 && inputs.every((k) => typeof k === "string") ? inputs : null,
      targets: Object.fromEntries(
        Object.entries(saved.targets ?? {}).filter((e): e is [string, number] => Number.isFinite(e[1])),
      ),
      size: isSize(saved.size) ? saved.size : 2,
    };
  } catch {
    return none;
  }
}

export function savePairsChoice(choice: PairsChoice): PairsChoice {
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(choice));
  } catch {
    // the choice still holds for this page
  }
  return choice;
}

export function withTarget(choice: PairsChoice, metric: string, target: number | null): PairsChoice {
  const targets = { ...choice.targets };
  if (target === null) delete targets[metric];
  else targets[metric] = target;
  return savePairsChoice({ ...choice, targets });
}

const percent = (share: number): string => `${(Math.min(Math.max(share, 0), 1) * 100).toFixed(1)}%`;

// a color for each input of a group, in order: for its name, and for what it adds to the bar
export const SHARE_COLORS = [
  { bar: "bg-accent-500", text: "text-accent-600 dark:text-accent-400" },
  { bar: "bg-secondary-500", text: "text-secondary-600 dark:text-secondary-400" },
  { bar: "bg-share-3", text: "text-share-ink-3" },
  { bar: "bg-share-4", text: "text-share-ink-4" },
  { bar: "bg-share-5", text: "text-share-ink-5" },
  { bar: "bg-share-6", text: "text-share-ink-6" },
];

const ORDINALS = ["first", "second", "third", "fourth", "fifth", "sixth"];

export const shareLegend = (size: number): { color: string; label: string }[] =>
  SHARE_COLORS.slice(0, size).map((color, i) => ({
    color: color.bar,
    label: i === 0 ? "First input by itself" : `Added by the ${ORDINALS[i]}`,
  }));

export const groupTotal = (group: RankedGroup): number => group.shares[group.shares.length - 1] ?? 0;

export const groupWithoutLast = (group: RankedGroup): number => group.shares[group.shares.length - 2] ?? 0;

// what each input of a group adds to the ones before it
const gains = (group: RankedGroup): number[] => group.shares.map((share, i) => share - (group.shares[i - 1] ?? 0));

// the parts of a group's bar, the last faded when it could be chance
export const groupBar = (group: RankedGroup): { color: string; width: string; faded: boolean }[] =>
  gains(group).map((gain, i) => ({
    color: SHARE_COLORS[i]?.bar ?? "",
    width: percent(gain),
    faded: !group.beyond_chance && i === group.shares.length - 1,
  }));

// the parts of a group's bar in words, for hovering over it
export function groupTitle(group: RankedGroup): string {
  const lines = gains(group).map((gain, i) => {
    const label = group.inputs[i]?.label ?? "";
    return `${i === 0 ? `${label} by itself` : `added by ${label}`}: ${percent(gain)}`;
  });
  lines.push(`unexplained: ${percent(1 - groupTotal(group))}`);
  if (!group.beyond_chance) lines.push(`what ${group.inputs[group.inputs.length - 1]?.label} adds could be chance`);
  return lines.join("\n");
}

// said when the leading group is little better than a smaller one within it, so the ranking is not read as coupling
export function loneGroupNote(groups: RankedGroup[]): string {
  const top = groups[0];
  if (!top || groupTotal(top) - groupWithoutLast(top) >= 0.05) return "";
  const size = top.shares.length;
  return size === 2
    ? "One input explains nearly as much as the leading pair, so pairing adds little here."
    : `Leaving an input out of the leading group costs little, so ${size} together add little over ${size - 1}.`;
}

// a row of the table: a ranked group, or one with inputs the search has yet to name
export interface GroupRow {
  key: string;
  inputs: CorrelationColumn[];
  waiting: number;
  // null for a row with nothing found yet
  group: RankedGroup | null;
}

// as many as the server ranks, so the table keeps its height while it waits
const WAITING_ROWS = 8;

const rowOf = (group: RankedGroup, size: number): GroupRow => ({
  key: group.inputs.map((column) => column.key).join(" "),
  inputs: group.inputs,
  waiting: size - group.inputs.length,
  group,
});

// the rows to show: the ranking's groups, or while it has none yet, the smaller groups in `start` with room for the
// inputs still to come
export function groupRows(ranking: GroupRanking | null, start: GroupRanking | null): GroupRow[] {
  if (!ranking) return [];
  if (ranking.groups.length > 0) return ranking.groups.map((group) => rowOf(group, ranking.size));
  if (!ranking.searching) return [];
  const smaller = start?.groups ?? [];
  if (smaller.length > 0) return smaller.map((group) => rowOf(group, ranking.size));
  return Array.from({ length: WAITING_ROWS }, (_, i) => ({
    key: `waiting ${i}`,
    inputs: [],
    waiting: ranking.size,
    group: null,
  }));
}

// the row whose map is open: the one picked, if the map is still of its first two inputs, else the first that has them
export function openRow(rows: GroupRow[], open: [string, string] | null, picked: string | null): string | null {
  if (!open) return null;
  const mapped = rows.filter(
    (row) => row.inputs.length >= 2 && row.inputs.slice(0, 2).every((column) => open.includes(column.key)),
  );
  return (mapped.find((row) => row.key === picked) ?? mapped[0])?.key ?? null;
}

export const searchPercent = (ranking: GroupRanking | null): number =>
  ranking && ranking.total > 0 ? Math.floor(Math.min(ranking.done / ranking.total, 1) * 100) : 0;

const groupsName = (size: number): string => (size === 2 ? "pairs" : `groups of ${size}`);

export function searchText(ranking: GroupRanking | null): string {
  if (!ranking?.searching) return "";
  const again = ranking.groups.length > 0 ? " again with newer trials" : "";
  return `Searching ${groupsName(ranking.size)}${again}: ${searchPercent(ranking)}% done.`;
}

// how much of what there is a finished ranking shows and tried
export function rankingNote(ranking: GroupRanking | null): string {
  if (!ranking || ranking.searching || ranking.groups.length === 0) return "";
  const count = (n: number) => n.toLocaleString("en-US");
  const name = groupsName(ranking.size);
  const shown = ranking.groups.length;
  return ranking.every
    ? `Showing ${shown} of ${count(ranking.possible)} ${name}.`
    : `Showing ${shown} of the ${count(ranking.searched)} ${name} tried, out of ${count(ranking.possible)}. They are grown from the best smaller groups, so one that only works as a whole can be missed.`;
}

// asks for a ranking again until its search is finished, handing on each answer for as long as it is still wanted
export async function followSearch(
  read: () => Promise<GroupRanking>,
  wanted: () => boolean,
  show: (ranking: GroupRanking) => void,
): Promise<void> {
  while (wanted()) {
    const ranking = await read();
    if (!wanted()) return;
    show(ranking);
    if (!ranking.searching) return;
  }
}

// the value typed into the line's box, in the recorded unit. null when empty, and undefined while not a number
export function typedTarget(text: string, to: UnitConversion | null): number | null | undefined {
  if (!text.trim()) return null;
  const value = evalMathExpr(text);
  if (value === null) return undefined;
  return to ? (value - to.offset) / to.scale : value;
}

export const shownTarget = (target: number, to: UnitConversion | null): number =>
  to ? target * to.scale + to.offset : target;

export function tradeOffQuery(
  metric: string,
  inputs: [string, string],
  target: number | undefined,
  unit: string | null,
): URLSearchParams {
  const query = new URLSearchParams({ first: inputs[0], second: inputs[1], output: metric });
  if (target !== undefined) query.set("target", String(target));
  if (unit) query.set("unit", unit);
  return query;
}

const contourName = (contour: Contour, unit: string | null): string =>
  `${contour.level} ${formatNumber(contour.value)}${unit ? ` ${unit}` : ""}`;

export const contourText = (contour: Contour, unit: string | null): string =>
  contour.x.length > 0
    ? contourName(contour, unit)
    : `${contourName(contour, unit)}: not reached among the trials`;

// theme colors resolved by the caller
export interface TradeOffColors {
  font: string;
  grid: string;
  limit: string;
  target: string;
  guide: string;
  nominal: string;
  // the ends of the scale the trials are colored by, from the metric's smallest to its largest
  low: string;
  high: string;
  tooltipBg: string;
  tooltipFont: string;
}

// the trials over the two inputs, colored by the metric, with failures marked and the nominal trial as a star, and
// the surface's lines over them. each point carries its trial's name
export function tradeOffFigure(found: TradeOff, colors: TradeOffColors): { traces: object[]; layout: object } {
  const { first, second, output } = found;
  const nominal = found.nominal;
  const range = { cmin: Math.min(...found.value), cmax: Math.max(...found.value) };
  const hover = [
    "%{customdata[0]}",
    `${escapeHtml(first.label)}: %{x:.6g}`,
    `${escapeHtml(second.label)}: %{y:.6g}`,
    `${escapeHtml(output.label)}: %{customdata[1]:.6g}`,
  ].join("<br>");

  const marker = (values: number[], symbol: string, size: number, scaled: boolean) => ({
    color: values,
    colorscale: [
      [0, colors.low],
      [1, colors.high],
    ],
    ...range,
    showscale: scaled,
    ...(scaled ? { colorbar: { title: { text: escapeHtml(output.label), side: "right" }, thickness: 14 } } : {}),
    symbol,
    size,
  });

  const trials = (name: string, symbol: string, keep: (i: number) => boolean, scaled: boolean) => {
    const at = found.x.map((_, i) => i).filter(keep);
    return {
      name,
      type: "scatter",
      mode: "markers",
      x: at.map((i) => found.x[i]),
      y: at.map((i) => found.y[i]),
      customdata: at.map((i) => [found.trials[i], found.value[i]]),
      marker: marker(at.map((i) => found.value[i] as number), symbol, 9, scaled),
      hovertemplate: `${hover}<extra></extra>`,
    };
  };

  const passed = found.passed;
  const points = passed
    ? [
        trials("passed", "circle", (i) => passed[i] === true, true),
        trials("failed", "x", (i) => passed[i] === false, false),
      ]
    : [trials("trials", "circle", () => true, true)];

  const star =
    nominal && found.nominal_value !== null
      ? [
          {
            name: "nominal",
            type: "scatter",
            mode: "markers",
            x: [nominal.x],
            y: [nominal.y],
            customdata: [[nominal.trial, found.nominal_value]],
            ...nominalStar(colors.nominal),
            hovertemplate: `${hover.replace("%{customdata[0]}", "%{customdata[0]} (nominal, not counted)")}<extra></extra>`,
          },
        ]
      : [];

  const looks: Record<string, { color: string; dash: string }> = {
    target: { color: colors.target, dash: "solid" },
    guide: { color: colors.guide, dash: "dot" },
  };
  const lines = (found.surface?.contours ?? []).flatMap((contour) => {
    const look = looks[contour.level] ?? { color: colors.limit, dash: "dash" };
    const name = contourName(contour, output.unit);
    return contour.x.map((x, piece) => ({
      name,
      legendgroup: name,
      showlegend: piece === 0,
      type: "scatter",
      mode: "lines",
      x,
      y: contour.y[piece],
      line: { color: look.color, dash: look.dash, width: 2.5 },
      hovertemplate: `${escapeHtml(name)}<extra></extra>`,
    }));
  });

  const axis = (label: string) => ({ gridcolor: colors.grid, zeroline: false, title: { text: escapeHtml(label) } });
  const layout = {
    autosize: true,
    margin: { l: 90, r: 20, t: 50, b: 60 },
    paper_bgcolor: "rgba(0,0,0,0)",
    plot_bgcolor: "rgba(0,0,0,0)",
    font: { color: colors.font, family: "monospace", size: 14 },
    xaxis: axis(first.label),
    yaxis: axis(second.label),
    showlegend: true,
    legend: { orientation: "h", y: 1.12, x: 0 },
    hovermode: "closest",
    hoverlabel: {
      bgcolor: colors.tooltipBg,
      font: { color: colors.tooltipFont, family: "monospace", size: 14 },
      align: "left",
    },
  };
  return { traces: [...points, ...lines, ...star], layout };
}
