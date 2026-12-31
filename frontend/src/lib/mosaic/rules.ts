// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// the Mosaic's rules of thumb: a formula for how the inputs work together on an outcome, and where trials pass

import type { CorrelationColumn, InputEffect, PassRule, Rule, RuleReport } from "../../models";
import { headingText, nominalStar } from "./correlations";
import { escapeHtml } from "../shared/html";
import { formatNumber } from "../shared/metrics/format";

export const RULE_HELP = {
  formula: "An estimate fitted to this job's trials, keeping only the inputs that clearly improve it. Trust it only for input values like those the trials drew.",
  explained: "100% would predict every trial exactly, and 0% is no better than always guessing the average. Each trial is predicted with the formula refitted without it, so expect about this on a new one.",
  pass: "The input values for which the formula predicts a pass. For a fair count, each trial is judged with the formula refitted without it.",
  soFar: "How much of the differences between trials this term and those above it account for together. It is measured on the trials used to fit, so it reads a little high.",
  range: "The input's values at its 10th and 90th percentiles, which the effect is measured between.",
  effect: "How much the estimate changes as this input goes from low to high (its 10th to 90th percentile), with the others at their averages.",
  matches: "How far the input in the first row would have to move to change the estimate by as much. Use it to trade one input for the other.",
};

const STORAGE_KEY = "mojo:rule-output";

export function loadRuleOutput(): string | null {
  try {
    return localStorage.getItem(STORAGE_KEY);
  } catch {
    return null;
  }
}

export function saveRuleOutput(key: string): string {
  try {
    localStorage.setItem(STORAGE_KEY, key);
  } catch {
    // the page still shows it
  }
  return key;
}

// the outcomes a rule is offered for: each metric, and each requirement that has no metric of its own, whose rule
// already says where it passes
export function ruleOutputs(outputs: CorrelationColumn[]): CorrelationColumn[] {
  const measured = new Set(outputs.filter((o) => o.kind === "metric").map((o) => o.name));
  return outputs.filter((o) => o.kind === "metric" || !measured.has(o.name));
}

export function formulaText(report: RuleReport): string {
  if (!report.rule) return "";
  const name = report.output.kind === "requirement" ? "score" : report.output.name;
  return `${name} ≈ ${report.rule.equation}`;
}

export const percentText = (share: number): string => `${(share * 100).toFixed(1)}%`;

export function passText(rule: PassRule): string {
  return `Gets pass or fail right for ${rule.right} of ${rule.trials} trials. Always guessing the more common result would get ${rule.guessing}.`;
}

// said when what one input does depends on another
export function togetherText(rule: Rule): string {
  if (rule.scaling) {
    return rule.effects.length > 1 ? "The inputs multiply, so what each one does scales with the others." : "";
  }
  return rule.interactions
    .map(([a, b]) => (a === b ? "" : `${a} and ${b} work together: what one does depends on the other.`))
    .filter(Boolean)
    .join(" ");
}

const signed = (value: number): string => `${value >= 0 ? "+" : ""}${formatNumber(Number(value.toPrecision(3)))}`;

export const effectText = (effect: InputEffect): string => signed(effect.effect);

export const rangeText = (effect: InputEffect): string =>
  `${formatNumber(Number(effect.low.toPrecision(3)))} to ${formatNumber(Number(effect.high.toPrecision(3)))}`;

export const matchesText = (effect: InputEffect, leading: string): string =>
  effect.matches === null ? "-" : `${signed(effect.matches)} ${leading}`;

// theme colors resolved by the caller
export interface RuleColors {
  font: string;
  grid: string;
  pass: string;
  fail: string;
  limit: string;
  line: string;
  nominal: string;
  tooltipBg: string;
  tooltipFont: string;
}

// what was measured against what the formula says: along the diagonal where it is right, with a metric's limits. a
// pass or fail is plotted as its verdict against the score, with the score that divides them. each point carries its
// trial's name
export function ruleFigure(report: RuleReport, colors: RuleColors): { traces: object[]; layout: object } | null {
  const rule = report.rule;
  if (!rule) return null;
  const { output, nominal, passed } = report;
  const isRequirement = output.kind === "requirement";
  const upward = (v: number): number | string => (isRequirement ? (v >= 0.5 ? "passed" : "failed") : v);
  const across = isRequirement ? "score" : `${output.label} by the formula`;
  const up = isRequirement ? headingText(output) : `${output.label} measured`;
  const values = [`${escapeHtml(across)}: %{x:.6g}`, isRequirement ? "%{y}" : `measured: %{y:.6g}`];
  const hover = ["%{customdata}", ...values].join("<br>");

  const trace = (name: string, color: string, symbol: string, keep: (i: number) => boolean) => {
    const at = rule.predicted.map((_, i) => i).filter(keep);
    return {
      name,
      type: "scatter",
      mode: "markers",
      x: at.map((i) => rule.predicted[i]),
      y: at.map((i) => upward(rule.measured[i] as number)),
      customdata: at.map((i) => report.trials[i]),
      marker: { color, symbol, size: 8 },
      hovertemplate: `${hover}<extra></extra>`,
    };
  };

  const traces: object[] = passed
    ? [
        trace("passed", colors.pass, "circle", (i) => passed[i] === true),
        trace("failed", colors.fail, "x", (i) => passed[i] === false),
      ]
    : [trace("trials", colors.pass, "circle", () => true)];

  if (!isRequirement) {
    const every = [...rule.predicted, ...rule.measured];
    const ends = [Math.min(...every), Math.max(...every)];
    traces.push({
      name: "formula is exact",
      type: "scatter",
      mode: "lines",
      x: ends,
      y: ends,
      line: { color: colors.line, width: 1, dash: "dot" },
      hoverinfo: "skip",
    });
  }
  if (nominal) {
    traces.push({
      name: "nominal",
      type: "scatter",
      mode: "markers",
      x: [nominal.x],
      y: [upward(nominal.y)],
      customdata: [nominal.trial],
      ...nominalStar(colors.nominal),
      hovertemplate: `${["%{customdata} (nominal, not counted)", ...values].join("<br>")}<extra></extra>`,
    });
  }

  const upright = (value: number) => ({
    type: "line",
    yref: "paper",
    y0: 0,
    y1: 1,
    x0: value,
    x1: value,
    line: { color: colors.limit, width: 1.5, dash: "dash" },
  });
  const level = (value: number) => ({
    type: "line",
    xref: "paper",
    x0: 0,
    x1: 1,
    y0: value,
    y1: value,
    line: { color: colors.limit, width: 1.5, dash: "dash" },
  });
  const threshold = rule.pass_rule?.threshold ?? null;
  const limits = [output.lower, output.upper].filter((v): v is number => v !== null);
  const shapes = isRequirement
    ? threshold === null
      ? []
      : [upright(threshold)]
    : // a limit on the metric, and the same value of the formula
      limits.flatMap((v) => [level(v), upright(v)]);

  const axis = (title: string) => ({ gridcolor: colors.grid, zeroline: false, title: { text: escapeHtml(title) } });
  const layout = {
    autosize: true,
    margin: { l: 90, r: 20, t: 40, b: 60 },
    paper_bgcolor: "rgba(0,0,0,0)",
    plot_bgcolor: "rgba(0,0,0,0)",
    font: { color: colors.font, family: "monospace", size: 14 },
    xaxis: axis(across),
    yaxis: { ...axis(up), ...(isRequirement ? { type: "category", categoryorder: "array", categoryarray: ["failed", "passed"] } : {}) },
    shapes,
    showlegend: true,
    legend: { orientation: "h", y: 1.12, x: 0 },
    hovermode: "closest",
    hoverlabel: {
      bgcolor: colors.tooltipBg,
      font: { color: colors.tooltipFont, family: "monospace", size: 14 },
      align: "left",
    },
  };
  return { traces, layout };
}
