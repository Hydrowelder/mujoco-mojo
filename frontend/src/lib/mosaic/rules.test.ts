// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// @vitest-environment happy-dom
import { afterEach, describe, expect, it } from "vitest";

import type { CorrelationColumn, InputEffect, Rule, RuleReport } from "../../models";
import {
  effectText,
  formulaText,
  loadRuleOutput,
  matchesText,
  passText,
  rangeText,
  ruleFigure,
  ruleOutputs,
  saveRuleOutput,
  togetherText,
  type RuleColors,
} from "./rules";

const column = (kind: CorrelationColumn["kind"], name: string, over: Partial<CorrelationColumn> = {}): CorrelationColumn => ({
  key: `${kind}:${name}`,
  kind,
  name,
  label: name,
  unit: null,
  lower: null,
  upper: null,
  ...over,
});

const effect: InputEffect = { input: "b", low: 0.8767, high: 1.1234, effect: -0.14391, matches: -0.1706 };

const rule: Rule = {
  equation: "1 + 2·a",
  tex: ["\\text{speed} \\approx 1", "{} + 2 \\cdot \\text{a}"],
  method: ["Add one term at a time."],
  scaling: false,
  explained: 0.99,
  steps: [],
  effects: [effect],
  interactions: [],
  pass_rule: { condition: "a ≥ 0.5", tex: ["\\text{a} \\ge 0.5"], right: 94, trials: 96, guessing: 81, threshold: null },
  measured: [1, 2, 3],
  predicted: [1.1, 1.9, 3.2],
  nominal_predicted: 2,
};

const report: RuleReport = {
  output: column("metric", "speed", { lower: 2 }),
  reason: "",
  rule,
  trials: ["trial_01", "trial_02", "trial_03"],
  passed: [false, true, true],
  nominal: { trial: "trial_00", x: 2, y: 2.1, passed: true },
};

const colors: RuleColors = {
  font: "#111111",
  grid: "#222222",
  pass: "#333333",
  fail: "#444444",
  limit: "#555555",
  line: "#666666",
  nominal: "#999999",
  tooltipBg: "#777777",
  tooltipFont: "#888888",
};

type Trace = { name: string; x: number[]; y: unknown[] };
type Shape = { x0: number; y0: number; yref?: string };

afterEach(() => localStorage.clear());

describe("the outcome a rule is shown for", () => {
  it("is remembered", () => {
    expect(loadRuleOutput()).toBeNull();
    saveRuleOutput("metric:speed");
    expect(loadRuleOutput()).toBe("metric:speed");
  });

  it("is a metric, or a requirement without a metric of its own", () => {
    const outputs = [column("metric", "speed"), column("requirement", "speed"), column("requirement", "upright")];

    expect(ruleOutputs(outputs).map((o) => o.key)).toEqual(["metric:speed", "requirement:upright"]);
  });
});

describe("a rule in words", () => {
  it("gives the formula by the outcome's name, or as a score for a pass or fail", () => {
    expect(formulaText(report)).toBe("speed ≈ 1 + 2·a");
    expect(formulaText({ ...report, output: column("requirement", "upright") })).toBe("score ≈ 1 + 2·a");
    expect(formulaText({ ...report, rule: null })).toBe("");
  });

  it("counts what the pass rule gets right against guessing", () => {
    expect(passText(rule.pass_rule!)).toBe(
      "Gets pass or fail right for 94 of 96 trials. Always guessing the more common result would get 81.",
    );
  });

  it("writes an input's range, effect, and what it trades for", () => {
    expect(rangeText(effect)).toBe("0.877 to 1.12");
    expect(effectText(effect)).toBe("-0.144");
    expect(matchesText(effect, "a")).toBe("-0.171 a");
    expect(matchesText({ ...effect, matches: null }, "a")).toBe("-");
  });

  it("says when inputs work together", () => {
    expect(togetherText(rule)).toBe("");
    expect(togetherText({ ...rule, interactions: [["a", "b"]] })).toContain("a and b work together");
    expect(togetherText({ ...rule, scaling: true, effects: [effect, effect] })).toContain("multiply");
    expect(togetherText({ ...rule, scaling: true })).toBe("");
  });
});

describe("a rule's plot", () => {
  it("sets what was measured against what the formula says, with the diagonal and the limit both ways", () => {
    const figure = ruleFigure(report, colors)!;
    const traces = figure.traces as Trace[];

    expect(traces.map((t) => t.name)).toEqual(["passed", "failed", "formula is exact", "nominal"]);
    expect([traces[0]!.x, traces[0]!.y]).toEqual([
      [1.9, 3.2],
      [2, 3],
    ]);
    const { shapes } = figure.layout as { shapes: Shape[] };
    expect(shapes.map((s) => [s.x0, s.y0])).toEqual([
      [0, 2],
      [2, 0],
    ]);
  });

  it("sets a pass or fail against its score, with the score that divides them", () => {
    const passing: RuleReport = {
      ...report,
      output: column("requirement", "upright"),
      rule: { ...rule, measured: [0, 1, 1], pass_rule: { ...rule.pass_rule!, threshold: 0.4 } },
      nominal: null,
    };

    const figure = ruleFigure(passing, colors)!;

    expect((figure.traces as Trace[]).map((t) => t.y)).toEqual([["passed", "passed"], ["failed"]]);
    const { shapes } = figure.layout as { shapes: Shape[] };
    expect(shapes.map((s) => s.x0)).toEqual([0.4]);
  });

  it("is nothing without a rule", () => {
    expect(ruleFigure({ ...report, rule: null }, colors)).toBeNull();
  });
});
