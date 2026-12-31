// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// @vitest-environment happy-dom
import { afterEach, describe, expect, it } from "vitest";

import type { AnyEffect, Correlation, CorrelationColumn, CorrelationReport, PairPoints } from "../../models";
import {
  anyEffectGrid,
  anyEffectLook,
  cellLook,
  correlationGrid,
  formatR,
  hasPair,
  headingHeight,
  headingText,
  loadCategoryChoice,
  loadMatrixView,
  loadPairChoice,
  pairFigure,
  rankedInputs,
  saveCategoryChoice,
  savePairChoice,
  saveMatrixView,
  standsOut,
  type PairColors,
} from "./correlations";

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

const pair = (input: string, output: string, r: number): Correlation => ({
  input: `input:${input}`,
  output: `metric:${output}`,
  r,
  trials: 50,
  noise_floor: 0.28,
});

const report: CorrelationReport = {
  reason: "",
  note: "",
  inputs: [column("input", "weak"), column("input", "strong"), column("input", "other"), column("input", "none")],
  outputs: [column("metric", "a"), column("metric", "b")],
  pairs: [pair("weak", "a", 0.1), pair("weak", "b", 0.3), pair("strong", "a", -0.9), pair("other", "a", 0.2), pair("other", "b", 0.8)],
};

const names = (columns: CorrelationColumn[]) => columns.map((c) => c.name);

describe("the open pair", () => {
  const choice = { input: "input:strong", output: "metric:a" };

  afterEach(() => localStorage.clear());

  it("is remembered until it is closed", () => {
    expect(loadPairChoice()).toBeNull();
    savePairChoice(choice);
    expect(loadPairChoice()).toEqual(choice);
    savePairChoice(null);
    expect(loadPairChoice()).toBeNull();
  });

  it("is not read from storage that holds something else", () => {
    for (const stored of ["not json", "null", '{"input": "a"}', "[1]"]) {
      localStorage.setItem("mojo:correlation-pair", stored);
      expect(loadPairChoice()).toBeNull();
    }
  });

  it("is only reopened in a job that has it", () => {
    expect(hasPair(report, choice)).toBe(true);
    expect(hasPair(report, { ...choice, input: "input:none" })).toBe(false);
  });
});

describe("the input categories picked", () => {
  afterEach(() => localStorage.clear());

  it("are all of them until some are picked, and are remembered", () => {
    expect(loadCategoryChoice()).toBeNull();
    saveCategoryChoice(["body", "control"]);
    expect(loadCategoryChoice()).toEqual(["body", "control"]);
    saveCategoryChoice([]);
    expect(loadCategoryChoice()).toEqual([]);
    saveCategoryChoice(null);
    expect(loadCategoryChoice()).toBeNull();
  });

  it("are not read from storage that holds something else", () => {
    for (const stored of ["not json", "null", '{"body": true}', '"body"']) {
      localStorage.setItem("mojo:correlation-categories", stored);
      expect(loadCategoryChoice()).toBeNull();
    }
  });
});

describe("rankedInputs", () => {
  it("puts the strongest against any output first, whichever its sign", () => {
    expect(names(rankedInputs(report, null))).toEqual(["strong", "other", "weak", "none"]);
  });

  it("sorts by one output, with inputs that have nothing against it last", () => {
    expect(names(rankedInputs(report, "metric:b"))).toEqual(["other", "weak", "strong", "none"]);
  });
});

describe("column headings", () => {
  const metric = column("metric", "height", { label: "height (inch)" });
  const requirement = column("requirement", "lands");

  it("names a metric by its label and a requirement by what its column holds", () => {
    expect([headingText(metric), headingText(requirement)]).toEqual(["height (inch)", "passes lands"]);
  });

  it("makes the row tall enough for the longest, up to where a heading is cut short", () => {
    expect(headingHeight([requirement, metric])).toBe("calc((13ch + 1.25rem) * 0.7071 + 0.5rem)");
    expect(headingHeight([column("metric", "long", { label: "x".repeat(80) })])).toContain("(32ch ");
    expect(headingHeight([])).toContain("(0ch ");
  });
});

describe("cellLook", () => {
  const input = column("input", "mass");
  const output = column("metric", "height", { label: "height (inch)" });

  it("colors a rise cyan and a fall rose, deeper the stronger", () => {
    const rise = cellLook(pair("mass", "height", 0.8), input, output);
    expect(rise.text).toBe("+0.80");
    expect(rise.style).toContain("--color-correlation-up) 80%");
    expect(rise.classes).toBe("text-on-accent");

    const fall = cellLook(pair("mass", "height", -0.4), input, output);
    expect(fall.style).toContain("--color-correlation-down) 40%");
    expect(fall.classes).toBe("text-ink-strong");
  });

  it("leaves a correlation within chance gray and says so", () => {
    const look = cellLook(pair("mass", "height", 0.2), input, output);
    expect(look.style).toBe("");
    expect(look.title).toBe("height (inch) against mass: +0.20 over 50 trials, within what chance gives (±0.28)");
  });

  it("marks a pair with no correlation", () => {
    expect(cellLook(undefined, input, output).text).toBe("-");
  });

  it("counts a correlation at the floor as standing out", () => {
    expect(standsOut(pair("a", "b", -0.28))).toBe(true);
    expect(formatR(-0.5)).toBe("-0.50");
  });

});

describe("correlationGrid", () => {
  it("has a row for each input in order, with a cell under each output", () => {
    const grid = correlationGrid(report, "metric:b");
    expect(grid.map((row) => row.input.name)).toEqual(["other", "weak", "strong", "none"]);
    expect(grid[2]!.cells.map((cell) => [cell.output.name, cell.text, cell.found])).toEqual([
      ["a", "-0.90", true],
      ["b", "-", false],
    ]);
  });
});

const colors: PairColors = {
  font: "#111111",
  grid: "#222222",
  pass: "#0000ff",
  fail: "#ff0000",
  limit: "#ff00ff",
  nominal: "#000000",
  tooltipBg: "#333333",
  tooltipFont: "#eeeeee",
};

type Trace = { name: string; x: number[]; y: (number | string)[]; customdata: string[]; marker: { symbol: string } };
type Layout = { shapes: { y0: number }[]; showlegend: boolean; yaxis: { type?: string } };

const points: PairPoints = {
  input: column("input", "mass"),
  output: column("metric", "height", { upper: 12 }),
  trials: ["trial_01", "trial_02", "trial_03"],
  x: [1, 2, 3],
  y: [5, 15, 7],
  passed: [true, false, true],
  nominal: null,
};

describe("pairFigure", () => {
  it("tells passes from failures and draws the limits", () => {
    const figure = pairFigure(points, colors);
    const [passed, failed] = figure.traces as Trace[];
    expect([passed!.x, passed!.customdata]).toEqual([[1, 3], ["trial_01", "trial_03"]]);
    expect([failed!.y, failed!.marker.symbol]).toEqual([[15], "x"]);
    expect((figure.layout as Layout).shapes.map((s) => s.y0)).toEqual([12]);
  });

  it("draws a metric without a verdict as one series with no legend", () => {
    const figure = pairFigure({ ...points, output: column("metric", "height"), passed: null }, colors);
    expect((figure.traces as Trace[]).map((t) => t.name)).toEqual(["trials"]);
    expect((figure.layout as Layout).showlegend).toBe(false);
  });

  it("puts a requirement's outcomes on two rows", () => {
    const figure = pairFigure({ ...points, output: column("requirement", "upright"), y: [1, 0, 1] }, colors);
    expect((figure.traces as Trace[]).flatMap((t) => t.y)).toEqual(["passed", "passed", "failed"]);
    expect((figure.layout as Layout).yaxis.type).toBe("category");
  });

  it("draws the nominal trial as a star of its own, with a legend to name it", () => {
    const nominal = { trial: "trial_00", x: 0, y: 1, passed: true };
    const metric = pairFigure({ ...points, output: column("metric", "height"), passed: null, nominal }, colors);
    const [trials, star] = metric.traces as Trace[];
    expect(trials!.customdata).not.toContain("trial_00");
    expect([star!.name, star!.marker.symbol, star!.y, star!.customdata]).toEqual(["nominal", "star", [1], ["trial_00"]]);
    expect((metric.layout as Layout).showlegend).toBe(true);

    const requirement = pairFigure({ ...points, output: column("requirement", "upright"), y: [1, 0, 1], nominal }, colors);
    expect((requirement.traces as Trace[]).at(-1)!.y).toEqual(["passed"]);
  });

  it("writes a column name as text, not markup", () => {
    const figure = pairFigure({ ...points, input: column("input", "<b>") }, colors);
    expect(JSON.stringify(figure)).not.toContain("<b>");
  });
});

describe("the matrix of any effect", () => {
  const effect = (input: string, output: string, strength: number, standsOut: boolean): AnyEffect => ({
    input: `input:${input}`,
    output: `metric:${output}`,
    strength,
    p_value: standsOut ? 0.0001 : 0.4,
    trials: 50,
    stands_out: standsOut,
  });
  const input = column("input", "x");
  const output = column("metric", "y");

  afterEach(() => localStorage.clear());

  it("is the view only once it has been picked", () => {
    expect(loadMatrixView()).toBe("trend");
    saveMatrixView("any");
    expect(loadMatrixView()).toBe("any");
  });

  it("colors a cell deeper the stronger the effect, in a color without direction", () => {
    const strong = anyEffectLook(effect("x", "y", 0.64, true), input, output);

    expect(strong.text).toBe("0.64");
    expect(strong.style).toContain("--color-correlation-any) 80%");
    expect(strong.classes).toBe("text-on-accent");
    expect(strong.title).toContain("p < 0.001");
    expect(anyEffectLook(effect("x", "y", 0.09, true), input, output).classes).toBe("text-ink-strong");
  });

  it("leaves a cell gray when chance gives as much, and empty without enough trials", () => {
    const weak = anyEffectLook(effect("x", "y", 0.02, false), input, output);

    expect(weak.style).toBe("");
    expect(weak.title).toContain("within what chance gives (p = 0.400)");
    expect(anyEffectLook(undefined, input, output).text).toBe("-");
  });

  it("ranks the same rows by it", () => {
    const rows = anyEffectGrid(report, [effect("weak", "a", 0.5, true), effect("strong", "a", 0.1, true)], null);

    expect(rows.map((row) => row.input.name)).toEqual(["weak", "strong", "other", "none"]);
    expect(rows[0]!.cells.map((cell) => cell.found)).toEqual([true, false]);
  });
});
