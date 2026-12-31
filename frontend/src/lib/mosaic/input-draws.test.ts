// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// @vitest-environment happy-dom
import { beforeEach, describe, expect, it } from "vitest";

import type { DistEntry, InputDraw, InputDraws } from "../../models";
import {
  barAt,
  barLimits,
  BY_VALUE,
  chartClicked,
  clickedLimits,
  inputBars,
  inputRows,
  loadInputPick,
  NO_LIMITS,
  saveInputPick,
  statText,
  tilesView,
  zoomAfter,
  zoomedView,
  type Zoom,
} from "./input-draws";
import { inputFigure, type InputColors } from "./input-figure";
import { defaultView, type GridView, type Outcome } from "./trial-grid";

const COLORS: InputColors = {
  bg: "#010101",
  text: "#020202",
  curve: "#030303",
  cdf: "#040404",
  fill: "#05050512",
  sampled: "#060606",
  nominal: "#070707",
  grid: "#080808",
  picked: "#090909",
  tooltipBg: "#101010",
  tooltipFont: "#111111",
};

const entry = (over: Partial<DistEntry> = {}): DistEntry => ({
  name: "mass",
  dist_type: "normal",
  category: "body",
  units: "kg",
  nominal: 5,
  nominal_label: null,
  sampled_value: null,
  sampled_values: null,
  sampled_labels: null,
  sampled_permutations: null,
  z_score: null,
  percentile: null,
  is_discrete: false,
  chart_type: "continuous",
  pdf_x: [0, 5, 10],
  pdf_y: [0, 0.2, 0],
  cdf_x: [0, 5, 10],
  cdf_y: [0, 0.5, 1],
  cat_labels: [],
  cat_probs: [],
  params: { mu: 5 },
  ...over,
});

const draw = (trial: number, value: number | string, over: Partial<InputDraw> = {}): InputDraw => ({
  trial: `trial_${trial}`,
  value,
  z_score: null,
  percentile: null,
  nominal: false,
  ...over,
});

const found = (values: (number | string)[], over: Partial<DistEntry> = {}): InputDraws => ({
  column: { key: "input:mass", kind: "input", name: "mass", label: "mass (kg)", unit: "kg" } as InputDraws["column"],
  distribution: entry(over),
  // trial 0 is the nominal one
  draws: [draw(0, 5, { nominal: true }), ...values.map((value, i) => draw(i + 1, value))],
});

const spread = [1.23456789, 2.5, 2.50000001, 3.75, 4.1, 5.9, 6.2, 8.87654321];
const continuous = found(spread);
const discrete = found([1, 1, 2, 4], { chart_type: "discrete", is_discrete: true, pdf_x: [1, 2, 4] });
const categorical = found(["steel", "steel", "wood"], {
  chart_type: "categorical",
  is_discrete: true,
  nominal: null,
  nominal_label: "steel",
  cat_labels: ["steel", "glass"],
  cat_probs: [0.5, 0.5],
});

const succeeded = (): Outcome => "success";
const listed = ["trial_0", ...spread.map((_, i) => `trial_${i + 1}`), "trial_99"];
const rows = (change: Partial<GridView> = {}, of = continuous, outcomeOf: (trial: string) => Outcome = succeeded) =>
  inputRows(listed, of, { ...defaultView(), ...change }, outcomeOf).map((row) => row.trial);

describe("the histogram of what was drawn", () => {
  it("leaves out the nominal trial and has the area of a density", () => {
    const bars = inputBars(continuous);
    expect(bars.reduce((sum, bar) => sum + bar.count, 0)).toBe(spread.length);
    expect(bars.reduce((sum, bar) => sum + bar.height * bar.width, 0)).toBeCloseTo(1);
  });

  it("gives a discrete input's integers their shares", () => {
    expect(inputBars(discrete).map((bar) => [bar.x, bar.count, bar.height])).toEqual([
      [1, 2, 0.5],
      [2, 1, 0.25],
      [4, 1, 0.25],
    ]);
  });

  it("gives every choice a bar, and a value outside the choices one of its own", () => {
    expect(inputBars(categorical).map((bar) => [bar.x, bar.count])).toEqual([
      ["steel", 2],
      ["glass", 0],
      ["wood", 1],
    ]);
  });

  it("is empty when no trial but the nominal one drew", () => {
    expect(inputBars(found([]))).toEqual([]);
    expect(inputFigure(found([]), defaultView(), COLORS)).toBeNull();
  });
});

describe("a click on a bar", () => {
  it("finds the bar under it", () => {
    expect(barAt(inputBars(discrete), 2.3)?.x).toBe(2);
    expect(barAt(inputBars(discrete), 3)).toBeUndefined();
    expect(barAt(inputBars(categorical), "wood")?.count).toBe(1);
    expect(barAt(inputBars(categorical), null)).toBeUndefined();
  });

  it("limits the table to exactly the trials in the bar", () => {
    for (const of of [continuous, discrete]) {
      for (const bar of inputBars(of).filter((bar) => bar.count > 0)) {
        const shown = rows({ ...barLimits(bar)! }, of).filter((trial) => trial !== "trial_0");
        expect(shown.length, `bar at ${bar.x}`).toBe(bar.count);
      }
    }
  });

  it("writes limits without every digit of a draw", () => {
    const bars = inputBars(continuous);
    expect(barLimits(bars[0]!)!.min).toBe("1.23");
    expect(barLimits(bars.at(-1)!)!.max).toBe("8.88");
  });

  it("lets the limits go when the same bar is clicked again", () => {
    const bar = inputBars(categorical)[0]!;
    const limits = clickedLimits(defaultView(), bar);
    expect(limits).toEqual({ ...NO_LIMITS, choice: "steel" });
    expect(clickedLimits({ ...defaultView(), ...limits }, bar)).toEqual(NO_LIMITS);
  });
});

describe("the table of draws", () => {
  it("lists the trials that drew the input, by number either way", () => {
    expect(rows()).toEqual(listed.slice(0, -1));
    expect(rows({ descending: true })).toEqual(listed.slice(0, -1).reverse());
  });

  it("orders by the value drawn", () => {
    expect(rows({ sort: BY_VALUE }).slice(0, 2)).toEqual(["trial_1", "trial_2"]);
    expect(rows({ sort: BY_VALUE, descending: true })[0]).toBe("trial_8");
  });

  it("limits the value however it is ordered", () => {
    expect(rows({ min: "6" })).toEqual(["trial_7", "trial_8"]);
    expect(rows({ min: "6", sort: BY_VALUE, descending: true })).toEqual(["trial_8", "trial_7"]);
  });

  it("narrows by name, outcome and choice", () => {
    expect(rows({ search: "_3" })).toEqual(["trial_3"]);
    const failed = (trial: string): Outcome => (trial === "trial_2" ? "failure" : "success");
    expect(rows({ outcomes: ["failure"] }, continuous, failed)).toEqual(["trial_2"]);
    expect(rows({ choice: "wood" }, categorical)).toEqual(["trial_3"]);
  });

  it("hands its filter to the tiles sorted by the input", () => {
    const view = { ...defaultView(), min: "2", failed: "requirement:x" };
    expect(tilesView(view, "input:mass")).toEqual({ ...view, sort: "input:mass", failed: "" });
  });

  it("says how far out a draw is", () => {
    expect(statText(draw(1, 1, { z_score: 1.234, percentile: 89 }))).toBe("+1.23σ");
    expect(statText(draw(1, 1, { z_score: -2 }))).toBe("-2.00σ");
    expect(statText(draw(1, 1, { percentile: 12.34 }))).toBe("P12.3");
    expect(statText(draw(1, "wood"))).toBe("-");
  });
});

describe("the chart", () => {
  const figure = (of: InputDraws, change: Partial<GridView> = {}) =>
    inputFigure(of, { ...defaultView(), ...change }, COLORS) as unknown as { traces: any[]; layout: any };

  it("draws the histogram under the distribution", () => {
    const { traces, layout } = figure(continuous);
    expect(traces.map((trace) => trace.name)).toEqual(["drawn", "PDF", "CDF", "nominal"]);
    expect(layout.shapes).toHaveLength(1);
    expect(layout.xaxis.title.text).toBe("mass (kg)");
  });

  it("draws the histogram on the distribution's own axis, so the two compare", () => {
    for (const of of [continuous, discrete, categorical]) {
      const { traces, layout } = figure(of);
      expect(traces[0].yaxis).toBeUndefined();
      expect(layout.yaxis3).toBeUndefined();
    }
  });

  it("shades the limits, out to the draws on an open side", () => {
    const shade = figure(continuous, { min: "3" }).layout.shapes.at(-1);
    expect(shade).toMatchObject({ type: "rect", x0: 3, x1: 8.87654321, fillcolor: COLORS.picked });
  });

  it("marks a discrete input's probabilities with points", () => {
    expect(figure(discrete).traces[1]).toMatchObject({ name: "PMF", mode: "markers" });
  });

  it("sets a categorical input's shares beside its probabilities, the choice picked out", () => {
    const { traces, layout } = figure(categorical, { choice: "wood" });
    expect(traces.map((trace) => trace.name)).toEqual(["drawn", "probability"]);
    expect(traces[0].marker.opacity).toEqual([0.25, 0.25, 0.9]);
    expect(layout.barmode).toBe("group");
    expect(layout.annotations[0]).toMatchObject({ x: "steel", text: "nominal" });
  });

  it("zooms only a number's axis", () => {
    expect(figure(continuous).layout.xaxis.fixedrange).toBeUndefined();
    expect(figure(categorical).layout.xaxis.fixedrange).toBe(true);
  });

  it("keeps its zoom through a redraw until the zoom is dropped", () => {
    const revision = (resets: number) =>
      (inputFigure(continuous, defaultView(), COLORS, resets)!.layout as { uirevision: string }).uirevision;
    expect(revision(0)).toBe(figure(continuous, { min: "3" }).layout.uirevision);
    expect(revision(1)).not.toBe(revision(0));
  });
});

describe("the zoom", () => {
  it("follows what plotly says of the value axis", () => {
    expect(zoomAfter(null, { "xaxis.range[0]": 2, "xaxis.range[1]": 4 })).toEqual([2, 4]);
    expect(zoomAfter(null, { "xaxis.range": [4, 2] })).toEqual([2, 4]);
    expect(zoomAfter([2, 4], { "xaxis.autorange": true })).toBeNull();
  });

  it("stays through an event that says nothing of the value axis", () => {
    expect(zoomAfter([2, 4], { autosize: true })).toEqual([2, 4]);
    expect(zoomAfter([2, 4], { "yaxis.range[0]": 0, "yaxis.range[1]": 1 })).toEqual([2, 4]);
  });

  const zoomed = (zoom: Zoom, view = defaultView()) =>
    inputRows(listed, continuous, view, succeeded, zoom).map((row) => row.trial);

  it("lists only the draws in view, along with the view's own filter", () => {
    // the nominal trial drew 5
    expect(zoomed([4, 6])).toEqual(["trial_0", "trial_5", "trial_6"]);
    expect(zoomed([4, 6], { ...defaultView(), min: "5.5" })).toEqual(["trial_6"]);
    expect(zoomed([100, 200])).toEqual([]);
  });

  it("is handed to the tiles as limits that show the same trials", () => {
    for (const zoom of [[2, 4], [0, 100], [2.500000005, 5.95], [100, 200]] as Zoom[]) {
      const view = zoomedView(defaultView(), continuous, zoom);
      expect(rows({ min: view.min, max: view.max }), `zoom ${zoom.join(" to ")}`).toEqual(zoomed(zoom));
    }
  });

  it("keeps a limit typed inside it", () => {
    expect(zoomedView({ ...defaultView(), min: "3", max: "50" }, continuous, [2, 6])).toMatchObject({
      min: "3",
      max: "5.9",
    });
  });

  it("leaves the view alone when there is none", () => {
    const view = { ...defaultView(), min: "3" };
    expect(zoomedView(view, continuous, null)).toBe(view);
  });
});

describe("a click on the chart's bar", () => {
  const [first, second] = inputBars(categorical);

  it("is undone by the second click of a double-click", () => {
    const held = { ...defaultView(), choice: "wood" };
    const once = chartClicked(held, first!, null, 1000);
    expect(once.limits.choice).toBe("steel");
    const twice = chartClicked({ ...held, ...once.limits }, second!, once.click, 1200);
    expect(twice).toEqual({ limits: { min: "", max: "", choice: "wood" }, click: null });
  });

  it("counts on its own once the double-click's time has passed", () => {
    const once = chartClicked(defaultView(), first!, null, 1000);
    expect(chartClicked({ ...defaultView(), ...once.limits }, first!, once.click, 1400).limits).toEqual(NO_LIMITS);
  });
});

describe("the input picked", () => {
  beforeEach(() => localStorage.clear());

  it("is remembered", () => {
    expect(loadInputPick()).toBeNull();
    saveInputPick("input:mass");
    expect(loadInputPick()).toBe("input:mass");
  });
});
