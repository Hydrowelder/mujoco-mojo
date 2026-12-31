// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// @vitest-environment happy-dom
import { beforeEach, describe, expect, it } from "vitest";

import {
  directionOf,
  loadParetoChoice,
  pairedValues,
  paretoFigure,
  paretoFront,
  paretoSummary,
  saveParetoChoice,
} from "./pareto";
import type { ScoreColors } from "./score-history";

const COLORS: ScoreColors = {
  text: "#010101",
  grid: "#020202",
  point: "#030303",
  best: "#040404",
  average: "#080808",
  trend: "#090909",
  band: "#0a0a0a",
  bar: "#050505",
  tooltipBg: "#060606",
  tooltipFont: "#070707",
};

describe("the front", () => {
  // (x, y): both are better lower
  const points = [
    { x: 1, y: 5 },
    { x: 2, y: 3 },
    { x: 3, y: 4 },
    { x: 4, y: 1 },
    { x: 5, y: 2 },
  ];

  it("is the points nothing beats when lower is better on both", () => {
    expect(paretoFront(points, "minimize", "minimize")).toEqual([0, 1, 3]);
  });

  it("is the points nothing beats when higher is better on both", () => {
    expect(paretoFront(points, "maximize", "maximize")).toEqual([0, 2, 4]);
  });

  it("follows each axis its own way", () => {
    // lower x and higher y: (1, 5) beats every point
    expect(paretoFront(points, "minimize", "maximize")).toEqual([0]);
  });

  it("keeps points that repeat one on the front, and drops one that only ties on a single axis", () => {
    const tied = [
      { x: 1, y: 1 },
      { x: 1, y: 1 },
      { x: 1, y: 2 },
      { x: 2, y: 1 },
    ];

    expect(paretoFront(tied, "minimize", "minimize")).toEqual([0, 1]);
  });

  it("is empty for no points", () => {
    expect(paretoFront([], "minimize", "minimize")).toEqual([]);
  });
});

describe("the direction of a column", () => {
  const none = { x: null, y: null, directions: {} };

  it("is the one picked, else the one the column declared, else lower", () => {
    expect(directionOf("metric:a", "maximize", { ...none, directions: { "metric:a": "minimize" } })).toBe("minimize");
    expect(directionOf("metric:a", "maximize", none)).toBe("maximize");
    expect(directionOf("metric:a", null, none)).toBe("minimize");
    expect(directionOf("metric:a", undefined, none)).toBe("minimize");
  });
});

describe("the choice kept", () => {
  beforeEach(() => localStorage.clear());

  it("starts with the first two metrics and no direction picked", () => {
    expect(loadParetoChoice()).toEqual({ x: null, y: null, directions: {} });
  });

  it("comes back as it was saved", () => {
    const choice = { x: "metric:a", y: "metric:b", directions: { "metric:a": "maximize" as const } };

    saveParetoChoice(choice);

    expect(loadParetoChoice()).toEqual(choice);
  });

  it("ignores what is not a choice", () => {
    localStorage.setItem(
      "mojo:mosaic:pareto",
      JSON.stringify({ x: 3, y: "metric:b", directions: { "metric:a": "up", "metric:c": "minimize" } }),
    );

    expect(loadParetoChoice()).toEqual({ x: null, y: "metric:b", directions: { "metric:c": "minimize" } });
    localStorage.setItem("mojo:mosaic:pareto", "{not json");
    expect(loadParetoChoice()).toEqual({ x: null, y: null, directions: {} });
  });
});

describe("the values of two metrics", () => {
  it("are paired for the trials that have both, in the unit asked for", () => {
    const data = pairedValues(["t0", "t1", "t2"], { t0: 1, t1: 2, t2: "a" }, { t0: 10, t2: 30, t1: 20 }, (v) => v * 2);

    expect(data).toEqual({ trials: ["t0", "t1"], x: [2, 4], y: [10, 20] });
  });

  it("say how many are on the front", () => {
    const data = { trials: ["a", "b", "c"], x: [1, 2, 3], y: [1, 2, 3] };

    expect(paretoSummary(data, [0])).toBe("1 of 3 trials on the front");
    expect(paretoSummary({ trials: ["a"], x: [1], y: [1] }, [0])).toBe("1 of 1 trial on the front");
    expect(paretoSummary({ trials: [], x: [], y: [] }, [])).toBe("No trial has both");
  });
});

describe("the figure", () => {
  const data = { trials: ["t0", "t1", "t2"], x: [1, 2, 3], y: [3, 2, 1] };
  const axes = { xLabel: "cost", yLabel: "Score", dx: "minimize" as const, dy: "maximize" as const };

  it("draws the other trials and the front, which opens its trial by name", () => {
    const figure = paretoFigure(data, [0, 2], axes, COLORS) as {
      traces: { name: string; customdata: string[] }[];
      layout: { xaxis: { title: { text: string } }; yaxis: { title: { text: string } } };
    };

    expect(figure.traces.map((trace) => trace.name)).toEqual(["other trials", "front"]);
    expect(figure.traces[0]!.customdata).toEqual(["t1"]);
    expect(figure.traces[1]!.customdata).toEqual(["t0", "t2"]);
    expect(figure.layout.xaxis.title.text).toBe("cost (lower is better)");
    expect(figure.layout.yaxis.title.text).toBe("Score (higher is better)");
  });

  it("is nothing without a trial that has both", () => {
    expect(paretoFigure({ trials: [], x: [], y: [] }, [], axes, COLORS)).toBeNull();
  });
});
