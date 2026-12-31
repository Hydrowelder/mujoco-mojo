// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// @vitest-environment happy-dom
import { afterEach, describe, expect, it } from "vitest";

import type { CorrelationColumn, MetricBound, MetricValues, Share } from "../../models";
import {
  atText,
  binCounts,
  boundChip,
  boundHelp,
  boundsQuery,
  boundText,
  convertBound,
  convertValues,
  histogramFigure,
  limitText,
  loadBoundsChoice,
  saveBoundsChoice,
  shareInput,
  trialsText,
  typedFailures,
  typedShare,
  valuesQuery,
  withValue,
  type BoundsChoice,
  type HistogramColors,
} from "./metric-bounds";

const column: CorrelationColumn = {
  key: "metric:speed",
  kind: "metric",
  name: "speed",
  label: "speed (m)",
  unit: "m",
  lower: 2,
  upper: 6,
};

const share: Share = { count: 81, trials: 96, probability: 0.844, low: 0.755, high: 0.91 };

const bound = (over: Partial<MetricBound> = {}): MetricBound => ({
  column,
  limits_vary: false,
  under: 5,
  over: 1,
  trials: 60,
  left_out: 0,
  ...over,
});

const values = (over: Partial<MetricValues> = {}): MetricValues => ({
  column,
  values: [1, 3, 5],
  nominal: null,
  at: null,
  at_or_under: null,
  ...over,
});

const none: BoundsChoice = {
  coverage: null,
  confidence: null,
  metric: null,
  values: {},
  errorsFail: false,
  failures: null,
};

const toMillimeters = { unit: "mm", scale: 1000, offset: 0 };

const colors: HistogramColors = {
  font: "#111111",
  grid: "#222222",
  bar: "#333333",
  limit: "#444444",
  bound: "#555555",
  nominal: "#666666",
  asked: "#777777",
  tooltipBg: "#888888",
  tooltipFont: "#999999",
};

afterEach(() => localStorage.clear());

describe("the bounds' help", () => {
  it("says what a bound claims and how many trials it takes", () => {
    expect(boundHelp(0.99, 0.95, 299).under).toBe(
      "99% of trials should stay under this value, with 95% confidence. It needs at least 299 trials.",
    );
    expect(boundHelp(0.9973, 0.9, 853).over).toContain("99.73% of trials should stay over this value, with 90%");
    expect(boundHelp(0.9, 0.99, 44).at).toContain("at 99% confidence");
  });
});

describe("a probability or confidence as typed", () => {
  it("is a percentage, or a share when under one", () => {
    expect(typedShare("99.73")).toBe(0.9973);
    expect(typedShare(" 90 % ")).toBe(0.9);
    expect(typedShare("0.95")).toBe(0.95);
    expect(typedShare("100 - 0.27")).toBe(0.9973);
    expect(shareInput(0.9973)).toBe("99.73");
  });

  it("is let go of when emptied, and waits while it is not between 0 and 100", () => {
    expect(typedShare("")).toBeNull();
    expect(typedShare("100")).toBeUndefined();
    expect(typedShare("-5")).toBeUndefined();
    expect(typedShare("9 +")).toBeUndefined();
  });
});

describe("a number of failures as typed", () => {
  it("is a whole number from none up, and waits while it is not", () => {
    expect(typedFailures("2")).toBe(2);
    expect(typedFailures("0")).toBe(0);
    expect(typedFailures("")).toBeNull();
    expect(typedFailures("1.5")).toBeUndefined();
    expect(typedFailures("-1")).toBeUndefined();
    expect(typedFailures("20000")).toBeUndefined();
  });
});

describe("the choice of bounds", () => {
  it("follows the job until something is typed, and passes over what is not a share", () => {
    expect(loadBoundsChoice()).toEqual(none);
    localStorage.setItem("mojo:metric-bounds", JSON.stringify({ coverage: 5, confidence: "high", values: { a: null } }));
    expect(loadBoundsChoice()).toEqual(none);
  });

  it("is remembered, with a value for each metric", () => {
    const chosen = saveBoundsChoice({ ...none, coverage: 0.9973, confidence: 0.9, metric: "metric:speed" });
    withValue(chosen, "speed", 2.6);

    expect(loadBoundsChoice()).toEqual({ ...chosen, values: { speed: 2.6 } });
    expect(withValue(loadBoundsChoice(), "speed", null).values).toEqual({});
  });

  it("asks for only what was chosen", () => {
    expect(boundsQuery(none).toString()).toBe("");
    expect(boundsQuery({ ...none, coverage: 0.9973, confidence: 0.9 }).toString()).toBe("coverage=0.9973&confidence=0.9");
    expect(valuesQuery("metric:speed", 0, 0.9).toString()).toBe("metric=metric%3Aspeed&confidence=0.9&at=0");
    expect(valuesQuery("metric:speed", undefined, 0.9).has("at")).toBe(false);
  });
});

describe("a bound's chip", () => {
  it("is judged against the limit on its side", () => {
    expect(boundChip(bound(), "under")).toBe("badge-success");
    expect(boundChip(bound(), "over")).toBe("badge-failure");
    expect(boundChip(bound({ column: { ...column, upper: null } }), "under")).toBe("badge-plain");
  });
});

describe("a bound", () => {
  it("is shown in the unit picked for its metric, with its limits", () => {
    const shown = convertBound(bound(), toMillimeters);

    expect([shown.under, shown.over, shown.column.lower, shown.column.label]).toEqual([5000, 1000, 2000, "speed (mm)"]);
    expect(convertBound(bound({ under: null }), toMillimeters).under).toBeNull();
    const converted = convertValues(values({ at: 2, at_or_under: share }), toMillimeters);
    expect([converted.values, converted.at, converted.at_or_under]).toEqual([[1000, 3000, 5000], 2000, share]);
  });

  it("says how many trials it needs when there are too few", () => {
    expect(boundText(null, 299)).toBe("needs 299 trials");
    expect(boundText(2.5, 299)).toBe("2.5");
  });

  it("writes its limits and the trials it leaves out", () => {
    expect(limitText(bound())).toBe("≥ 2, ≤ 6");
    expect(limitText(bound({ limits_vary: true }))).toBe("differ between trials");
    expect(limitText(bound({ column: { ...column, lower: null, upper: null } }))).toBe("none");
    expect(trialsText(bound())).toBe("60");
    expect(trialsText(bound({ left_out: 3 }))).toBe("60 (3 left out)");
  });
});

describe("the value asked about", () => {
  it("gets the probability of each side of it, with its range", () => {
    expect(atText(values({ at: 2.6, at_or_under: share }))).toBe(
      "At or under 2.6: 84.4% (75.5% to 91%). Over 2.6: 15.6% (9% to 24.5%).",
    );
    expect(atText(values())).toBe("");
  });
});

describe("a metric's histogram", () => {
  it("counts every value into bins by Rice's rule, the largest in the last", () => {
    const { counts, width } = binCounts(Array.from({ length: 27 }, (_, i) => i));

    expect(counts).toHaveLength(6);
    expect(counts.reduce((a, b) => a + b)).toBe(27);
    expect(width).toBeCloseTo(26 / 6);
  });

  it("copes with no values and with one value", () => {
    expect(binCounts([]).counts).toEqual([]);
    expect(binCounts([3, 3, 3])).toEqual({ centers: [3], counts: [3], width: 1 });
  });

  it("marks the limits, the bounds, the nominal trial and the value asked about", () => {
    const { layout } = histogramFigure(values({ nominal: 4, at: 3 }), bound(), 0.95, colors);
    const { annotations, shapes } = layout as {
      annotations: { x: number; text: string }[];
      shapes: { line: { color: string; width: number } }[];
    };

    expect(annotations.map((a) => [a.text, a.x])).toEqual([
      ["limit", 2],
      ["limit", 6],
      ["95% over", 1],
      ["95% under", 5],
      ["nominal", 4],
      ["your value", 3],
    ]);
    expect(shapes[4]!.line).toMatchObject({ color: colors.nominal, width: 3 });
  });
});
