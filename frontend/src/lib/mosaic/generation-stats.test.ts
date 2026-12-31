// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

import { describe, expect, it } from "vitest";

import { generationFigure, generationStats, generationSummary, hasGenerations } from "./generation-stats";
import type { ScoreColors, ScoreHistory } from "./score-history";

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

// the first trial is the nominal one with no generation, then generations of four trials
const history = (overrides: Partial<ScoreHistory> = {}): ScoreHistory => ({
  trials: Array.from({ length: 9 }, (_, i) => `trial_${i}`),
  numbers: Array.from({ length: 9 }, (_, i) => i),
  scores: [9, 1, 2, 3, 4, 5, 6, 7, 8],
  column: "metric:score",
  is_score: true,
  minimize: false,
  generations: [null, 0, 0, 0, 0, 1, 1, 1, 1],
  generation_size: 4,
  ...overrides,
});

describe("the generations of a history", () => {
  it("are known when any trial has one", () => {
    expect(hasGenerations(history())).toBe(true);
    expect(hasGenerations(history({ generations: [] }))).toBe(false);
    expect(hasGenerations(history({ generations: [null, null] }))).toBe(false);
  });
});

describe("the statistics of each generation", () => {
  it("give the middle half, the median and the best, leaving out a trial with no generation", () => {
    const [first, second] = generationStats(history(), null);

    expect(first).toEqual({ generation: 0, trials: 4, q25: 1.75, median: 2.5, q75: 3.25, best: 4 });
    expect(second).toMatchObject({ generation: 1, median: 6.5, best: 8 });
  });

  it("take the lowest as the best when the score is minimized", () => {
    const stats = generationStats(history({ minimize: true }), null);

    expect(stats.map((stat) => stat.best)).toEqual([1, 5]);
  });

  it("count only the trials in the zoomed range of trial numbers", () => {
    const stats = generationStats(history(), { x: [3, 6], y: null });

    expect(stats).toEqual([
      expect.objectContaining({ generation: 0, trials: 2 }),
      expect.objectContaining({ generation: 1, trials: 2 }),
    ]);
  });

  it("are none for a sampler with no generations", () => {
    expect(generationStats(history({ generations: [] }), null)).toEqual([]);
  });
});

describe("the generation summary", () => {
  it("says how many generations there are and how big each is when that is known", () => {
    const stats = generationStats(history(), null);

    expect(generationSummary(stats, 4)).toBe("2 generations, 4 trials each");
    expect(generationSummary(stats, null)).toBe("2 generations");
    expect(generationSummary(stats.slice(0, 1), null)).toBe("1 generation");
    expect(generationSummary([], 4)).toBe("");
  });
});

describe("the generations figure", () => {
  const names = (figure: { traces: object[] } | null) => (figure?.traces as { name: string }[]).map((t) => t.name);

  it("draws a band, the median and, for the score, the best", () => {
    const stats = generationStats(history(), null);

    expect(names(generationFigure(history(), stats, COLORS, "Score"))).toEqual([
      "upper quartile",
      "middle half",
      "median",
      "highest",
    ]);
    expect(names(generationFigure(history({ minimize: true }), stats, COLORS, "Score"))).toContain("lowest");
  });

  it("has no best for a metric", () => {
    const metric = history({ is_score: false, column: "metric:goals" });

    const figure = generationFigure(metric, generationStats(metric, null), COLORS, "goals (count)");

    expect(names(figure)).toEqual(["upper quartile", "middle half", "median"]);
  });

  it("is nothing without a generation", () => {
    expect(generationFigure(history(), [], COLORS, "Score")).toBeNull();
  });
});
