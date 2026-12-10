import { describe, expect, it } from "vitest";

import {
  bestSteps,
  scoreFigure,
  scoreHistogramFigure,
  scoresInView,
  scoreSummary,
  scoreZoomAfter,
  type ScoreColors,
  type ScoreHistory,
  type ScoreZoom,
} from "./score-history";

const COLORS: ScoreColors = {
  text: "#010101",
  grid: "#020202",
  point: "#030303",
  best: "#040404",
  bar: "#050505",
  tooltipBg: "#060606",
  tooltipFont: "#070707",
};

const history = (scores: number[], minimize = false): ScoreHistory => ({
  trials: scores.map((_, i) => `trial_${i}`),
  numbers: scores.map((_, i) => i),
  scores,
  minimize,
});

// what the tests read of a figure
interface Figure {
  traces: { name: string; x: number[]; y: number[]; customdata: string[] }[];
  layout: {
    xaxis: { fixedrange?: boolean; range: number[] };
    yaxis: { fixedrange?: boolean };
    uirevision: string;
  };
}

const asFigure = (figure: { traces: object[]; layout: object } | null): Figure => figure as Figure;

const counts = (of: ScoreHistory, zoom: ScoreZoom | null): number[] =>
  asFigure(scoreHistogramFigure(of, zoom, COLORS)).traces[0]!.y;

const total = (values: number[]): number => values.reduce((a, b) => a + b, 0);

describe("the best score so far", () => {
  it("steps up where it improves and holds to the last trial", () => {
    expect(bestSteps(history([1, 0, 3, 2, 3]))).toEqual({ x: [0, 2, 4], y: [1, 3, 3] });
  });

  it("steps down when the lowest is best", () => {
    expect(bestSteps(history([3, 4, 1], true))).toEqual({ x: [0, 2], y: [3, 1] });
  });

  it("is empty without a score", () => {
    expect(bestSteps(history([]))).toEqual({ x: [], y: [] });
  });
});

describe("the trials in view", () => {
  const scored = history([5, 6, 7, 8]);

  it("are those within the zoom on both axes", () => {
    expect(scoresInView(scored, { x: [0.5, 2.5], y: null })).toEqual([6, 7]);
    expect(scoresInView(scored, { x: null, y: [6.5, 9] })).toEqual([7, 8]);
    expect(scoresInView(scored, { x: [0.5, 2.5], y: [6.5, 9] })).toEqual([7]);
    expect(scoresInView(scored, null)).toEqual([5, 6, 7, 8]);
  });

  it("follow each axis plotly says was zoomed, and drop the zoom on a double-click", () => {
    const across = scoreZoomAfter(null, { "xaxis.range[0]": 2, "xaxis.range[1]": 4 });
    expect(across).toEqual({ x: [2, 4], y: null });

    // a later drag up and down keeps the trials zoomed to
    expect(scoreZoomAfter(across, { "yaxis.range[0]": 1, "yaxis.range[1]": 0 })).toEqual({ x: [2, 4], y: [0, 1] });
    expect(scoreZoomAfter(across, { autosize: true })).toEqual(across);
    expect(scoreZoomAfter(across, { "xaxis.autorange": true, "yaxis.autorange": true })).toBeNull();
  });

  it("are summed up", () => {
    expect(scoreSummary(scored, [6, 7])).toBe("2 of 4 trials in view, best 7.000, mean 6.500");
    expect(scoreSummary(history([5, 6], true), [5, 6])).toContain("best 5.000");
    expect(scoreSummary(scored, [])).toBe("0 of 4 trials in view");
  });
});

describe("the charts", () => {
  const scored = history([0, 0, 1, 1, 2, 2, 3, 3]);

  it("draws each score as a point that opens its trial, with the best line", () => {
    const { traces, layout } = asFigure(scoreFigure(scored, COLORS));
    expect(traces.map((trace) => trace.name)).toEqual(["score", "best so far"]);
    expect(traces[0]!.customdata[2]).toBe("trial_2");
    // it zooms across the trials and the scores alike
    expect(layout.yaxis.fixedrange).toBeUndefined();
    expect(layout.xaxis.fixedrange).toBeUndefined();
    expect(scoreFigure(history([]), COLORS)).toBeNull();
  });

  it("keeps its zoom through a redraw until the zoom is dropped", () => {
    const revision = (resets: number) => asFigure(scoreFigure(scored, COLORS, resets)).layout.uirevision;
    expect(revision(1)).not.toBe(revision(0));
    expect(revision(0)).toBe(revision(0));
  });

  it("counts only the trials in view, in bins that stay put as the trials change", () => {
    const all = asFigure(scoreHistogramFigure(scored, null, COLORS));
    const some = asFigure(scoreHistogramFigure(scored, { x: [0, 1], y: null }, COLORS));

    expect(some.traces[0]!.x).toEqual(all.traces[0]!.x);
    expect(some.layout.xaxis.range).toEqual(all.layout.xaxis.range);
    expect(total(counts(scored, null))).toBe(8);
    expect(total(counts(scored, { x: [0, 1], y: null }))).toBe(2);
    expect(total(counts(scored, { x: [100, 200], y: null }))).toBe(0);
  });

  it("spans the scores zoomed to, and counts only those", () => {
    const zoomed = asFigure(scoreHistogramFigure(scored, { x: null, y: [0.5, 2.5] }, COLORS));

    expect(zoomed.layout.xaxis.range[0]).toBeCloseTo(zoomed.traces[0]!.x[0]! - (1 / 4) / 2);
    expect(Math.min(...zoomed.traces[0]!.x)).toBeGreaterThan(0.5);
    expect(Math.max(...zoomed.traces[0]!.x)).toBeLessThan(2.5);
    expect(total(zoomed.traces[0]!.y)).toBe(4);
  });

  it("shows an empty chart over a range of scores that no trial has", () => {
    const empty = asFigure(scoreHistogramFigure(scored, { x: null, y: [10, 11] }, COLORS));

    expect(empty.traces[0]!.y).toEqual([]);
    expect(empty.layout.xaxis.range).toEqual([10, 11]);
  });

  it("holds one score in one bin", () => {
    expect(counts(history([4, 4, 4]), { x: [0, 1], y: null })).toEqual([2]);
    expect(scoreHistogramFigure(history([]), null, COLORS)).toBeNull();
  });
});
