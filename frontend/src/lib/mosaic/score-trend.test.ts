// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// @vitest-environment happy-dom
import { beforeEach, describe, expect, it } from "vitest";

import {
  DEFAULT_STRETCHES,
  defaultWindow,
  loadTrendChoice,
  rollingMean,
  saveTrendChoice,
  stretchRow,
  stretchTrends,
  typedStretches,
  typedWindow,
} from "./score-trend";

const counting = (n: number): number[] => Array.from({ length: n }, (_, i) => i);

describe("the rolling mean", () => {
  it("averages each run of trials, at the middle of the run", () => {
    expect(rollingMean([0, 1, 2, 3, 4, 5], [1, 2, 3, 4, 5, 6], 3)).toEqual({ x: [1, 2, 3, 4], y: [2, 3, 4, 5] });
  });

  it("draws nothing until the trials fill a window", () => {
    expect(rollingMean([0, 1], [1, 2], 3)).toEqual({ x: [], y: [] });
    expect(rollingMean([], [], 3)).toEqual({ x: [], y: [] });
  });

  it("is each trial's own value for a window of one", () => {
    expect(rollingMean([4, 9], [1, 2], 1)).toEqual({ x: [4, 9], y: [1, 2] });
  });
});

describe("the window", () => {
  it("gives about thirty averages, within limits", () => {
    expect(defaultWindow(1770)).toBe(59);
    expect(defaultWindow(30)).toBe(5);
    expect(defaultWindow(1_000_000)).toBe(200);
  });

  it("is typed as a whole number of trials, or left empty", () => {
    expect(typedWindow("")).toBeNull();
    expect(typedWindow(" 40 ")).toBe(40);
    expect(typedWindow("1")).toBeUndefined();
    expect(typedWindow("2.5")).toBeUndefined();
    expect(typedWindow("many")).toBeUndefined();
  });
});

describe("the number of stretches typed", () => {
  it("is a whole number from one up, nothing meaning the default, and undefined for anything else", () => {
    expect(typedStretches("")).toBeNull();
    expect(typedStretches(" 8 ")).toBe(8);
    expect(typedStretches("0")).toBeUndefined();
    expect(typedStretches("21")).toBeUndefined();
    expect(typedStretches("2.5")).toBeUndefined();
    expect(typedStretches("few")).toBeUndefined();
  });
});

describe("the stretches", () => {
  const numbers = counting(400);
  const rising = numbers.map((n) => 0.01 * n);

  it("give the rate of each as the change for every hundred trials", () => {
    const [first, second] = stretchTrends(numbers, rising, 20, 2);

    expect(first).toMatchObject({ first: 0, last: 199, trials: 200 });
    expect(second).toMatchObject({ first: 200, last: 399, trials: 200 });
    expect(first!.rate).toBeCloseTo(1);
    expect(second!.rate).toBeCloseTo(1);
    expect(first!.clear).toBe(true);
    // the line runs from the first trial to the last of the stretch
    expect(first!.line!.x).toEqual([0, 199]);
    expect(first!.line!.y[0]).toBeCloseTo(0);
    expect(first!.line!.y[1]).toBeCloseTo(1.99);
  });

  it("say a level run has no clear change", () => {
    const level = numbers.map((n) => (n % 2 === 0 ? 0.1 : -0.1));

    const [only] = stretchTrends(numbers, level, 20, 1);

    expect(only!.rate).toBeCloseTo(0);
    expect(only!.clear).toBe(false);
  });

  it("do not call a noisy drift clear when the averages are too scattered to tell", () => {
    // averages of 0, 3, 0, 3, 0, 3: a slope a little above nothing, with an error as big
    const scattered = numbers.map((n) => (Math.floor(n / 20) % 2 === 0 ? 0 : 3) + 0.0001 * n);

    const [only] = stretchTrends(numbers.slice(0, 120), scattered.slice(0, 120), 20, 1);

    expect(only!.clear).toBe(false);
  });

  it("only count the trials in the range", () => {
    const [only] = stretchTrends(numbers, rising, 20, 1, [100, 299]);

    expect(only).toMatchObject({ first: 100, last: 299, trials: 200 });
  });

  it("have no rate with fewer than four averages", () => {
    const [only] = stretchTrends(counting(10), counting(10), 5, 1);

    expect(only!.rate).toBeNull();
    expect(only!.line).toBeNull();
    expect(stretchRow(only!).rate).toBe("no rate");
  });

  it("say how many averages a stretch held when it had too few for a rate", () => {
    // 295 trials in averages of 100 is two averages, a third of the way to what a rate needs
    const [only] = stretchTrends(counting(295), counting(295), 100, 1);

    expect(only).toMatchObject({ averages: 2, window: 100, rate: null });
    expect(stretchRow(only!).verdict).toBe(
      "2 averages of 100 trials, 4 are needed. Use fewer stretches or a smaller average.",
    );
  });

  it("are none when no trial is in the range", () => {
    expect(stretchTrends(numbers, rising, 20, 3, [1000, 2000])).toEqual([]);
    expect(stretchTrends([], [], 20, 3)).toEqual([]);
  });

  it("are written as a rate with its error and what it means", () => {
    const [only] = stretchTrends(numbers, rising, 20, 1);

    expect(stretchRow({ ...only!, error: 0 })).toEqual({ trials: "0-399", rate: "+1 ± 0", verdict: "rising" });
    expect(stretchRow({ ...only!, rate: -2.5, error: 0.5 })).toMatchObject({ rate: "-2.5 ± 0.5", verdict: "falling" });
    expect(stretchRow({ ...only!, clear: false })).toMatchObject({ verdict: "no clear change" });
  });
});

describe("the choice kept", () => {
  beforeEach(() => localStorage.clear());

  it("starts with the score, an automatic window and the default stretches", () => {
    expect(loadTrendChoice()).toEqual({ column: null, window: null, stretches: DEFAULT_STRETCHES });
  });

  it("comes back as it was saved", () => {
    saveTrendChoice({ column: "metric:goals", window: 59, stretches: 4 });

    expect(loadTrendChoice()).toEqual({ column: "metric:goals", window: 59, stretches: 4 });
  });

  it("ignores what is not a choice", () => {
    localStorage.setItem("mojo:mosaic:optimization", JSON.stringify({ column: 3, window: 1.5, stretches: 0 }));
    expect(loadTrendChoice()).toEqual({ column: null, window: null, stretches: DEFAULT_STRETCHES });

    localStorage.setItem("mojo:mosaic:optimization", "not json");
    expect(loadTrendChoice()).toEqual({ column: null, window: null, stretches: DEFAULT_STRETCHES });
  });
});
