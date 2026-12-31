// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// @vitest-environment happy-dom
import { afterEach, describe, expect, it } from "vitest";

import type { Fit, FitKind, FitReport } from "../../models";
import {
  bestFits,
  crossingText,
  FIT_KINDS,
  fitQuery,
  loadFitChoices,
  pairKey,
  r2Text,
  shownPin,
  toggleKind,
  typedPin,
  withFits,
  withPin,
  type FitColors,
} from "./curve-fits";

const fahrenheit = { unit: "degF", scale: 1.8, offset: 32 };

const fit: Fit = {
  kind: "linear",
  equation: "y = 2x",
  tex: "y = 2x",
  r2: 0.8126,
  adjusted_r2: 0.8,
  free_r2: null,
  x: [0, 1],
  y: [0, 2],
  crossings: [
    { level: "upper limit", y: 1, x: [0.5] },
    { level: "lower limit", y: -4, x: [] },
  ],
};

const colors: FitColors = {
  fits: Object.fromEntries(FIT_KINDS.map((f) => [f.kind, `color-${f.kind}`])) as Record<FitKind, string>,
  pin: "ink",
};

const figure = { traces: [{ name: "trials" }], layout: { showlegend: false } };

type Trace = { name: string; x: number[]; y: number[]; line?: { color: string } };

afterEach(() => localStorage.clear());

describe("the choices", () => {
  it("remember the picked curves in the order of the buttons, and the point of each pair", () => {
    let choices = toggleKind(loadFitChoices(), "power");
    choices = toggleKind(choices, "linear");
    choices = withPin(choices, pairKey("load", "height"), { x: 0, y: 0 });
    expect(loadFitChoices()).toEqual({ kinds: ["linear", "power"], pins: { "load\nheight": { x: 0, y: 0 } } });

    expect(toggleKind(choices, "power").kinds).toEqual(["linear"]);
    expect(withPin(choices, pairKey("load", "height"), null).pins).toEqual({});
  });

  it("start empty from storage that holds something else", () => {
    for (const stored of ["not json", "null", '{"kinds": 3, "pins": {"a": {"x": "1"}}}']) {
      localStorage.setItem("mojo:curve-fits", stored);
      expect(loadFitChoices()).toEqual({ kinds: [], pins: {} });
    }
  });
});

describe("the point", () => {
  it("is typed in the unit shown and kept in the recorded one", () => {
    expect(typedPin("0", "212", fahrenheit)).toEqual({ x: 0, y: 100 });
    expect(shownPin({ x: 0, y: 100 }, fahrenheit)).toEqual({ x: 0, y: 212 });
    expect(typedPin("1/4", "2*3", null)).toEqual({ x: 0.25, y: 6 });
  });

  it("is let go when both boxes are empty, and waits while it is half typed", () => {
    expect(typedPin("", " ", null)).toBeNull();
    expect(typedPin("0", "", null)).toBeUndefined();
    expect(typedPin("0", "abc", null)).toBeUndefined();
  });
});

describe("fitQuery", () => {
  it("names the pair, each curve, the point and the unit", () => {
    const query = fitQuery("input:load", "metric:height", ["linear", "cubic"], { x: 0, y: 2 }, "ft");
    expect(query.toString()).toBe(
      "source=input%3Aload&output=metric%3Aheight&fit=linear&fit=cubic&through_x=0&through_y=2&unit=ft",
    );
    expect(fitQuery("a", "b", [], undefined, null).toString()).toBe("source=a&output=b");
  });
});

describe("describing a fit", () => {
  it("writes R² and where a limit is reached", () => {
    expect([r2Text(fit.r2), r2Text(null)]).toEqual(["0.813", "-"]);
    expect(crossingText(fit.crossings[0]!, "load")).toBe("upper limit 1 at load = 0.5");
    expect(crossingText(fit.crossings[1]!, "load")).toBe("lower limit -4: not within the data");
  });
});

describe("bestFits", () => {
  const scored = (kind: FitKind, r2: number | null, adjusted: number | null): Fit => ({ ...fit, kind, r2, adjusted_r2: adjusted });

  it("picks the highest of each score, which need not be the same fit", () => {
    const fits = [scored("linear", 0.61, 0.609), scored("cubic", 0.64, 0.6), scored("power", null, null)];
    expect([...bestFits(fits, "r2")]).toEqual(["cubic"]);
    expect([...bestFits(fits, "adjusted_r2")]).toEqual(["linear"]);
  });

  it("takes fits that read the same as tied", () => {
    const fits = [scored("quadratic", 0.99801, 0.998), scored("power", 0.99804, 0.998), scored("linear", 0.997, 0.997)];
    expect([...bestFits(fits, "r2")]).toEqual(["quadratic", "power"]);
  });

  it("picks none when there is nothing to compare", () => {
    expect(bestFits([fit], "r2").size).toBe(0);
    expect(bestFits([scored("linear", null, null), scored("cubic", null, null)], "r2").size).toBe(0);
  });
});

describe("withFits", () => {
  const report: FitReport = { fits: [fit], unavailable: {} };

  it("draws each curve, where it reaches a limit, and the point it is held to", () => {
    const drawn = withFits(figure, report, { x: 0, y: 0 }, "load", colors);
    const [, line, reached, held] = drawn.traces as Trace[];

    expect([line!.name, line!.line!.color]).toEqual(["Linear, R² 0.813", "color-linear"]);
    expect([reached!.x, reached!.y]).toEqual([[0.5], [1]]);
    expect([held!.name, held!.x]).toEqual(["held to", [0]]);
    expect(drawn.layout).toMatchObject({ showlegend: true });
  });

  it("leaves a figure without curves as it was", () => {
    expect(withFits(figure, null, null, "load", colors)).toBe(figure);
    expect(withFits(figure, { fits: [], unavailable: {} }, { x: 0, y: 0 }, "load", colors)).toBe(figure);
  });
});
