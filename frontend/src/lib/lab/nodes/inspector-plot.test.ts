// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

import { describe, expect, it } from "vitest";

import { axisRange, drawInspector, scale, tickText, ticks, traceName, xName } from "./inspector-plot";
import type { InspectorData, InspectorLook } from "./inspect";

const look: InspectorLook = {
  title: "",
  show_legend: true,
  style: "lines",
  x_min: null,
  x_max: null,
  y_min: null,
  y_max: null,
  log_x: false,
  log_y: false,
};

const palette = { lines: ["red", "blue"], text: "t", muted: "m", grid: "g", well: "w" };

const data: InspectorData = {
  node: 3,
  x_label: "time",
  x_unit: "s",
  message: "",
  traces: [
    { label: "a", unit: "m", x: [0, 1, 2], y: [1, null, 3] },
    { label: "b", unit: "m", x: [0, 1, 2], y: [2, 2, 2] },
  ],
};

// a canvas context that notes what was asked of it
function recorder() {
  const calls: [string, ...unknown[]][] = [];
  const ctx = new Proxy<Record<string, unknown>>({}, {
    get: (target, name: string) => {
      if (name in target) return target[name];
      if (name === "measureText") return (text: string) => ({ width: text.length * 6 });
      return (...args: unknown[]) => calls.push([name, ...args]);
    },
  });
  const texts = () => calls.filter(([name]) => name === "fillText").map(([, text]) => text);
  return { ctx: ctx as unknown as CanvasRenderingContext2D, calls, texts };
}

describe("axisRange", () => {
  it("fits the data, leaving gaps out", () => {
    expect(axisRange([3, null, -1], null, null, false)).toEqual([-1, 3]);
  });

  it("takes a typed end over the data's", () => {
    expect(axisRange([0, 10], 2, null, false)).toEqual([2, 10]);
  });

  it("keeps only what is above zero on a log axis", () => {
    expect(axisRange([0, -5, 0.1, 100], -1, null, true)).toEqual([0.1, 100]);
  });

  it("makes room around a flat line", () => {
    expect(axisRange([2, 2], null, null, false)).toEqual([1.8, 2.2]);
    expect(axisRange([], null, null, false)).toEqual([0, 1]);
  });
});

describe("scale and ticks", () => {
  it("places values between two ends", () => {
    expect(scale([0, 10], 100, 200, false)(5)).toBe(150);
    expect(scale([1, 100], 0, 100, true)(10)).toBe(50);
  });

  it("steps a linear axis by 1, 2 or 5", () => {
    expect(ticks([0, 10], 5, false)).toEqual([0, 2, 4, 6, 8, 10]);
  });

  it("uses powers of ten on a wide log axis", () => {
    expect(ticks([0.1, 100], 6, true)).toEqual([0.1, 1, 10, 100]);
  });

  it("writes large and small values short", () => {
    expect([tickText(0), tickText(0.1 + 0.2), tickText(2e6), tickText(5e-5)]).toEqual(["0", "0.3", "2e+6", "5e-5"]);
  });
});

describe("names", () => {
  it("puts the unit on each line only when they differ", () => {
    expect(traceName(data, 0)).toBe("a");
    const mixed = { ...data, traces: [data.traces[0]!, { ...data.traces[1]!, unit: "s" }] };
    expect(traceName(mixed, 0)).toBe("a [m]");
  });

  it("names the x axis by what runs along it", () => {
    expect(xName(data)).toBe("time [s]");
    expect(xName({ ...data, x_label: "frequency", x_unit: "Hz" })).toBe("frequency [Hz]");
  });
});

describe("drawInspector", () => {
  const box = { x: 0, y: 0, width: 360, height: 220 };

  it("says why there is nothing to draw", () => {
    const { ctx, texts } = recorder();
    drawInspector(ctx, box, undefined, look, palette, "waiting");
    expect(texts()).toEqual(["waiting"]);
  });

  it("draws the legend, the unit and the axes", () => {
    const { ctx, texts } = recorder();
    drawInspector(ctx, box, data, { ...look, title: "T" }, palette);
    expect(texts()).toEqual(expect.arrayContaining(["T", "a", "b", "[m]", "time [s]"]));
  });

  it("breaks a line at a missing value", () => {
    const { ctx, calls } = recorder();
    drawInspector(ctx, box, { ...data, traces: [data.traces[0]!] }, look, palette);
    const data_ = calls.slice(calls.findIndex(([name]) => name === "clip"));
    expect(data_.filter(([name]) => name === "moveTo")).toHaveLength(2);
    expect(data_.filter(([name]) => name === "lineTo")).toHaveLength(0);
  });

  it("marks points when asked to", () => {
    const { ctx, calls } = recorder();
    drawInspector(ctx, box, data, { ...look, style: "points", show_legend: false }, palette);
    const drawn = calls.slice(calls.findIndex(([name]) => name === "clip"));
    expect(drawn.filter(([name]) => name === "fillRect")).toHaveLength(5);
  });
});
