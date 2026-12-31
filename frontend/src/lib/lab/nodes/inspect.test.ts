// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

import { afterEach, describe, expect, it, vi } from "vitest";

import { fetchInspections, inspectKey, inspectorFigure, typedBound, type InspectorLook } from "./inspect";

const look: InspectorLook = {
  title: "",
  show_legend: true,
  style: "both",
  x_min: null,
  x_max: null,
  y_min: null,
  y_max: null,
  log_x: false,
  log_y: false,
};

const graph = (title: string, alpha: number) => ({
  nodes: [
    { id: 1, type: "Smoothing/low_pass", properties: { alpha }, pos: [0, 0] },
    { id: 2, type: "Display/inspector", properties: { title }, size: [360, 260] },
  ],
  links: [],
});

describe("inspectKey", () => {
  it("asks nothing of a lab with no inspector", () => {
    expect(inspectKey({ nodes: [{ id: 1, type: "Smoothing/low_pass" }] }, "t", [])).toBeNull();
  });

  it("changes with the signals, not with how a plot looks", () => {
    expect(inspectKey(graph("a", 0.1), "t", [])).toBe(inspectKey(graph("b", 0.1), "t", []));
    expect(inspectKey(graph("a", 0.1), "t", [])).not.toBe(inspectKey(graph("a", 0.2), "t", []));
    expect(inspectKey(graph("a", 0.1), "t", [])).not.toBe(inspectKey(graph("a", 0.1), "u", []));
  });
});

describe("fetchInspections", () => {
  afterEach(() => vi.unstubAllGlobals());

  it("posts the graph with the trial and the points wanted", async () => {
    const fetch = vi.fn(() => Promise.resolve({ ok: true, json: () => Promise.resolve([]) }));
    vi.stubGlobal("fetch", fetch);

    await expect(fetchInspections({ nodes: [] }, "trial 1", 50)).resolves.toEqual([]);

    expect(fetch).toHaveBeenCalledWith(
      "/mosaic/api/lab-inspect?trial_id=trial%201&max_points=50",
      expect.objectContaining({ method: "POST", body: '{"nodes":[]}' }),
    );
  });

  it("gives null when the server cannot be asked", async () => {
    vi.stubGlobal("fetch", () => Promise.reject(new Error("offline")));
    await expect(fetchInspections({}, "t", 50)).resolves.toBeNull();
  });
});

describe("typedBound", () => {
  it("reads a number or an expression, clears on blank and ignores what is neither", () => {
    expect([typedBound("2.5"), typedBound("2*3"), typedBound(" "), typedBound("abc")]).toEqual([
      2.5,
      6,
      null,
      undefined,
    ]);
  });
});

describe("inspectorFigure", () => {
  const data = {
    node: 2,
    x_label: "frequency",
    x_unit: "Hz",
    message: "",
    traces: [{ label: "fft(x)", unit: "m", x: [0, 10, 100], y: [1, 2, 3] }],
  };
  const palette = { lines: ["red"], text: "t", grid: "g", well: "w" };

  it("fits the data when no range is typed", () => {
    const { traces, layout } = inspectorFigure(data, look, palette);
    expect(traces[0]).toMatchObject({ name: "fft(x)", mode: "lines+markers" });
    expect(layout.xaxis).toMatchObject({ title: { text: "frequency [Hz]" }, autorange: true });
    expect(layout.yaxis.title.text).toBe("[m]");
  });

  it("gives a log axis its range in powers of ten", () => {
    const { layout } = inspectorFigure(data, { ...look, log_x: true, x_max: 1000 }, palette);
    expect(layout.xaxis).toMatchObject({ type: "log", range: [1, 3] });
  });
});
