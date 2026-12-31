// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// @vitest-environment happy-dom
import { afterEach, describe, expect, it, vi } from "vitest";

import type { MetricConversions, MetricResult, PairPoints, UnitGroup } from "../../../models";
import {
  conversionFor,
  convertColumn,
  convertMetric,
  convertPair,
  fetchUnitGroups,
  loadMetricUnits,
  metricUnitGroups,
  pickMetricUnit,
  withConversions,
} from "./units";

const to = (unit: string, scale: number, offset = 0) => ({ unit, scale, offset });

const known: MetricConversions = {
  degC: { dimension: "[temperature]", conversions: [to("degC", 1), to("degF", 1.8, 32)] },
  inch: { dimension: "[length]", conversions: [to("m", 0.0254), to("in", 1)] },
  rpm: { dimension: "1 / [time]", conversions: [to("rpm", 1), to("rad/s", 0.10472)] },
};

const groups: UnitGroup[] = [
  { label: "Angle", units: ["rad", "rpm"], dimension: "dimensionless" },
  { label: "Angular Velocity", units: ["rad/s"], dimension: "1 / [time]" },
  { label: "Length", units: ["m", "in", "ft"], dimension: "[length]" },
];

const toFahrenheit = known["degC"]!.conversions[1]!;

const metric: MetricResult = {
  name: "temp",
  value: 100,
  unit: { name: "degC" },
  lower: null,
  upper: 120,
  message: "",
};

const points: PairPoints = {
  input: { key: "input:load", kind: "input", name: "load", label: "load (N)", unit: "N", lower: null, upper: null },
  output: { key: "metric:temp", kind: "metric", name: "temp", label: "temp (degC)", unit: "degC", lower: 0, upper: 120 },
  trials: ["trial_01"],
  x: [5],
  y: [100],
  passed: [true],
  nominal: { trial: "trial_00", x: 4, y: 100, passed: true },
};

afterEach(() => {
  localStorage.clear();
  vi.unstubAllGlobals();
});

describe("metricUnitGroups", () => {
  it("offers the unit filter's group for the unit, with only what it converts to", () => {
    // `inch` is written another way in the group, so the dimension finds it
    expect(metricUnitGroups(groups, known, "inch")).toEqual([{ label: "Length", units: ["m", "in"], dimension: "[length]" }]);
  });

  it("looks by dimension when the unit's own group holds nothing else", () => {
    expect(metricUnitGroups(groups, known, "rpm").map((g) => g.label)).toEqual(["Angular Velocity"]);
  });

  it("offers nothing before the conversions are known", () => {
    expect(metricUnitGroups(groups, known, "kg")).toEqual([]);
    expect(metricUnitGroups(groups, known, null)).toEqual([]);
    expect(metricUnitGroups(undefined, known, "inch")).toEqual([]);
  });
});

describe("conversionFor", () => {
  it("finds the picked unit among the recorded one's conversions", () => {
    expect(conversionFor(known, "degC", "degF")).toBe(toFahrenheit);
  });

  it("shows a value as recorded without a pick that fits", () => {
    expect(conversionFor(known, "degC", undefined)).toBeNull();
    expect(conversionFor(known, "degC", "degC")).toBeNull();
    expect(conversionFor(known, "degC", "inch")).toBeNull();
    expect(conversionFor(known, "m", "degF")).toBeNull();
    expect(conversionFor(known, null, "degF")).toBeNull();
  });
});

describe("converting", () => {
  it("scales and offsets a metric's value and limits", () => {
    expect(convertMetric(metric, toFahrenheit)).toMatchObject({ value: 212, lower: null, upper: 248, unit: { name: "degF" } });
    expect(convertMetric(metric, null)).toBe(metric);
    expect(convertMetric({ ...metric, value: null }, toFahrenheit).value).toBeNull();
  });

  it("relabels a matrix column", () => {
    expect(convertColumn(points.output, toFahrenheit)).toMatchObject({ label: "temp (degF)", unit: "degF", lower: 32, upper: 248 });
    expect(convertColumn({ ...points.output, unit: null }, toFahrenheit).label).toBe("temp (degC)");
  });

  it("converts the metric of a pair and leaves the input", () => {
    const shown = convertPair(points, toFahrenheit);
    expect([shown.y, shown.x, shown.output.upper]).toEqual([[212], [5], 248]);
    expect(shown.nominal).toMatchObject({ x: 4, y: 212 });
    expect(convertPair({ ...points, nominal: null }, toFahrenheit).nominal).toBeNull();
    const verdicts: PairPoints = { ...points, output: { ...points.output, kind: "requirement" } };
    expect(convertPair(verdicts, toFahrenheit)).toBe(verdicts);
  });
});

describe("the picked units", () => {
  it("are remembered by metric, and forgotten when the recorded unit is picked", () => {
    const picked = pickMetricUnit({}, "temp", "degF", "degC");
    expect(loadMetricUnits()).toEqual({ temp: "degF" });
    expect(pickMetricUnit(picked, "temp", "degC", "degC")).toEqual({});
    expect(loadMetricUnits()).toEqual({});
  });

  it("start empty from storage that holds something else", () => {
    for (const saved of ["not json", "[1]", "null", '{"temp": 3}']) {
      localStorage.setItem("mojo:metric-units", saved);
      expect(loadMetricUnits()).toEqual({});
    }
  });
});

describe("fetching", () => {
  it("asks only for the conversions it does not have", async () => {
    const fetch = vi.fn().mockResolvedValue({ ok: true, json: () => Promise.resolve({ "deg/s": {} }) });
    vi.stubGlobal("fetch", fetch);

    const more = await withConversions(known, ["degC", "deg/s", "deg/s", null]);

    expect(Object.keys(more)).toContain("deg/s");
    expect(String(fetch.mock.calls[0]![0])).toBe("/mosaic/api/unit-conversions?unit=deg%2Fs");
    expect(await withConversions(more, ["degC"])).toBe(more);
    expect(fetch).toHaveBeenCalledTimes(1);
  });

  it("takes the unit groups from the unit filter's schema", async () => {
    const schemas = [{ type: "scale" }, { type: "unit", unit_groups: groups }];
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue({ ok: true, json: () => Promise.resolve(schemas) }));

    expect(await fetchUnitGroups()).toEqual(groups);
  });

  it("has no unit groups when the Dojo cannot be reached", async () => {
    vi.stubGlobal("fetch", vi.fn().mockRejectedValue(new Error("offline")));
    vi.spyOn(console, "warn").mockImplementation(() => {});

    expect(await fetchUnitGroups()).toEqual([]);
  });
});
