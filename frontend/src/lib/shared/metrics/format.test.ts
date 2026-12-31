// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

import { describe, expect, it } from "vitest";

import type { MetricResult, RequirementResult, TrialStatus } from "../../../models";
import { messageInUnit, metricLimitText, metricNamed, metricsWithoutRequirement, metricValueText } from "./format";

const metric = (over: Partial<MetricResult> = {}): MetricResult => ({
  name: "height",
  value: 9.84251968503937,
  unit: { name: "inch" },
  lower: null,
  upper: 11.999999999999998,
  message: "",
  ...over,
});

const requirement = (name: string): RequirementResult => ({
  name,
  passed: true,
  message: "",
  decided_at: 1,
  every: null,
  terminate_on_fail: false,
  terminate_on_pass: false,
  latch_on_fail: false,
  latch_on_pass: false,
});

const NOT_RUN = { started: null, elapsed: null };

const status: TrialStatus = {
  trial_num: 1,
  step: "done",
  completion: "success",
  pending: NOT_RUN,
  generating: NOT_RUN,
  solving: NOT_RUN,
  requirements: [requirement("height"), requirement("upright")],
  requirements_passed: true,
  metrics: [metric(), metric({ name: "energy", upper: null })],
};

describe("metric text", () => {
  it("writes the value and limits with the unit, without the conversion's stray digits", () => {
    expect(metricValueText(metric())).toBe("9.84252 inch");
    expect(metricLimitText(metric())).toBe("≤ 12 inch");
    expect(metricLimitText(metric({ lower: 2 }))).toBe("≥ 2 inch, ≤ 12 inch");
  });

  it("leaves out a unit and limits there are none of", () => {
    expect(metricValueText(metric({ unit: null, value: 3 }))).toBe("3");
    expect(metricLimitText(metric({ upper: null }))).toBe("");
  });

  it("says when there is no value", () => {
    expect(metricValueText(metric({ value: null }))).toBe("no value");
  });
});

describe("messageInUnit", () => {
  const shown = metric({ value: 25, lower: 2, upper: 30.48, unit: { name: "cm" } });

  it("writes Mojo's own message again in the shown unit", () => {
    expect(messageInUnit("9.84252 inch (must be <= 12 inch)", metric(), shown)).toBe("25 cm (must be >= 2 cm and <= 30.48 cm)");
  });

  it("leaves a message the metric worded, and one shown as recorded", () => {
    const worded = metric({ message: "touched down at 9.8 inch" });
    expect(messageInUnit("touched down at 9.8 inch", worded, shown)).toBe("touched down at 9.8 inch");
    const recorded = metric();
    expect(messageInUnit("as written", recorded, recorded)).toBe("as written");
    expect(messageInUnit("ended early", null, null)).toBe("ended early");
  });
});

describe("metrics of a trial", () => {
  it("are matched to a requirement by name", () => {
    expect(metricNamed(status, "height")?.name).toBe("height");
    expect(metricNamed(status, "upright")).toBeNull();
    expect(metricNamed(null, "height")).toBeNull();
  });

  it("without a requirement are listed on their own", () => {
    expect(metricsWithoutRequirement(status).map((m) => m.name)).toEqual(["energy"]);
    expect(metricsWithoutRequirement(null)).toEqual([]);
  });
});
