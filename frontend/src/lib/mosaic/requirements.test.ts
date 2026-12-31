// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

import { describe, expect, it } from "vitest";

import type { RequirementRate, RequirementsReport } from "../../models";
import type { BoundsChoice } from "./metric-bounds";
import {
  allowedText,
  countedText,
  errorsText,
  failedText,
  leastText,
  moreText,
  passedText,
  passesNeededText,
  requirementHelp,
  requirementsQuery,
  totals,
  verdictOf,
} from "./requirements";

const rate = (over: Partial<RequirementRate> = {}): RequirementRate => ({
  checks: null,
  requirement: "touchdown",
  passed: 298,
  trials: 299,
  pass_rate: 298 / 299,
  lower_bound: 0.9842,
  upper_bound: 0.9998,
  no_verdict: 0,
  of_trials: 299,
  allowed: 0,
  verdict: "open",
  more: 174,
  more_failures: 0,
  ...over,
});

const report = (over: Partial<RequirementsReport> = {}): RequirementsReport => ({
  reason: "",
  coverage: 0.99,
  confidence: 0.95,
  allowed_failures: 0,
  needed: 299,
  trials: 1500,
  of_trials: 1500,
  allowed: 8,
  errored: 0,
  errors_fail: false,
  requirements: [rate()],
  ...over,
});

const choice: BoundsChoice = {
  coverage: null,
  confidence: null,
  metric: null,
  values: {},
  errorsFail: false,
  failures: null,
};

describe("a lower bound", () => {
  it("is rounded down, never up to what it falls short of", () => {
    expect(leastText(0.98999999)).toBe("98.9999%");
    expect(leastText(0.9900309)).toBe("99.003%");
    expect(leastText(0.57)).toBe("57%");
    expect(leastText(0)).toBe("0%");
    expect(leastText(1)).toBe("100%");
  });
});

describe("a requirement's row", () => {
  it("counts its trials, passes and failures", () => {
    expect([countedText(rate()), passedText(rate()), failedText(rate())]).toEqual(["299", "298 (99.67%)", "1"]);
    expect(countedText(rate({ trials: 1500, no_verdict: 2 }))).toBe("1,500 (2 with no verdict)");
  });

  it("says beside them what it takes, and of how many when that is more trials than it has", () => {
    const enough = rate({ trials: 473, of_trials: 473, allowed: 1 });

    expect([passesNeededText(enough), allowedText(enough)]).toEqual(["needs 472", "1 allowed"]);
    const few = rate({ trials: 96, of_trials: 299, allowed: 0 });
    expect([passesNeededText(few), allowedText(few)]).toEqual(["needs 299 of 299", "0 allowed"]);
  });

  it("is met or not met", () => {
    expect((["met", "open", "missed"] as const).map((verdict) => verdictOf(rate({ verdict })))).toEqual([
      { text: "met", chip: "badge-success" },
      { text: "not met", chip: "badge-failure" },
      { text: "not met", chip: "badge-failure" },
    ]);
  });

  it("says how many more passes would meet it, or that it falls short", () => {
    expect(moreText(rate())).toBe("174 more passes");
    expect(moreText(rate({ more: 1 }))).toBe("1 more pass");
    expect(moreText(rate({ more: 532, more_failures: 2 }))).toBe("532 more trials, 2 may fail");
    expect(moreText(rate({ verdict: "met", more: null }))).toBe("");
    expect(moreText(rate({ verdict: "missed", more: null }))).toBe("falls short");
  });
});

describe("the requirements as a whole", () => {
  it("explain themselves against what is asked", () => {
    expect(requirementHelp(report()).verdict).toContain("reaches 99%");
    // the low end of a two-sided 95% range is a one-sided bound at 97.5%
    expect(requirementHelp(report()).atLeast).toContain("set confidence to 97.5%");
  });

  it("are counted, green only when every one is met", () => {
    const two = report({ requirements: [rate({ verdict: "met" }), rate({ requirement: "tilt" })] });

    expect(totals(two)[0]).toMatchObject({ label: "Requirements met", value: "1 of 2" });
    expect(totals(two)[0]?.tone).toContain("danger");
    expect(totals(report({ requirements: [rate({ verdict: "met" })] }))[0]?.tone).toContain("success");
  });

  it("always say what it takes, of the trials counted or of the fewest that could", () => {
    const values = (found: RequirementsReport) => totals(found).slice(1).map((total) => total.value);

    expect(values(report())).toEqual(["1,500", "1,492 of 1,500", "8"]);
    expect(values(report({ trials: 96, of_trials: 299, allowed: 0 }))).toEqual(["96", "299 of 299", "0"]);
    expect(totals(null)).toEqual([]);
  });

  it("offer to count errored trials only when some errored", () => {
    expect(errorsText(report())).toBe("");
    expect(errorsText(report({ errored: 1 }))).toBe("Count the errored trial as a failure");
    expect(errorsText(report({ errored: 3 }))).toBe("Count the 3 errored trials as failures");
  });

  it("are asked for with the shares chosen, and whether errors fail", () => {
    expect(requirementsQuery(choice).toString()).toBe("");
    expect(requirementsQuery({ ...choice, coverage: 0.9, errorsFail: true }).toString()).toBe(
      "coverage=0.9&errors_fail=true",
    );
    expect(requirementsQuery({ ...choice, failures: 0 }).toString()).toBe("allowed_failures=0");
  });
});
