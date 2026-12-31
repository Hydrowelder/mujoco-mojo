// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// @vitest-environment happy-dom
import { beforeEach, describe, expect, it } from "vitest";

import {
  arrangeTrials,
  defaultView,
  enteredTrial,
  gridColumns,
  isFiltered,
  loadView,
  saveView,
  valueText,
  type GridData,
  type GridView,
} from "./trial-grid";

const trials = ["trial_00", "trial_01", "trial_02", "trial_10"];

const data: GridData = {
  outcomeOf: (trial) => (trial === "trial_01" ? "failure" : trial === "trial_02" ? "error" : "success"),
};

// the errored trial recorded nothing
const height = { trial_00: 3, trial_01: 9, trial_10: 1 };

const arrange = (change: Partial<GridView>, more: Partial<GridData> = {}) =>
  arrangeTrials(trials, { ...defaultView(), ...change }, { ...data, ...more });

describe("arrangeTrials", () => {
  it("keeps every trial in the order of its number, which can be reversed", () => {
    expect(arrange({})).toEqual(trials);
    expect(arrange({ descending: true })).toEqual([...trials].reverse());
  });

  it("finds trials by a part of their name", () => {
    expect(arrange({ search: " 1 " })).toEqual(["trial_01", "trial_10"]);
  });

  it("shows the outcomes asked for, and all when none is", () => {
    expect(arrange({ outcomes: ["failure"] })).toEqual(["trial_01"]);
    expect(arrange({ outcomes: ["failure", "error"] })).toEqual(["trial_01", "trial_02"]);
  });

  it("orders by a column's value, with the trials lacking one last either way", () => {
    const view = { sort: "metric:height" };
    expect(arrange(view, { sorted: height })).toEqual(["trial_10", "trial_00", "trial_01", "trial_02"]);
    expect(arrange({ ...view, descending: true }, { sorted: height })).toEqual([
      "trial_01",
      "trial_00",
      "trial_10",
      "trial_02",
    ]);
  });

  it("orders words as words", () => {
    const sorted = { trial_00: "b10", trial_01: "b9", trial_02: "a", trial_10: "c" };
    expect(arrange({ sort: "input:name" }, { sorted })).toEqual(["trial_02", "trial_01", "trial_00", "trial_10"]);
  });

  it("limits the sorted value, taking arithmetic as typed", () => {
    const view = { sort: "metric:height", min: "2", max: "" };
    expect(arrange(view, { sorted: height })).toEqual(["trial_00", "trial_01"]);
    expect(arrange({ ...view, max: "2*2" }, { sorted: height })).toEqual(["trial_00"]);
    // half-typed arithmetic limits nothing
    expect(arrange({ ...view, min: "2*" }, { sorted: height })).toHaveLength(4);
  });

  it("waits for the values before sorting or limiting by them", () => {
    expect(arrange({ sort: "metric:height", min: "100" })).toEqual(trials);
  });

  it("shows the trials failing a requirement", () => {
    const verdicts = { trial_00: true, trial_01: false, trial_10: true };
    expect(arrange({ failed: "requirement:height" }, { verdicts })).toEqual(["trial_01"]);
    expect(arrange({ failed: "requirement:height" })).toEqual(trials);
  });

  it("shows the one value of the sorted column chosen", () => {
    const sorted = { trial_00: "wood", trial_01: "steel", trial_10: "wood" };
    expect(arrange({ sort: "input:name", choice: "wood" }, { sorted })).toEqual(["trial_00", "trial_10"]);
    // a choice belongs to a column, so without one it narrows nothing
    expect(arrange({ choice: "wood" }, { sorted })).toEqual(trials);
  });
});

describe("enteredTrial", () => {
  it("is the trial with the number typed, or the only one shown", () => {
    expect(enteredTrial(trials, "1")).toBe("trial_01");
    expect(enteredTrial(["trial_10"], "l_1")).toBe("trial_10");
    expect(enteredTrial(trials, "trial")).toBeNull();
    expect(enteredTrial(["trial_10"], " ")).toBeNull();
  });
});

describe("the remembered view", () => {
  beforeEach(() => sessionStorage.clear());

  it("comes back as it was saved", () => {
    const view = { ...defaultView(), sort: "metric:height", descending: true, outcomes: ["error" as const] };
    saveView(view);
    expect(loadView()).toEqual(view);
  });

  it("starts over from what it cannot read, and drops what it does not know", () => {
    sessionStorage.setItem("mojo:mosaic-view", "not json");
    expect(loadView()).toEqual(defaultView());
    sessionStorage.setItem("mojo:mosaic-view", JSON.stringify({ outcomes: ["gone", "failure"], sort: 3 }));
    expect(loadView()).toEqual({ ...defaultView(), outcomes: ["failure"] });
  });

  it("counts as filtered once anything could hide a trial", () => {
    expect(isFiltered({ ...defaultView(), sort: "metric:height", descending: true })).toBe(false);
    expect(isFiltered({ ...defaultView(), max: "1" })).toBe(true);
    expect(isFiltered({ ...defaultView(), choice: "wood" })).toBe(true);
  });

  it("keeps views under other keys apart", () => {
    saveView({ ...defaultView(), choice: "wood" }, "other");
    expect(loadView("other").choice).toBe("wood");
    expect(loadView()).toEqual(defaultView());
  });
});

describe("gridColumns", () => {
  it("aims at ten to a row, keeping room for the longest name", () => {
    expect(gridColumns(["trial_00", "trial_000"])).toBe(
      "repeat(auto-fill, minmax(max(9ch + 0.75rem, (100% - 9 * 0.5rem) / 10 - 1px), 1fr))",
    );
  });
});

describe("valueText", () => {
  it("writes a number to six figures, anything else as it is", () => {
    expect(valueText(0.1 + 0.2)).toBe("0.3");
    expect(valueText("steel")).toBe("steel");
    expect(valueText(undefined)).toBe("no value");
  });
});
