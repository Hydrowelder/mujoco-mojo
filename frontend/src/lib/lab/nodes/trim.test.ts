// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

import { describe, expect, it } from "vitest";

import { equalsWidget, parseBox, signalEnums } from "./trim";

const RESULT = { PASS: 1, FAIL: 0 };

describe("signalEnums", () => {
  it("keeps the signals that have a map", () => {
    expect(
      signalEnums({
        result: { enumeration_map: RESULT },
        speed: {},
        gone: undefined,
      }),
    ).toEqual({ result: RESULT });
  });
});

describe("parseBox", () => {
  it("takes a number, and nothing for a blank box", () => {
    expect(parseBox(" 2.5 ", null)).toBe(2.5);
    expect(parseBox("  ", 3)).toBeNull();
    expect(parseBox("any", 3)).toBeNull();
  });

  it("keeps what was there for what is no number", () => {
    expect(parseBox("soon", 3)).toBe(3);
  });

  it("takes a label of the map as its code", () => {
    expect(parseBox("FAIL", null, RESULT)).toBe(0);
  });
});

describe("equalsWidget", () => {
  it("is a box for a number without a map", () => {
    expect(equalsWidget(null)).toEqual({ type: "text", value: "" });
    expect(equalsWidget(2)).toEqual({ type: "text", value: "2" });
  });

  it("lists the labels in the order of their codes", () => {
    expect(equalsWidget(1, RESULT)).toEqual({
      type: "combo",
      value: "PASS",
      values: ["any", "FAIL", "PASS"],
    });
    expect(equalsWidget(null, RESULT).value).toBe("any");
  });

  it("shows a number the map does not name as it is", () => {
    expect(equalsWidget(7, RESULT).value).toBe("7");
  });
});
