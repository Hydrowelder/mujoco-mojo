// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

import { describe, expect, it } from "vitest";

import { COPY_TIP, NEEDS_NAME_TIP, copyScriptTip, labScriptUrl, refusalMessage } from "./script";

describe("labScriptUrl", () => {
  it("names the lab in the query, escaped", () => {
    expect(labScriptUrl("box/speed 1")).toBe("/mosaic/api/lab-script?name=box%2Fspeed%201");
  });
});

describe("copyScriptTip", () => {
  it("asks for a name when there is none", () => {
    expect(copyScriptTip("")).toBe(NEEDS_NAME_TIP);
    expect(copyScriptTip("   ")).toBe(NEEDS_NAME_TIP);
  });

  it("says what the button does once the lab has a name", () => {
    expect(copyScriptTip("box")).toBe(COPY_TIP);
  });
});

describe("refusalMessage", () => {
  it("is the detail the server gave", () => {
    expect(refusalMessage({ detail: "n4 (variable) reads a value of the trial" }, "Unprocessable")).toBe(
      "n4 (variable) reads a value of the trial",
    );
  });

  it("falls back to the status text", () => {
    expect(refusalMessage(null, "Unprocessable")).toBe("Unprocessable");
    expect(refusalMessage({ detail: [{ msg: "x" }] }, "Unprocessable")).toBe("Unprocessable");
    expect(refusalMessage({ detail: "" }, "Unprocessable")).toBe("Unprocessable");
  });
});
