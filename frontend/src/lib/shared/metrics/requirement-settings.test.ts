// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

import { describe, expect, it } from "vitest";

import type { RequirementSettings } from "../../../models";
import { settingRows } from "./requirement-settings";

const settings: RequirementSettings = {
  every: 10,
  terminate_on_fail: true,
  terminate_on_pass: false,
  latch_on_fail: false,
  latch_on_pass: false,
};

const said = (rows: ReturnType<typeof settingRows>) => Object.fromEntries(rows.map((row) => [row.label, row.value]));

describe("settingRows", () => {
  it("says how often a requirement was checked and what it did", () => {
    expect(said(settingRows(settings))).toEqual({
      Every: "10 steps",
      "Terminate on fail": "yes",
      "Terminate on pass": "no",
      "Latch on fail": "no",
      "Latch on pass": "no",
    });
  });

  it("says a requirement with no live check ran at the end only", () => {
    expect(said(settingRows({ ...settings, every: null })).Every).toBe("end of trial only");
  });

  it("colors a yes and leaves a no plain", () => {
    const tones = settingRows(settings).map((row) => row.tone);

    expect(tones.slice(1, 3)).toEqual([expect.stringContaining("danger"), "text-ink-secondary"]);
  });

  it("says varies for a setting that differs between trials", () => {
    const rows = said(settingRows({ ...settings, varies: ["every", "latch_on_pass"] }));

    expect([rows.Every, rows["Latch on pass"], rows["Terminate on fail"]]).toEqual(["varies", "varies", "yes"]);
  });

  it("has no rows without settings", () => {
    expect(settingRows(null)).toEqual([]);
  });
});
