// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// @vitest-environment happy-dom
import { beforeEach, describe, expect, it } from "vitest";

import { MAX_OTHER_PLOTS, readOtherPlots } from "./plots";

const save = (tabs: object[], active: string) => {
  localStorage.setItem("mojo:plot:tabs", JSON.stringify(tabs));
  localStorage.setItem("mojo:plot:activeTab", active);
};

beforeEach(() => localStorage.clear());

describe("readOtherPlots", () => {
  it("is empty when no plot tabs were saved", () => {
    expect(readOtherPlots()).toEqual([]);
  });

  it("gives the configs of every tab but the active one", () => {
    save(
      [
        { id: "a", config: { title: "One" } },
        { id: "b", config: { title: "Two" } },
        { id: "c", config: { title: "Three" } },
      ],
      "b",
    );

    expect(readOtherPlots()).toEqual([{ title: "One" }, { title: "Three" }]);
  });

  it("leaves out a tab with no config", () => {
    save([{ id: "a" }, { id: "b", config: null }, { id: "c", config: { title: "Three" } }], "z");

    expect(readOtherPlots()).toEqual([{ title: "Three" }]);
  });

  it("sends no more than a few", () => {
    const tabs = Array.from({ length: MAX_OTHER_PLOTS + 4 }, (_, i) => ({ id: `t${i}`, config: { title: `${i}` } }));
    save(tabs, "none");

    expect(readOtherPlots()).toHaveLength(MAX_OTHER_PLOTS);
  });
});
