// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// @vitest-environment happy-dom
import { beforeEach, describe, expect, it } from "vitest";

import { expander } from "./expander";

beforeEach(() => localStorage.clear());

describe("a section that collapses", () => {
  it("is open until it is left closed", () => {
    expect(expander("a").open).toBe(true);
    localStorage.setItem("a", "0");
    expect(expander("a").open).toBe(false);
    localStorage.setItem("a", "1");
    expect(expander("a").open).toBe(true);
  });

  it("keeps its state under its own key", () => {
    const section = expander("a");
    section.toggle();
    expect(section.open).toBe(false);
    expect(expander("a").open).toBe(false);
    expect(expander("b").open).toBe(true);
    section.toggle();
    expect(expander("a").open).toBe(true);
  });
});
