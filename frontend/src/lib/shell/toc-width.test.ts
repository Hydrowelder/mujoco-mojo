// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// @vitest-environment happy-dom
import { beforeEach, describe, expect, it, vi } from "vitest";

import {
  MAX_WIDTH,
  MIN_WIDTH,
  WIDTH_KEY,
  WIDTH_VARIABLE,
  applyWidth,
  clampWidth,
  loadWidth,
  saveWidth,
  widthAfterDrag,
} from "./toc-width";

describe("clampWidth", () => {
  it("keeps a width in range as it is, rounded to a pixel", () => {
    expect(clampWidth(240, 1600)).toBe(240);
    expect(clampWidth(240.6, 1600)).toBe(241);
  });

  it("is never narrower than the minimum or wider than the maximum", () => {
    expect(clampWidth(10, 1600)).toBe(MIN_WIDTH);
    expect(clampWidth(9000, 1600)).toBe(MAX_WIDTH);
  });

  it("leaves half of a narrow window to the page", () => {
    expect(clampWidth(9000, 800)).toBe(400);
  });

  it("is the minimum in a window too narrow for any share of it", () => {
    expect(clampWidth(9000, 200)).toBe(MIN_WIDTH);
  });
});

describe("widthAfterDrag", () => {
  it("follows the pointer from where the edge was grabbed", () => {
    expect(widthAfterDrag(192, 190, 250, 1600)).toBe(252);
    expect(widthAfterDrag(192, 190, 150, 1600)).toBe(MIN_WIDTH);
  });
});

describe("the saved width", () => {
  beforeEach(() => {
    localStorage.clear();
    vi.unstubAllGlobals();
  });

  it("is null until one is saved", () => {
    expect(loadWidth()).toBeNull();
  });

  it("comes back as it was saved, and saving null forgets it", () => {
    saveWidth(300);
    expect(loadWidth()).toBe(300);
    saveWidth(null);
    expect(localStorage.getItem(WIDTH_KEY)).toBeNull();
    expect(loadWidth()).toBeNull();
  });

  it("ignores a value that is not a width", () => {
    for (const value of ["wide", "0", "-5", "NaN"]) {
      localStorage.setItem(WIDTH_KEY, value);
      expect(loadWidth(), value).toBeNull();
    }
  });

  it("falls back to none when storage cannot be used", () => {
    vi.stubGlobal("localStorage", {
      getItem: () => {
        throw new Error("blocked");
      },
      setItem: () => {
        throw new Error("blocked");
      },
      removeItem: () => {
        throw new Error("blocked");
      },
    });

    expect(loadWidth()).toBeNull();
    expect(() => saveWidth(300)).not.toThrow();
    expect(() => saveWidth(null)).not.toThrow();
  });
});

describe("applyWidth", () => {
  it("sets the variable the styles read, and none puts back the default", () => {
    applyWidth(280);
    expect(document.documentElement.style.getPropertyValue(WIDTH_VARIABLE)).toBe("280px");
    applyWidth(null);
    expect(document.documentElement.style.getPropertyValue(WIDTH_VARIABLE)).toBe("");
  });
});
