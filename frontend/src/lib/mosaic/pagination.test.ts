// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

import { describe, expect, it } from "vitest";

import { firstPage, PAGE_SIZE, pageOf, pageRange, paginate } from "./pagination";

const list = (n: number): number[] => Array.from({ length: n }, (_, i) => i);

describe("a page of a list", () => {
  it("holds at most 200 of it", () => {
    expect(PAGE_SIZE).toBe(200);
    const page = paginate(list(450), 0);
    expect(page.items).toHaveLength(200);
    expect(page).toMatchObject({ page: 0, pages: 3, total: 450, from: 1, to: 200 });
  });

  it("ends with what is left", () => {
    const page = paginate(list(450), 2);
    expect(page.items).toEqual(list(450).slice(400));
    expect(page).toMatchObject({ page: 2, from: 401, to: 450 });
  });

  it("is one page for a list that fits, even an empty one", () => {
    expect(paginate(list(200), 0)).toMatchObject({ pages: 1, from: 1, to: 200 });
    expect(paginate([], 0)).toMatchObject({ items: [], pages: 1, from: 0, to: 0, total: 0 });
  });

  it("shows the last page when the one asked for is gone", () => {
    expect(paginate(list(250), 7).page).toBe(1);
    expect(paginate(list(250), -3).page).toBe(0);
    expect(paginate(list(250), Number.NaN).page).toBe(0);
  });

  it("is told in a range", () => {
    expect(pageRange(paginate(list(450), 1))).toBe("201-400 of 450");
    expect(pageRange(paginate([], 0))).toBe("0-0 of 0");
  });
});

describe("the page kept for a list", () => {
  it("stays while the list is the same and starts over when it changes", () => {
    const state = { page: 3, key: "a" };
    expect(pageOf(state, "a")).toBe(3);
    expect(pageOf(state, "b")).toBe(0);
    expect(pageOf(firstPage(), "")).toBe(0);
  });
});
