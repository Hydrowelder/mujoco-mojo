// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { CLICK_WAIT_MS, DOUBLE_CLICK_MS, singleClick } from "./single-click";

describe("a click held for a double-click", () => {
  beforeEach(() => void vi.useFakeTimers());
  afterEach(() => void vi.useRealTimers());

  it("runs once no second click has come", () => {
    const action = vi.fn();
    singleClick().click(action);
    // longer than plotly takes to tell a double-click
    expect(CLICK_WAIT_MS).toBeGreaterThan(DOUBLE_CLICK_MS);
    vi.advanceTimersByTime(CLICK_WAIT_MS - 1);
    expect(action).not.toHaveBeenCalled();
    vi.advanceTimersByTime(1);
    expect(action).toHaveBeenCalledOnce();
  });

  it("is dropped by a double-click, along with the click plotly sends after it", () => {
    const action = vi.fn();
    const held = singleClick();
    // the events of a double-click on a point, in plotly's order
    held.click(action);
    held.doubleClick();
    held.click(action);
    vi.runAllTimers();
    expect(action).not.toHaveBeenCalled();
  });

  it("takes clicks again after a double-click", () => {
    const action = vi.fn();
    const held = singleClick();
    held.doubleClick();
    vi.advanceTimersByTime(1);
    held.click(action);
    vi.runAllTimers();
    expect(action).toHaveBeenCalledOnce();
  });

  it("gives way to a later one", () => {
    const first = vi.fn();
    const second = vi.fn();
    const held = singleClick();
    held.click(first);
    held.click(second);
    vi.runAllTimers();
    expect(first).not.toHaveBeenCalled();
    expect(second).toHaveBeenCalledOnce();
  });
});
