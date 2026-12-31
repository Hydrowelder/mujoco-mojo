// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { slowLoadMessage, SLOW_LOAD_MS, whenSlow } from "./slow-load";

beforeEach(() => vi.useFakeTimers());
afterEach(() => vi.useRealTimers());

const after = <T>(ms: number, value: T): Promise<T> => new Promise((resolve) => setTimeout(() => resolve(value), ms));

describe("whenSlow", () => {
  it("says nothing about a load that finishes in time", async () => {
    const slow = vi.fn();
    const loaded = whenSlow(after(SLOW_LOAD_MS - 1, "data"), slow);
    await vi.advanceTimersByTimeAsync(2 * SLOW_LOAD_MS);
    expect(await loaded).toBe("data");
    expect(slow).not.toHaveBeenCalled();
  });

  it("warns while a slow load is still going, and still returns its result", async () => {
    const slow = vi.fn();
    const loaded = whenSlow(after(3 * SLOW_LOAD_MS, "data"), slow);
    await vi.advanceTimersByTimeAsync(SLOW_LOAD_MS);
    expect(slow).toHaveBeenCalledOnce();
    await vi.advanceTimersByTimeAsync(2 * SLOW_LOAD_MS);
    expect(await loaded).toBe("data");
  });

  it("passes a failure on and stops waiting", async () => {
    const slow = vi.fn();
    await expect(whenSlow(Promise.reject(new Error("offline")), slow)).rejects.toThrow("offline");
    await vi.advanceTimersByTimeAsync(2 * SLOW_LOAD_MS);
    expect(slow).not.toHaveBeenCalled();
  });
});

describe("slowLoadMessage", () => {
  it("mentions versus trials only in versus mode", () => {
    expect(slowLoadMessage(false)).toContain("Max Points");
    expect(slowLoadMessage(false)).not.toContain("versus");
    expect(slowLoadMessage(true)).toContain("versus");
  });
});
