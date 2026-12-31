// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// @vitest-environment happy-dom
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { rememberPlace } from "./scroll-place";

let height = 0;
const scrolled = vi.fn();

function cameBy(type: string) {
  vi.spyOn(performance, "getEntriesByType").mockReturnValue([{ type } as unknown as PerformanceEntry]);
}

const scrolledTo = (y: number) => Object.defineProperty(window, "scrollY", { value: y, configurable: true });

beforeEach(() => {
  vi.useFakeTimers();
  height = 500;
  Object.defineProperty(document.documentElement, "scrollHeight", { get: () => height, configurable: true });
  Object.defineProperty(window, "innerHeight", { value: 600, configurable: true });
  window.scrollTo = scrolled as typeof window.scrollTo;
});

afterEach(() => {
  vi.useRealTimers();
  vi.restoreAllMocks();
  scrolled.mockReset();
  sessionStorage.clear();
});

describe("a page's place", () => {
  it("is wanted back after a reload or a step back, and not after following a link", () => {
    sessionStorage.setItem("place", "900");

    cameBy("reload");
    expect(rememberPlace("place").saved).toBe(900);
    cameBy("back_forward");
    expect(rememberPlace("place").saved).toBe(900);
    cameBy("navigate");
    expect(rememberPlace("place").saved).toBeNull();
  });

  it("is saved as the page is left", () => {
    cameBy("navigate");
    rememberPlace("left");
    scrolledTo(1200);

    window.dispatchEvent(new Event("pagehide"));

    expect(sessionStorage.getItem("left")).toBe("1200");
  });

  it("is put back once the page is tall enough to hold it and has stopped growing", async () => {
    sessionStorage.setItem("tall", "900");
    cameBy("reload");
    const done = rememberPlace("tall").restore();

    // still short, however long it holds still
    await vi.advanceTimersByTimeAsync(1000);
    expect(scrolled).not.toHaveBeenCalled();
    height = 2000;
    await vi.advanceTimersByTimeAsync(100);
    expect(scrolled).not.toHaveBeenCalled();
    await vi.advanceTimersByTimeAsync(500);
    await done;

    expect(scrolled).toHaveBeenCalledWith({ top: 900, behavior: "instant" });
  });

  it("is gone to anyway when the page never grows that tall again", async () => {
    sessionStorage.setItem("gone", "900");
    cameBy("reload");
    const done = rememberPlace("gone").restore();

    await vi.advanceTimersByTimeAsync(6000);
    await done;

    expect(scrolled).toHaveBeenCalledOnce();
  });

  it("is given up when the user scrolls first", async () => {
    sessionStorage.setItem("moved", "900");
    cameBy("reload");
    const done = rememberPlace("moved").restore();

    window.dispatchEvent(new Event("wheel"));
    height = 2000;
    await vi.advanceTimersByTimeAsync(1000);
    await done;

    expect(scrolled).not.toHaveBeenCalled();
  });

  it("is kept through a second reload made before it was put back", () => {
    sessionStorage.setItem("twice", "900");
    cameBy("reload");
    rememberPlace("twice");
    scrolledTo(0);

    window.dispatchEvent(new KeyboardEvent("keydown", { key: "r" }));
    window.dispatchEvent(new Event("pagehide"));

    expect(sessionStorage.getItem("twice")).toBe("900");
  });
});
