// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// @vitest-environment happy-dom
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import {
  ALIVE_KEY,
  ASIDE_KEY,
  KEEP_MS,
  PENDING_KEY,
  demoPath,
  goToDemo,
  holdDemo,
  pendingTour,
  settleDemo,
  swapJobState,
  type DemoTour,
} from "./tour-demo";

const COOKIE = "mojo_demo_80";
const tour: DemoTour = { page: "trial_viewer", back: "http://localhost/monitor/", path: "/mosaic/trial_00" };
const reload = vi.fn();
const assign = vi.fn();
const replace = vi.fn();

const cookieOn = (): boolean => document.cookie.includes(`${COOKIE}=1`);
const load = (onDemo: boolean, path = tour.path): void => settleDemo({ onDemo, cookie: COOKIE, path, reload });

beforeEach(() => {
  localStorage.clear();
  sessionStorage.clear();
  document.cookie = `${COOKIE}=; path=/; max-age=0`;
  reload.mockReset();
  assign.mockReset();
  replace.mockReset();
  vi.stubGlobal("location", { assign, replace });
});

afterEach(() => {
  vi.useRealTimers();
  vi.unstubAllGlobals();
});

describe("setting the job's choices aside", () => {
  const keys = ["plots", "lab"];
  const swap = (onDemo: boolean, fresh = false): void => swapJobState(localStorage, keys, onDemo, fresh);

  it("clears them on the demo and puts them back off it, leaving the rest", () => {
    localStorage.setItem("plots", "mine");
    localStorage.setItem("theme", "dark");

    swap(true);
    expect([localStorage.getItem("plots"), localStorage.getItem("theme")]).toEqual([null, "dark"]);

    localStorage.setItem("plots", "the demo's");
    localStorage.setItem("lab", "the demo's");
    swap(false);

    expect([localStorage.getItem("plots"), localStorage.getItem("lab")]).toEqual(["mine", null]);
    expect(localStorage.getItem(ASIDE_KEY)).toBeNull();
  });

  it("keeps the user's own through a second demo page, which starts clean only for a tour", () => {
    localStorage.setItem("plots", "mine");
    swap(true);
    localStorage.setItem("plots", "the demo's");

    swap(true);
    expect(localStorage.getItem("plots")).toBe("the demo's");
    swap(true, true);
    expect(localStorage.getItem("plots")).toBeNull();

    swap(false);
    expect(localStorage.getItem("plots")).toBe("mine");
  });

  it("does nothing off the demo with nothing set aside", () => {
    localStorage.setItem("plots", "mine");
    swap(false);
    expect(localStorage.getItem("plots")).toBe("mine");
  });
});

describe("loading a page", () => {
  it("goes to the demo with the cookie and the tour to take", () => {
    goToDemo(tour, COOKIE);

    expect(assign).toHaveBeenCalledWith(tour.path);
    expect(pendingTour()).toEqual(tour);
    expect(cookieOn()).toBe(true);
  });

  it("keeps the tour for its page on the demo, with the Lab open for the Lab's", () => {
    goToDemo({ ...tour, page: "signal_lab" }, COOKIE);

    load(true);

    expect(pendingTour()?.page).toBe("signal_lab");
    expect(localStorage.getItem("mojo:lab:open")).toBe("1");
    expect(reload).not.toHaveBeenCalled();
  });

  it("drops a tour that was navigated away from", () => {
    goToDemo(tour, COOKIE);

    load(false, "/monitor/");

    expect(pendingTour()).toBeNull();
    expect(cookieOn()).toBe(false);
    expect(reload).not.toHaveBeenCalled();
  });

  it("leaves the demo when another of its pages was reached without ending the tour", () => {
    goToDemo(tour, COOKIE);

    load(true, "/mosaic/");

    expect(cookieOn()).toBe(false);
    expect(reload).toHaveBeenCalled();
  });

  it("drops a tour the server could not show the demo for", () => {
    goToDemo(tour, COOKIE);

    load(false);

    expect(pendingTour()).toBeNull();
    expect(cookieOn()).toBe(false);
  });

  it("leaves a demo no tab is taking a tour on", () => {
    load(true);
    expect(reload).toHaveBeenCalled();
  });

  it("stays on the demo while another tab's tour is playing", () => {
    localStorage.setItem(ALIVE_KEY, "1");
    load(true);
    expect(reload).not.toHaveBeenCalled();
  });
});

describe("holding the demo while its tour plays", () => {
  it("renews the cookie, and returns to the user's page at the end", () => {
    vi.useFakeTimers();
    goToDemo(tour, COOKIE);

    const leave = holdDemo(COOKIE);
    document.cookie = `${COOKIE}=; path=/; max-age=0`;
    vi.advanceTimersByTime(KEEP_MS);
    expect([cookieOn(), localStorage.getItem(ALIVE_KEY)]).toEqual([true, "1"]);

    leave();

    expect(replace).toHaveBeenCalledWith(tour.back);
    expect([cookieOn(), localStorage.getItem(ALIVE_KEY), sessionStorage.getItem(PENDING_KEY)]).toEqual([
      false,
      null,
      null,
    ]);
    vi.advanceTimersByTime(KEEP_MS);
    expect(cookieOn()).toBe(false);
  });

  it("stops saying it plays when its page is closed", () => {
    holdDemo(COOKIE);
    window.dispatchEvent(new Event("pagehide"));
    expect(localStorage.getItem(ALIVE_KEY)).toBeNull();
  });
});

it("takes each page's tour on that page of the demo", () => {
  expect(["monitor", "mosaic", "trial_viewer", "signal_lab"].map((page) => demoPath(page, "trial_00"))).toEqual([
    "/monitor/",
    "/mosaic/",
    "/mosaic/trial_00",
    "/mosaic/trial_00",
  ]);
});
