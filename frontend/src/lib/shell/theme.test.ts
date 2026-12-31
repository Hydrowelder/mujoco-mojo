// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// @vitest-environment happy-dom
import { readFileSync, readdirSync } from "node:fs";
import { join, resolve } from "node:path";

import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { TEMPLATES_DIR } from "../../test-paths";
import { SWITCHING_ATTRIBUTE, chooseTheme, savedTheme } from "./theme";

const root = document.documentElement;
const state = () => [root.classList.contains("dark"), root.hasAttribute(SWITCHING_ATTRIBUTE)];

// whether the system asks for dark, and for less motion
function system(dark: boolean, still = false) {
  vi.spyOn(window, "matchMedia").mockImplementation(
    (query) => ({ matches: query.includes("color-scheme") ? dark : still }) as MediaQueryList,
  );
}

// a view transition that waits to be finished by hand
function transitions() {
  const finish: (() => void)[] = [];
  const start = vi.fn((change: () => void) => {
    change();
    return { finished: new Promise<void>((resolve) => finish.push(resolve)) };
  });
  Object.assign(document, { startViewTransition: start });
  return { start, finish };
}

const settle = () => new Promise<void>((resolve) => setTimeout(resolve, 0));

beforeEach(() => {
  localStorage.clear();
  root.className = "";
  root.removeAttribute(SWITCHING_ATTRIBUTE);
  system(false);
});

afterEach(() => {
  delete (document as { startViewTransition?: unknown }).startViewTransition;
  vi.restoreAllMocks();
});

describe("the theme", () => {
  it("is the system's until one is chosen, and saved as no choice when it is chosen again", () => {
    expect(savedTheme()).toBe("system");
    chooseTheme("dark");
    expect([savedTheme(), localStorage.getItem("theme")]).toEqual(["dark", "dark"]);
    chooseTheme("system");
    expect([savedTheme(), localStorage.getItem("theme")]).toEqual(["system", null]);
  });

  it("follows the system when that is the choice", () => {
    system(true);
    chooseTheme("system");
    expect(root.classList.contains("dark")).toBe(true);
  });

  it("fades the page as one, holding other transitions still until the fade ends", async () => {
    const { start, finish } = transitions();
    chooseTheme("dark");
    expect(start).toHaveBeenCalledOnce();
    expect(state()).toEqual([true, true]);
    finish[0]!();
    await settle();
    expect(state()).toEqual([true, false]);
  });

  it("leaves them held for a second switch that overtakes the first", async () => {
    const { finish } = transitions();
    chooseTheme("dark");
    chooseTheme("light");
    finish[0]!();
    await settle();
    expect(state()).toEqual([false, true]);
    finish[1]!();
    await settle();
    expect(state()).toEqual([false, false]);
  });

  it("changes nothing when the page already looks that way", () => {
    const { start } = transitions();
    chooseTheme("light");
    expect(start).not.toHaveBeenCalled();
    expect(state()).toEqual([false, false]);
  });

  it("takes every color's time from one variable, so none is set beside it", () => {
    const folders = [
      ...["", "partials", "partials/trial_viewer"].map((folder) => resolve(TEMPLATES_DIR, folder)),
      resolve(import.meta.dirname, "../../styles"),
    ];
    const files = folders.flatMap((folder) =>
      readdirSync(folder)
        .filter((name) => /\.(html|css)$/.test(name))
        .map((name) => join(folder, name)),
    );
    // a class list that fades colors and also times itself, or a stylesheet's color transition with a time of its own
    const ownTiming = /transition-colors[^"';\n]*duration-\d|transition:[^;\n]*\b(?:background(?:-color)?|color|border-color) [\d.]+m?s/;
    const found = files.filter((file) => ownTiming.test(readFileSync(file, "utf-8")));
    expect(files.length).toBeGreaterThan(10);
    expect(found).toEqual([]);
  });

  it("switches at once for someone who asks for less motion", () => {
    system(false, true);
    const { start } = transitions();
    chooseTheme("dark");
    expect(start).not.toHaveBeenCalled();
    expect(root.classList.contains("dark")).toBe(true);
  });
});
