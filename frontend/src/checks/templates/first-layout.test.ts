// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// @vitest-environment happy-dom
import { readFileSync } from "node:fs";
import { join } from "node:path";

import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { DEFAULT_OPEN_QUERY, DOCK_QUERY, OPEN_KEY } from "../../lib/sensai/chat";
import { SENSAI_WIDTH, TOC_WIDTH } from "../../lib/shell/sidebar-width";
import { COLLAPSED_KEY, FULLSCREEN_COLLAPSED_KEY, WIDE_QUERY } from "../../lib/shell/toc";
import { TEMPLATES_DIR } from "../../test-paths";

// the script base.html runs ahead of the first paint, which repeats what lib/shell/toc.ts and sensai.ts decide once they start
const base = readFileSync(join(TEMPLATES_DIR, "base.html"), "utf-8");
const script = /<script id="first-layout">([\s\S]*?)<\/script>/.exec(base)![1]!;

const root = document.documentElement;
const dock = (side: "left" | "right") => root.style.getPropertyValue(`--dock-${side}`);

// a window in which the queries for these widths match
function run(...matching: string[]) {
  vi.spyOn(window, "matchMedia").mockImplementation(
    (query) => ({ matches: matching.includes(query) }) as MediaQueryList,
  );
  // eslint-disable-next-line @typescript-eslint/no-implied-eval
  new Function(script)();
}

const desktop = [WIDE_QUERY, DOCK_QUERY, DEFAULT_OPEN_QUERY];

beforeEach(() => {
  localStorage.clear();
  root.removeAttribute("style");
  root.removeAttribute("data-dock-right");
  window.__mojoHasSections = true;
  window.__mojoHasLab = false;
  window.__mojoSensaiEnabled = true;
  window.__mojoSensaiLocal = true;
  window.__mojoDefaultToFullscreen = false;
});

afterEach(() => vi.restoreAllMocks());

describe("the layout of the first paint", () => {
  it("holds room for both sidebars on a first visit to a wide window", () => {
    run(...desktop);
    expect([dock("left"), dock("right")]).toEqual(["var(--toc-room)", "var(--sensai-room)"]);
    expect(root.hasAttribute("data-dock-right")).toBe(true);
  });

  it("holds none in a window too narrow to dock a sidebar", () => {
    run();
    expect([dock("left"), dock("right")]).toEqual(["", ""]);
  });

  it("holds none for a page without sections or a SensAI that is off", () => {
    window.__mojoHasSections = false;
    window.__mojoSensaiEnabled = false;
    run(...desktop);
    expect([dock("left"), dock("right")]).toEqual(["", ""]);
  });

  it("goes by what was saved", () => {
    localStorage.setItem(COLLAPSED_KEY, "1");
    localStorage.setItem(OPEN_KEY, "0");
    run(...desktop);
    expect([dock("left"), dock("right")]).toEqual(["", ""]);
  });

  it("holds no room for the table of contents when the Signal Lab will cover the page", () => {
    window.__mojoHasLab = true;
    localStorage.setItem("mojo:lab:open", "1");
    run(...desktop);
    expect([dock("left"), dock("right")]).toEqual(["", "var(--sensai-room)"]);
    expect(window.__mojoPageCovered).toBe(true);
  });

  it("reads the fullscreen choice for a fullscreen page", () => {
    window.__mojoDefaultToFullscreen = true;
    localStorage.setItem(FULLSCREEN_COLLAPSED_KEY, "1");
    run(...desktop);
    expect(dock("left")).toBe("");
    expect(window.__mojoFullscreen).toBe(true);
  });

  it("does not open SensAI unasked for a browser on another machine", () => {
    window.__mojoSensaiLocal = false;
    run(...desktop);
    expect(dock("right")).toBe("");
  });

  it("draws the frame of each sidebar it holds room for, and no other", () => {
    const partial = readFileSync(join(TEMPLATES_DIR, "partials/_sidebar_frames.html"), "utf-8");
    document.body.innerHTML = [...partial.matchAll(/data-sidebar-frame="(\w+)"/g)]
      .map((found) => `<div data-sidebar-frame="${found[1]}"></div>`)
      .join("");
    localStorage.setItem(OPEN_KEY, "0");
    run(...desktop);
    // codeql[js/bad-tag-filter] pulls the one script out of the Dojo's own template, filtering nothing
    new Function(/<script>([\s\S]*?)<\/script>/.exec(partial)![1]!)(); // eslint-disable-line @typescript-eslint/no-implied-eval
    const left = [...document.querySelectorAll<HTMLElement>("[data-sidebar-frame]")];
    expect(left.map((frame) => frame.dataset["sidebarFrame"])).toEqual(["left"]);
  });

  it("sets the saved widths", () => {
    localStorage.setItem(TOC_WIDTH.key, "200");
    localStorage.setItem(SENSAI_WIDTH.key, "500");
    run(...desktop);
    expect(root.style.getPropertyValue(TOC_WIDTH.variable)).toBe("200px");
    expect(root.style.getPropertyValue(SENSAI_WIDTH.variable)).toBe("500px");
  });
});
