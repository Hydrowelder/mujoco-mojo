// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

import { readFileSync } from "node:fs";
import { join, resolve } from "node:path";

import { describe, expect, it } from "vitest";

import { TEMPLATES_DIR } from "../../test-paths";

// SensAI is a sidebar down the right of the window, the table of contents' counterpart on the left, and these are the
// parts of the markup and the styles it depends on, which nothing else would notice go wrong
const read = (name: string) => readFileSync(join(TEMPLATES_DIR, name), "utf-8");
const sensai = () => read("partials/_sensai.html");
const css = () => readFileSync(resolve(import.meta.dirname, "../../styles/main.css"), "utf-8");

// the tag that opens with `marker`, up to the end of its attributes
function tagWith(html: string, marker: string): string {
  const start = html.indexOf(marker);
  expect(start, marker).toBeGreaterThan(-1);
  return html.slice(html.lastIndexOf("<", start), html.indexOf(">", start) + 1);
}

describe("the SensAI sidebar's markup", () => {
  const panel = () => tagWith(sensai(), 'class="sensai-panel');

  it("is a panel the height of the window, on the right, and no longer a floating card", () => {
    expect(panel()).toContain("fixed inset-y-0 right-0");
    for (const gone of ["w-120", "h-160", "bottom-14", "origin-bottom-right", "rounded-xl", "overflow-hidden"]) {
      expect(panel(), gone).not.toContain(gone);
    }
  });

  // the question's fade (.sensai-question) ends in this color, so any other leaves a seam
  it("is the panel color the question fades into", () => {
    expect(panel()).toContain("bg-surface");
    expect(css()).toContain("var(--color-surface)");
  });

  // the one button opens and closes from the same corner, so the input area makes room beside itself and not below
  it("runs to the foot of the window, with the input area clear of the button's corner", () => {
    expect(panel()).not.toContain("pb-");
    expect(sensai()).toContain('class="arrive shrink-0 border-t border-subtle pt-2 pr-20 pb-0.5 pl-3"');
    // the box and both buttons that take its side are as tall as the SensAI button; the box only at least so
    expect(tagWith(sensai(), 'x-ref="inputArea"')).toContain("min-h-11");
    for (const marker of ['@click="send()"', '@click="stop()"', 'title="SensAI"']) {
      expect(tagWith(sensai(), marker), marker).toContain("h-11");
    }
    expect(tagWith(sensai(), 'title="SensAI"')).not.toContain("x-show");
    expect(tagWith(sensai(), 'title="SensAI"')).toContain('@click="toggle()"');
  });

  it("slides in from the right", () => {
    const html = sensai();
    expect(html).toContain('x-transition:enter-start="translate-x-full"');
    expect(html).toContain('x-transition:leave-end="translate-x-full"');
  });

  it("has a left edge to drag, which the keyboard can reach", () => {
    const edge = tagWith(sensai(), 'role="separator"');
    for (const part of ['tabindex="0"', "startResize($event)", "resetWidth()", "dock-edge"]) {
      expect(sensai(), part).toContain(part);
    }
    expect(edge).toContain('aria-orientation="vertical"');
    // the page's scrollbar is just past the edge, so the handle stays inside
    expect(edge).toContain("dock-edge-inside absolute inset-y-0 -left-px");
    // left grows a sidebar that is on the right
    expect(sensai()).toContain('@keydown.left.prevent="nudgeWidth(-1,');
    expect(sensai()).toContain('@keydown.right.prevent="nudgeWidth(1,');
  });

  it("shows the pin only while the sidebar is over the page, where a click elsewhere can close it", () => {
    expect(tagWith(sensai(), '@click="togglePin()"')).toContain('x-show="!beside"');
  });

  it("is the same markup for the two sidebars' edges", () => {
    expect(read("partials/_toc.html")).toContain("dock-edge");
    expect(css()).toContain(".dock-edge::after");
  });
});

describe("the SensAI sidebar's styles", () => {
  it("is sized from the variable it publishes as the room it takes, capped like the table of contents", () => {
    expect(css()).toContain("--sensai-room: min(var(--sensai-width), 50vw);");
    expect(css()).toMatch(/\.sensai-panel\s*\{\s*width: var\(--sensai-room\)/);
  });

  it("is what the trial viewer's plot follows when it opens, with the table of contents", () => {
    const chart = read("partials/trial_viewer/_chart.html");
    expect(chart).toContain("$watch('$store.dojo.sensaiDocked', () => refitMainPlot())");
    expect(chart).toContain("$watch('$store.dojo.tocDocked', () => refitMainPlot())");
  });
});
