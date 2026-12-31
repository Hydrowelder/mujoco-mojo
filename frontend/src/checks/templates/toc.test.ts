// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

import { readFileSync, readdirSync } from "node:fs";
import { join, resolve } from "node:path";

import { describe, expect, it } from "vitest";

import { MIN_SECTIONS, REVEAL_EVENT } from "../../lib/shell/toc";
import { TEMPLATES_DIR as root } from "../../test-paths";

const templates = ["", "partials", "partials/trial_viewer"].flatMap((folder) =>
  readdirSync(join(root, folder))
    .filter((name) => name.endsWith(".html"))
    .map((name) => join(folder, name)),
);
const read = (name: string) => readFileSync(join(root, name), "utf-8");

// the opening tag of every element marked as a section. no attribute of one has a `<`, so the tag starts at the
// last `<` before the mark
function sections(template: string): { title: string; tag: string; after: string }[] {
  return [...template.matchAll(/\sdata-toc="([^"]*)"/g)].map((found) => {
    const start = template.lastIndexOf("<", found.index);
    const after = template.slice(start, start + 1500);
    // the tag ends at the first `>` outside a quoted attribute
    const tag = /^(?:"[^"]*"|'[^']*'|[^>"'])*>/.exec(after)?.[0] ?? "";
    return { title: found[1]!, tag, after };
  });
}

const marked = templates.map((name) => ({ name, sections: sections(read(name)) })).filter((t) => t.sections.length > 0);

describe("the sections the table of contents lists", () => {
  it("covers the Monitor, the trial list and the trial viewer", () => {
    for (const page of ["monitor.html", "mosaic.html"]) {
      expect(marked.find((t) => t.name === page)?.sections.length).toBeGreaterThanOrEqual(MIN_SECTIONS);
    }
    const viewer = marked.filter((t) => t.name.startsWith("partials/trial_viewer")).flatMap((t) => t.sections);
    expect(viewer.map((s) => s.title).sort()).toEqual(
      ["Animation", "Configuration", "Distributions", "Logs", "Plot", "Trial Execution"].sort(),
    );
  });

  it("gives every section a name of its own on its page", () => {
    const viewer = marked.filter((t) => t.name.startsWith("partials/trial_viewer")).flatMap((t) => t.sections);
    for (const found of [viewer, ...marked.map((t) => t.sections)]) {
      const titles = found.map((s) => s.title);
      expect(titles.every(Boolean)).toBe(true);
      expect(new Set(titles).size).toBe(titles.length);
    }
  });

  it("heads the sidebar with the name of each page that has sections", () => {
    const names = { "monitor.html": "Monitor", "mosaic.html": "Mosaic", "trial_viewer.html": "Trial Viewer" };
    for (const [page, name] of Object.entries(names)) expect(read(page)).toContain(`{% set page_name = "${name}" %}`);
    expect(read("partials/_toc.html")).toContain("{{ page_name");
  });

  const css = () => readFileSync(resolve(import.meta.dirname, "../../styles/main.css"), "utf-8");

  // the width is one variable, so the sidebar and the room it publishes to the page cannot disagree
  it("sizes the sidebar from the variable it publishes as the room it takes", () => {
    expect(css()).toContain("--toc-room: min(var(--toc-width), 50vw);");
    expect(css()).toMatch(/\.toc-nav\s*\{\s*width: var\(--toc-room\)/);
    const toc = read("partials/_toc.html");
    expect(toc).toContain("toc-nav");
    expect(toc).not.toMatch(/\bw-48\b/);
  });

  // a fullscreen page is `w-full`, which a left margin would push past the window's edge
  it("gives a fullscreen page exactly the room a sidebar takes, and lets it fill what is left", () => {
    expect(css()).toMatch(/\[data-dock-room\]\s*\{\s*width: auto;\s*margin-left: var\(--dock-left, 0px\);\s*margin-right: 0;/);
    expect(read("base.html")).toContain("w-full");
  });

  // opening a sidebar must not move a page that already has the room, which is what max() against the sidebar is for
  it("moves a centered page only as far as a sidebar would overlap it", () => {
    const rule = css().match(/\[data-dock-room="centered"\]\s*\{[^}]*\}/)?.[0] ?? "";
    expect(rule).toMatch(/--page-left: max\(\s*var\(--dock-left, 0px\),\s*min\(/);
    // the body ends at a right sidebar, so its width plus the sidebar's is the window's
    expect(rule).toContain("calc((100% + var(--dock-right, 0px) - var(--page-width)) / 2), calc(100% - var(--page-width))");
    expect(rule).toContain("margin-left: var(--page-left)");
    expect(rule).toContain("max-width: min(var(--page-width), calc(100% - var(--page-left)))");
    expect(css()).toContain("--page-width: 72rem;");
  });

  // between two sidebars both layouts are as wide as each other, so a padding of one alone would show
  it("pads the page the same in either layout", () => {
    expect(read("base.html")).not.toMatch(/data-\[dock-room=\w+\]:p[xytrbl]?-/);
  });

  // the page's scrollbar then stands at the sidebar's edge, not under the sidebar's own
  it("scrolls the body, ending at a sidebar on the right", () => {
    const rule = css().match(/html\[data-dock-right\] body\s*\{[^}]*\}/)?.[0] ?? "";
    expect(rule).toContain("position: relative");
    expect(rule).toContain("height: 100dvh");
    expect(rule).toContain("margin-right: var(--dock-right, 0px)");
    expect(rule).toContain("overflow: auto");
  });

  // the page always says how it is laid out, so that a sidebar docked later finds it ready
  it("marks the header, the footer and the toast with how the page is laid out", () => {
    const bound = read("base.html").match(/:data-dock-room="([^"]+)"/g) ?? [];
    expect(bound).toHaveLength(3);
    for (const binding of bound) expect(binding).toBe(`:data-dock-room="$store.dojo.isFullscreen ? 'full' : 'centered'"`);
    expect(read("base.html")).not.toContain("data-toc-room");
  });

  it("has an edge to drag, which the keyboard can reach", () => {
    const toc = read("partials/_toc.html");
    expect(toc).toContain('role="separator"');
    expect(toc).toContain('tabindex="0"');
    for (const handler of ["startResize($event)", "resetWidth()", "nudgeWidth(-1,", "nudgeWidth(1,"]) {
      expect(toc, handler).toContain(handler);
    }
  });

  // a jump to a collapsed section would otherwise land on its closed header
  it("opens a collapsible section that is jumped to", () => {
    const collapsible = marked.flatMap((t) => t.sections).filter((s) => s.tag.includes("mojoExpander("));
    // five on the Monitor, five on the trial viewer and nine on the Mosaic
    expect(collapsible.length).toBe(19);
    for (const { tag } of collapsible) expect(tag, tag).toContain(`@${REVEAL_EVENT}="if (!open) toggle()"`);
  });

  it("gives every collapsible section a storage key of its own", () => {
    const keys = marked.flatMap((t) => t.sections).flatMap((s) => /mojoExpander\('([^']*)'\)/.exec(s.tag)?.[1] ?? []);
    expect(keys.length).toBe(19);
    expect(new Set(keys).size).toBe(keys.length);
  });

  // the space above a section is one class (styles/expander.css), so a page does not set its own or draw a divider
  it("spaces the Monitor's and the trial viewer's collapsible sections with `expander-section`", () => {
    const pages = marked.filter((t) => t.name === "monitor.html" || t.name.startsWith("partials/trial_viewer"));
    const collapsible = pages.flatMap((t) => t.sections).filter((s) => s.tag.includes("mojoExpander("));
    expect(collapsible.length).toBe(10);
    for (const { tag } of collapsible) expect(tag, tag).toContain("expander-section");
    for (const { name } of pages) expect(read(name), name).not.toContain("border-t border-line");
  });

  // the sidebar draws the icon a section does, read from the page, so a section without one leaves a gap in its list
  it("gives every section an icon, from its header or on the section itself", () => {
    for (const { title, tag, after } of marked.flatMap((t) => t.sections)) {
      expect(tag.includes("data-toc-icon") || /\sicon="M[^"]+"/.test(after), title).toBe(true);
    }
  });
});
