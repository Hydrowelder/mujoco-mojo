import { readFileSync, readdirSync } from "node:fs";
import { join, resolve } from "node:path";

import { describe, expect, it } from "vitest";

import { MIN_SECTIONS, REVEAL_EVENT } from "./lib/toc";

// the Jinja templates sit beside static/, not under it
const root = resolve(import.meta.dirname, "../../..");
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

  // a jump to a collapsed section would otherwise land on its closed header
  it("opens a collapsible section that is jumped to", () => {
    const collapsible = marked.flatMap((t) => t.sections).filter((s) => s.tag.includes("mojoExpander("));
    // five on the trial viewer and seven on the Mosaic
    expect(collapsible.length).toBe(12);
    for (const { tag } of collapsible) expect(tag, tag).toContain(`@${REVEAL_EVENT}="if (!open) toggle()"`);
  });

  it("gives every collapsible section a storage key of its own", () => {
    const keys = marked.flatMap((t) => t.sections).flatMap((s) => /mojoExpander\('([^']*)'\)/.exec(s.tag)?.[1] ?? []);
    expect(keys.length).toBe(12);
    expect(new Set(keys).size).toBe(keys.length);
  });
});
