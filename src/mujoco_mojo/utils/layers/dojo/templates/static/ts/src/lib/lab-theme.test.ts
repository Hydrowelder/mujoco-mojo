// the Signal Lab's canvas follows the theme: its tokens have a color for each, and the
// committed LiteGraph reads its settings where it used to have two colors of its own
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { describe, expect, it } from "vitest";

const read = (path: string): string => readFileSync(resolve(import.meta.dirname, path), "utf-8");

const theme = read("../styles/theme.css");
const lab = read("../../../../partials/trial_viewer/_signal_lab.html");
const darkAt = theme.indexOf("\n.dark {");
const tokens = (css: string): string[] => [...css.matchAll(/--color-(node-[a-z-]+):/g)].map((found) => found[1]!);
const light = tokens(theme.slice(0, darkAt));
const dark = tokens(theme.slice(darkAt));

// the dark theme keeps LiteGraph's own canvas, so these are only read in the light one
const LIGHT_ONLY = ["node-canvas", "node-grid", "node-grid-major"];

describe("the Lab's theme tokens", () => {
  it("has a dark color for every light one", () => {
    expect([...dark].sort()).toEqual(light.filter((name) => !LIGHT_ONLY.includes(name)).sort());
  });

  it("defines every token the Lab's template names", () => {
    const named = [...lab.matchAll(/"(node-[a-z-]+)"/g)].map((found) => found[1]!);
    expect(named.length).toBeGreaterThan(0);
    expect(named.filter((name) => !light.includes(name))).toEqual([]);
  });
});

describe("the committed LiteGraph", () => {
  const litegraph = read("../../../dist/vendored/litegraph.js");

  it("fills a button widget with the widget color", () => {
    expect(litegraph).toMatch(/ctx\.strokeStyle = outline_color;\s*ctx\.fillStyle = background_color;/);
  });

  it("outlines a link with the theme's link border color", () => {
    expect(litegraph).toMatch(/LiteGraph\.LINK_BORDER_COLOR;\s*ctx\.stroke\(\);/);
  });

  it("draws the links of the selected node in the theme's highlight color", () => {
    expect(litegraph).toMatch(/highlighted_links\[link\.id\]\) \{\s*color = LiteGraph\.LINK_HIGHLIGHT_COLOR;/);
  });

  it("outlines a drag selection with the node outline color", () => {
    expect(litegraph).toMatch(/LiteGraph\.NODE_BOX_OUTLINE_COLOR;\s*ctx\.strokeRect\(\s*this\.dragging_rectangle/);
  });
});
