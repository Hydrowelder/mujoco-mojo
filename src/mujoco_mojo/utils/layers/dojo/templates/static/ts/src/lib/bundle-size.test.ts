import { existsSync, readFileSync } from "node:fs";
import { dirname, join, normalize, resolve } from "node:path";
import { gzipSync } from "node:zlib";

import { describe, expect, it } from "vitest";

// how much each page of the committed build downloads before it can run, gzipped as the Dojo sends it, so a
// dependency bump or an import that pulls a large library into a page fails here and not on a slow connection.
// a budget is the page's size when it was set plus some room: raise it on purpose, with the reason in the commit
const dist = resolve(import.meta.dirname, "../../../dist");

// the files each page's templates load (base.html, then the page's own), whose static imports are followed
const SHARED = ["main.css", "main.js", "sensai.js"];
const PAGES: Record<string, { files: string[]; budgetKb: number }> = {
  monitor: { files: [...SHARED, "monitor.js"], budgetKb: 640 },
  // raised from 200 for the input distributions section, whose chart still loads on first use, and from 210 for the
  // column tooltips, which show a description as markdown, and from 215 for SensAI putting a lab it built into the
  // Signal Lab's tabs from any page, from 218 for the Lab's link outline token in main.css, from 219 for the
  // layout the first paint takes before Alpine starts, and from 220 for the sidebars' entrance and copying a
  // notification, and from 221 for the data tables' resizable columns and the styles of rendered markdown,
  // which moved into main.css from the page's own html, and to 250 to leave room for ordinary changes
  "trial list": { files: [...SHARED, "mosaic.js"], budgetKb: 250 },
  "trial viewer": { files: [...SHARED, "trial-viewer.js"], budgetKb: 670 },
};

// the chunks a module imports statically (`import ... from "./x.js"`), which load with it. dynamic imports load
// later, on first use, so they are not counted
function staticImports(file: string): string[] {
  const source = readFileSync(join(dist, file), "utf-8");
  const found = source.matchAll(/(?:^|[;\s}])import\s*(?:[^"'();]*?from\s*)?["'](\.{1,2}\/[^"']+)["']/g);
  return [...found].map((m) => normalize(join(dirname(file), m[1]!)));
}

function pageFiles(entries: string[]): string[] {
  const seen = new Set<string>();
  const queue = [...entries];
  while (queue.length > 0) {
    const file = queue.pop()!;
    if (seen.has(file)) continue;
    seen.add(file);
    if (file.endsWith(".js") && !file.startsWith("vendored")) queue.push(...staticImports(file));
  }
  return [...seen];
}

const gzippedKb = (file: string): number => gzipSync(readFileSync(join(dist, file))).length / 1000;

describe("what each Dojo page downloads, gzipped", () => {
  for (const [page, { files, budgetKb }] of Object.entries(PAGES)) {
    it(`keeps the ${page} under ${budgetKb} kB`, () => {
      const loaded = pageFiles(files);
      const total = loaded.reduce((sum, file) => sum + gzippedKb(file), 0);
      expect(total, `${page} loads ${loaded.join(", ")}`).toBeLessThan(budgetKb);
    });
  }

  it("follows the shared chunks, so a library split out of a page still counts", () => {
    expect(pageFiles(["monitor.js"]).some((file) => file.startsWith("assets/"))).toBe(true);
  });

  // CodeMirror (a SensAI reply with code, the JSON editor, a signal's metadata) and the Signal Lab's editor are
  // fetched on their own (lib/codemirror-loader.ts, lib/lab-loader.ts): a static import of either brings it back
  it.each(Object.entries(PAGES))("loads neither CodeMirror nor the Lab's editor with the %s", (_, { files }) => {
    const loaded = pageFiles(files);
    for (const chunk of ["assets/codemirror.js", "assets/bridge.js"]) {
      expect(loaded).not.toContain(chunk);
      expect(existsSync(join(dist, chunk))).toBe(true);
    }
  });
});
