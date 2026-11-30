import { readFileSync, readdirSync } from "node:fs";
import { resolve } from "node:path";

import { describe, expect, it } from "vitest";

// what the committed build says of the third-party code it ships (thirdPartyLicenses() in vite.config.ts). the docs' About page
// includes this file, so it is also the page's section
const dist = resolve(import.meta.dirname, "../../../dist");
const text = readFileSync(resolve(dist, "THIRD_PARTY_LICENSES.md"), "utf-8");
const rows = text.match(/^\| \[.+$/gm) ?? [];

describe("THIRD_PARTY_LICENSES.md, the list of the packages whose code ships in dist/", () => {
  it("lists what the bundles hold", () => {
    for (const name of ["alpinejs", "plotly.js", "codemirror", "katex", "marked", "@jaames/iro"]) {
      expect(rows.some((row) => row.startsWith(`| [${name}](`))).toBe(true);
    }
  });

  it("lists what reaches dist/ without being bundled", () => {
    for (const name of ["litegraph.js", "@fontsource-variable/roboto", "tailwindcss"]) {
      expect(rows.some((row) => row.startsWith(`| [${name}](`))).toBe(true);
    }
  });

  it("links each package to its npm page at its version, which is where the MPL-2.0 iro.js has its source", () => {
    for (const row of rows) {
      expect(row).toMatch(/^\| \[(.+)\]\(https:\/\/www\.npmjs\.com\/package\/\1\/v\/([^)]+)\) +\| \2 +\| .+ \|$/);
    }
  });

  it("pads each column to its widest cell, so the table lines up in the file", () => {
    const table = text.match(/^\|.+$/gm) ?? [];
    expect(new Set(table.map((line) => line.length)).size).toBe(1);
  });

  it("has a license text, or a note that there is none, for each package in the table", () => {
    expect(text.match(/^\?\?\? quote "/gm)).toHaveLength(rows.length);
  });

  it("is the only license file, with no list of Vite's own left beside it", () => {
    expect(readdirSync(dist).filter((name) => /licen[cs]e/i.test(name))).toEqual(["THIRD_PARTY_LICENSES.md"]);
  });

  it("has no trailing spaces, which a whitespace hook would strip and leave the file differing from a fresh build", () => {
    expect(text).not.toMatch(/[ \t]$/m);
  });
});
