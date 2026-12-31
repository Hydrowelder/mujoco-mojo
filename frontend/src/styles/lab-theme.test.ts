// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// the Signal Lab's canvas follows the theme: its tokens have a color for each
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { describe, expect, it } from "vitest";

import { LAB_CATALOG } from "../lib/generated/catalog.generated";

const read = (path: string): string => readFileSync(resolve(import.meta.dirname, path), "utf-8");

const theme = read("theme.css");
const editor = read("lab-editor.css");
const darkAt = theme.indexOf("\n.dark {");
const tokens = (css: string): string[] => [...css.matchAll(/--color-(node-[a-z-]+):/g)].map((found) => found[1]!);
const light = tokens(theme.slice(0, darkAt));
const dark = tokens(theme.slice(darkAt));

describe("the Lab's theme tokens", () => {
  it("has a dark color for every light one", () => {
    expect([...dark].sort()).toEqual([...light].sort());
  });

  it("defines every token the editor's stylesheet names", () => {
    const named = [...editor.matchAll(/var\(--color-(node-[a-z-]+)\)/g)].map((found) => found[1]!);

    expect(named.length).toBeGreaterThan(0);
    expect(named.filter((name) => !light.includes(name))).toEqual([]);
  });

  it("has a color for every kind of node, and for one with something wrong", () => {
    const named = [...LAB_CATALOG.map((spec) => `node-${spec.tone}`), "node-warn"];

    expect(named.filter((name) => !light.includes(name))).toEqual([]);
  });
});
