// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { describe, expect, it } from "vitest";

const TOOLTIPS = readFileSync(resolve(import.meta.dirname, "tooltips.css"), "utf-8");

describe("a closed tooltip", () => {
  // Plotly gives its drag areas pointer-events: all, which an SVG element obeys even while hidden, so
  // the distribution chart's closed tooltip came back when the pointer crossed where it had been
  it("takes the pointer from its SVG elements until it is hovered itself", () => {
    expect(TOOLTIPS).toMatch(/&:not\(:hover\) svg \* \{\s*pointer-events: none !important;/);
  });
});
