// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// @vitest-environment happy-dom
import { readFileSync } from "fs";
import { resolve } from "path";
import { describe, expect, it } from "vitest";

import { sizeMathFromSvg, type Box, type Drawing } from "./plotly-math-size";

const MEASURED: Box = { width: 2, height: 3, left: 10, right: 12, top: 0, bottom: 3 };

// a stand-in for plotly's drawing module, which finds everything 2 wide
function patched(): Drawing {
  const drawing: Drawing = { bBox: () => ({ ...MEASURED }) };
  sizeMathFromSvg(drawing);
  return drawing;
}

function group(math: string, svg: string): Element {
  const g = document.createElement("g");
  g.setAttribute("data-math", math);
  g.innerHTML = svg;
  return g;
}

describe("sizeMathFromSvg", () => {
  it("gives a formula the width its viewBox has at the height it was given", () => {
    const box = patched().bBox(group("Y", '<svg viewBox="0 -800 8000 1000" height="20"></svg>'));
    expect(box).toEqual({ ...MEASURED, width: 160, height: 20, right: 170 });
  });

  it("leaves everything else as measured", () => {
    const { bBox } = patched();
    expect(bBox(group("N", '<svg viewBox="0 0 8000 1000" height="20"></svg>'))).toEqual(MEASURED);
    expect(bBox(group("Y", ""))).toEqual(MEASURED);
    expect(bBox(group("Y", '<svg viewBox="0 0 8000 1000"></svg>'))).toEqual(MEASURED);
  });

  it("still patches what plotly's legend measures math with", () => {
    const legend = readFileSync(resolve(import.meta.dirname, "../../../../node_modules/plotly.js/src/components/legend/draw.js"), "utf-8");
    expect(legend).toContain("Drawing.bBox(mathjaxNode)");
  });
});
