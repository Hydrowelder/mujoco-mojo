// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// plotly asks the browser how big the math it drew is, and some browsers answer with almost no width, so the legend
// sets its next entry on top of a formula (https://github.com/plotly/plotly.js/pull/7927). the size is in the SVG
// that MathJax made, so it is worked out from that

export interface Box {
  width: number;
  height: number;
  left: number;
  right: number;
  top: number;
  bottom: number;
}

// the part of plotly's drawing module that measures what it drew
export interface Drawing {
  bBox: (node: Element, ...rest: unknown[]) => Box;
}

export function sizeMathFromSvg(drawing: Drawing): void {
  const measure = drawing.bBox;
  drawing.bBox = (node, ...rest) => {
    const box = measure(node, ...rest);
    // plotly marks the group it puts a formula in
    if (node.getAttribute("data-math") !== "Y") return box;
    const svg = node.querySelector("svg");
    const [, , wide = 0, high = 0] = (svg?.getAttribute("viewBox") ?? "").split(/\s+/).map(Number);
    // plotly sets the height in pixels, and the drawing keeps the shape of its viewBox
    const height = Number(svg?.getAttribute("height"));
    if (!(wide > 0 && high > 0 && height > 0)) return box;
    const width = (wide * height) / high;
    return { ...box, width, height, right: box.left + width };
  };
}
