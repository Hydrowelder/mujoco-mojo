// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// a small map of the whole lab in a corner of the canvas: its nodes and frames, what of them is on screen, and the
// zoom. pressing or dragging on it goes there

import { boundsOf, type Box, type Point } from "./geometry";

export const MAP_WIDTH = 200;
export const MAP_HEIGHT = 140;
// room left around what is mapped, in map pixels
const MARGIN = 8;
const STORE_KEY = "mojo-lab-minimap";
const SVG = "http://www.w3.org/2000/svg";

export interface MapItem {
  box: Box;
  color: string;
  kind: "node" | "frame";
  selected: boolean;
  // has an error or a warning, which its outline shows
  warning?: boolean;
  // pointed out by Find, which rings it
  found?: boolean;
}

// how far out from its node the ring of a found one is drawn, in map pixels
const RING = 4;

// a point of the graph is at `point * scale + offset` on the map
export interface MapFit {
  scale: number;
  offset: Point;
}

// centers everything in the map, as large as it goes
export function mapFit(boxes: Box[], width = MAP_WIDTH, height = MAP_HEIGHT): MapFit {
  const all = boundsOf(boxes) ?? { x: 0, y: 0, width: 1, height: 1 };
  const scale = Math.min((width - MARGIN * 2) / (all.width || 1), (height - MARGIN * 2) / (all.height || 1));
  return {
    scale,
    offset: [(width - all.width * scale) / 2 - all.x * scale, (height - all.height * scale) / 2 - all.y * scale],
  };
}

export interface MapHandlers {
  // centers the view on a point of the graph
  travel(point: Point): void;
  // zooms about a point of the graph
  zoom(factor: number, at: Point): void;
}

export function labMinimap(handlers: MapHandlers) {
  const el = document.createElement("div");
  el.className = "lab-minimap";
  el.hidden = true;
  el.dataset["tour"] = "Minimap";
  el.dataset["about"] = "Shows the whole lab and what of it is on screen; press or drag to go there";
  const svg = document.createElementNS(SVG, "svg");
  svg.setAttribute("viewBox", `0 0 ${MAP_WIDTH} ${MAP_HEIGHT}`);
  svg.setAttribute("width", String(MAP_WIDTH));
  svg.setAttribute("height", String(MAP_HEIGHT));
  const zoom = document.createElement("span");
  zoom.className = "lab-map-zoom";
  el.append(svg, zoom);

  let shown = localStorage.getItem(STORE_KEY) !== "false";
  let fit: MapFit = mapFit([]);
  // the map stays as it was for the length of a drag or a scroll, or going past the lab would rescale it under
  // the pointer
  let dragging = false;
  let scrolled = false;
  let last: { items: MapItem[]; seen: Box; scale: number } | null = null;

  function rect(box: Box, className: string, color?: string): SVGRectElement {
    const made = document.createElementNS(SVG, "rect");
    made.setAttribute("class", className);
    made.setAttribute("x", String(box.x * fit.scale + fit.offset[0]));
    made.setAttribute("y", String(box.y * fit.scale + fit.offset[1]));
    made.setAttribute("width", String(box.width * fit.scale));
    made.setAttribute("height", String(box.height * fit.scale));
    if (color) made.style.fill = color;
    return made;
  }

  function redraw(): void {
    el.hidden = !shown || !last?.items.length;
    if (el.hidden || !last) return;
    const { items, seen, scale } = last;
    if (!dragging && !scrolled) fit = mapFit([...items.map((item) => item.box), seen]);
    const drawn = items.map((item) => {
      const marks = `${item.selected ? " lab-map-selected" : ""}${item.warning ? " lab-map-warning" : ""}`;
      return rect(item.box, `lab-map-${item.kind}${marks}`, item.color);
    });
    const rings = items.flatMap((item) => {
      if (!item.found) return [];
      const out = RING / fit.scale;
      const { x, y, width, height } = item.box;
      return [rect({ x: x - out, y: y - out, width: width + out * 2, height: height + out * 2 }, "lab-map-found")];
    });
    svg.replaceChildren(...drawn, rect(seen, "lab-map-view"), ...rings);
    zoom.textContent = `${Math.round(scale * 100)}%`;
  }

  // the point of the graph under the pointer
  function pointed(event: MouseEvent): Point {
    const from = svg.getBoundingClientRect();
    return [
      (event.clientX - from.left - fit.offset[0]) / fit.scale,
      (event.clientY - from.top - fit.offset[1]) / fit.scale,
    ];
  }

  const go = (event: PointerEvent) => handlers.travel(pointed(event));

  // what is done on the map is not done to the canvas under it
  el.addEventListener("pointerdown", (event) => {
    event.stopPropagation();
    event.preventDefault();
    if (event.button !== 0) return;
    el.setPointerCapture?.(event.pointerId);
    dragging = true;
    go(event);
  });
  el.addEventListener("pointermove", (event) => {
    event.stopPropagation();
    if (dragging) go(event);
  });
  for (const type of ["pointerup", "pointercancel"] as const) {
    el.addEventListener(type, (event) => {
      event.stopPropagation();
      dragging = false;
      redraw();
    });
  }
  for (const type of ["click", "dblclick", "contextmenu"] as const) {
    el.addEventListener(type, (event) => {
      event.stopPropagation();
      event.preventDefault();
    });
  }
  el.addEventListener("wheel", (event) => {
    event.stopPropagation();
    event.preventDefault();
    const at = pointed(event);
    scrolled = true;
    handlers.zoom(Math.exp(-event.deltaY * 0.0015), at);
  });
  el.addEventListener("pointerleave", () => {
    scrolled = false;
    redraw();
  });

  return {
    el,
    draw(items: MapItem[], seen: Box, scale: number): void {
      last = { items, seen, scale };
      redraw();
    },
    shown: () => shown,
    show(on: boolean): void {
      shown = on;
      localStorage.setItem(STORE_KEY, String(on));
      redraw();
    },
  };
}
