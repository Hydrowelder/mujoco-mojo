// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// panning and zooming. a view is saved as LiteGraph's is, where screen = (graph + offset) * scale

import { boundsOf, type Box, type Point } from "./geometry";

export interface View {
  scale: number;
  offset: Point;
}

export const MIN_SCALE = 0.1;
export const MAX_SCALE = 10;
const FIT_MARGIN = 60;

// the grid's finest spacing at full size, in graph units, which is also the step snapping goes by
export const GRID = 10;
// each level of the grid is this many of the one inside it
const GRID_GROWTH = 10;
// on screen, a level appears when its lines are this far apart and is at full strength by the second
const GRID_APPEARS = 4;
const GRID_FULL = 100;

export const snap = (value: number): number => Math.round(value / GRID) * GRID;

export interface GridLevel {
  // between its lines, in screen pixels
  spacing: number;
  // of its lines, from 0 to 1
  strength: number;
}

// the three levels of the grid that show at a scale, finest first. zooming out fades the finest away as a coarser one
// takes its place, and zooming in brings finer ones up, so there is a grid at any scale
export function gridLevels(scale: number): GridLevel[] {
  const unit = GRID * scale;
  const finest = unit * GRID_GROWTH ** Math.ceil(Math.log(GRID_APPEARS / unit) / Math.log(GRID_GROWTH));
  return [0, 1, 2].map((level) => {
    const spacing = finest * GRID_GROWTH ** level;
    const strength = Math.log(spacing / GRID_APPEARS) / Math.log(GRID_FULL / GRID_APPEARS);
    return { spacing, strength: Math.min(1, Math.max(0, strength)) };
  });
}

export const homeView = (): View => ({ scale: 1, offset: [0, 0] });

export const toGraph = (view: View, point: Point): Point => [
  point[0] / view.scale - view.offset[0],
  point[1] / view.scale - view.offset[1],
];

export const toScreen = (view: View, point: Point): Point => [
  (point[0] + view.offset[0]) * view.scale,
  (point[1] + view.offset[1]) * view.scale,
];

// moves the view by a distance on the screen
export const panBy = (view: View, dx: number, dy: number): View => ({
  scale: view.scale,
  offset: [view.offset[0] + dx / view.scale, view.offset[1] + dy / view.scale],
});

// zooms so that what is under `point` on the screen stays there
export function zoomAt(view: View, point: Point, factor: number): View {
  const scale = Math.min(MAX_SCALE, Math.max(MIN_SCALE, view.scale * factor));
  const held = toGraph(view, point);
  return { scale, offset: [point[0] / scale - held[0], point[1] / scale - held[1]] };
}

// puts a point of the graph in the middle of the canvas
export const centerOn = (view: View, point: Point, width: number, height: number): View => ({
  scale: view.scale,
  offset: [width / (2 * view.scale) - point[0], height / (2 * view.scale) - point[1]],
});

// every box in view, or the home view when there is none
export function fit(boxes: Box[], width: number, height: number, atMost = 2): View {
  const bounds = boundsOf(boxes);
  if (!bounds) return homeView();
  const scale = Math.min(
    Math.max(Math.min(width / (bounds.width + FIT_MARGIN * 2), height / (bounds.height + FIT_MARGIN * 2)), 0.2),
    atMost,
  );
  const middle: Point = [bounds.x + bounds.width / 2, bounds.y + bounds.height / 2];
  return centerOn({ scale, offset: [0, 0] }, middle, width, height);
}
