// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// where things are on the canvas. every part of a node has a set height, so ports and wires are worked out from
// the graph alone and nothing has to be measured on the page

import { wrapText } from "../../shared/signal-description";
import { textOf, type NodeSpec, type SettingSpec } from "./catalog";
import type { LabNodeJson } from "./graph";

// LiteGraph's sizes, so that a saved lab looks as it did
export const TITLE = 30;
export const SLOT = 20;
export const ROW = 24;
export const LINE = 14;
export const PAD = 6;
// how far in from a node's side a port's middle is
export const PORT_INSET = 10;
export const COLLAPSED = 140;
export const PLOT = 200;
export const NOTE_ROOM = 80;
// a monospace character of a node's text
const CHAR = 6;
const DESCRIPTION_LINES = 3;

export type Point = [number, number];

export interface Box {
  x: number;
  y: number;
  width: number;
  height: number;
}

export type LineTone = "warn" | "detail" | "note" | "hint";

export interface NodeLine {
  text: string;
  tone: LineTone;
}

// what a node shows besides its ports and settings
export interface NodeExtras {
  // the description of the signal a node reads
  description?: string;
  lines?: NodeLine[];
  // the buttons showing now, by action
  buttons?: string[];
  // how tall a note's words are on the page
  body?: number;
  // a group shows none of the settings its node type has
  group?: boolean;
}

export interface NodeLayout {
  width: number;
  // below the title bar
  height: number;
  settings: SettingSpec[];
  description: string[];
}

// how wide the longest text a node holds needs it to be
function textWidth(node: LabNodeJson, spec: NodeSpec): number {
  let longest = 0;
  for (const setting of spec.settings) {
    if (setting.widget === "hidden" || setting.widget === "choice" || setting.widget === "number") continue;
    longest = Math.max(longest, textOf(node.properties?.[setting.name]).length);
  }
  if (spec.settings.some((s) => s.widget === "template")) {
    for (const slot of [...(node.inputs ?? []), ...(node.outputs ?? [])]) longest = Math.max(longest, slot.name.length);
  }
  return longest * 7 + 90;
}

export function layoutNode(node: LabNodeJson, spec: NodeSpec, extras: NodeExtras = {}): NodeLayout {
  const settings = extras.group ? [] : spec.settings.filter((s) => s.widget !== "hidden");
  // a width the user dragged to wins, so a long name does not hold a node open
  const dragged = Number(node.flags?.["width"]) || 0;
  const width = dragged
    ? Math.max(spec.width, dragged)
    : Math.max(node.size?.[0] ?? 0, spec.width, textWidth(node, spec));
  const description = extras.description
    ? wrapText(extras.description, Math.floor((width - 32) / CHAR), DESCRIPTION_LINES)
    : [];
  const ports = Math.max(node.inputs?.length ?? 0, node.outputs?.length ?? 0);
  const rows = settings.length + (extras.buttons?.length ?? 0);
  let height =
    ports * SLOT + PAD + rows * ROW + description.length * LINE + (extras.lines?.length ?? 0) * LINE + PAD;
  // a plot and a note's words take what room is left, and keep a height the user dragged out
  if (spec.actions.includes("expand")) height = Math.max(node.size?.[1] ?? 0, height + PLOT);
  if (spec.actions.includes("edit_note")) {
    height = Math.max(node.size?.[1] ?? 0, height + Math.max(extras.body ?? 0, NOTE_ROOM));
  }
  height = Math.max(height, Number(node.flags?.["height"]) || 0);
  return { width, height, settings, description };
}

export const FRAME_MIN_WIDTH = 140;
export const FRAME_MIN_HEIGHT = 80;
// a frame's title text, in graph units, as LiteGraph saves it
export const FRAME_FONT = 24;
export const FRAME_FONT_MIN = 8;
export const FRAME_FONT_MAX = 96;

export const frameFont = (frame: { font_size?: number }): number => frame.font_size ?? FRAME_FONT;
// how tall a frame's title is, which grows with its text
export const frameHead = (font: number): number => Math.max(TITLE, Math.round(font * 1.25));

export const collapsed = (node: LabNodeJson): boolean => !!node.flags?.["collapsed"];

// a node with its title bar
export function nodeBox(node: LabNodeJson): Box {
  const [width, height] = node.size ?? [200, 55];
  return {
    x: node.pos[0],
    y: node.pos[1] - TITLE,
    width: collapsed(node) ? COLLAPSED : width,
    height: TITLE + (collapsed(node) ? 0 : height),
  };
}

export function portPosition(node: LabNodeJson, side: "input" | "output", slot: number): Point {
  const [x, y] = node.pos;
  if (collapsed(node)) return [side === "input" ? x : x + COLLAPSED, y - TITLE / 2];
  const width = node.size?.[0] ?? 200;
  return [side === "input" ? x + PORT_INSET : x + width - PORT_INSET, y + (slot + 0.7) * SLOT];
}

// the two points that bend a wire, which leaves a node sideways
function bend(a: Point, b: Point): [Point, Point] {
  const reach = Math.hypot(b[0] - a[0], b[1] - a[1]) * 0.25;
  return [
    [a[0] + reach, a[1]],
    [b[0] - reach, b[1]],
  ];
}

export function wirePoint(a: Point, b: Point, t: number): Point {
  const [c, d] = bend(a, b);
  const u = 1 - t;
  const at = (i: 0 | 1) => u * u * u * a[i] + 3 * u * u * t * c[i] + 3 * u * t * t * d[i] + t * t * t * b[i];
  return [at(0), at(1)];
}

export function wirePath(a: Point, b: Point): string {
  const [c, d] = bend(a, b);
  return `M ${a[0]} ${a[1]} C ${c[0]} ${c[1]}, ${d[0]} ${d[1]}, ${b[0]} ${b[1]}`;
}

export const inside = (point: Point, box: Box): boolean =>
  point[0] >= box.x && point[0] <= box.x + box.width && point[1] >= box.y && point[1] <= box.y + box.height;

export const overlaps = (a: Box, b: Box): boolean =>
  a.x < b.x + b.width && b.x < a.x + a.width && a.y < b.y + b.height && b.y < a.y + a.height;

// the box two corners of a drag make
export const boxBetween = (a: Point, b: Point): Box => ({
  x: Math.min(a[0], b[0]),
  y: Math.min(a[1], b[1]),
  width: Math.abs(a[0] - b[0]),
  height: Math.abs(a[1] - b[1]),
});

export function boundsOf(boxes: Box[]): Box | null {
  if (!boxes.length) return null;
  const x = Math.min(...boxes.map((b) => b.x));
  const y = Math.min(...boxes.map((b) => b.y));
  return {
    x,
    y,
    width: Math.max(...boxes.map((b) => b.x + b.width)) - x,
    height: Math.max(...boxes.map((b) => b.y + b.height)) - y,
  };
}
