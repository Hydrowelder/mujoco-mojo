// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// what the Signal Lab says about a node the pointer rests on: what it does, what it takes and what each of its settings is

import type { AlpineMagics } from "../../../types/global";
import { inputNames, type LabNodeInfo } from "./picker";

// the node the pointer is on, as the page sends it. `held` is how many nodes a group holds
export interface HoveredNode {
  type: string;
  title: string;
  desc?: string;
  properties: Record<string, unknown>;
  held?: number;
  x: number;
  y: number;
}

export interface HoverSetting {
  name: string;
  value: string;
  description: string;
  // what the chosen value does, for a setting that takes one of several
  choice: string;
}

export interface HoverInfo {
  title: string;
  description: string;
  inputs: string;
  settings: HoverSetting[];
}

export function showValue(value: unknown): string {
  if (value === null || value === undefined) return "not set";
  if (value === "") return "empty";
  return typeof value === "string" ? value : JSON.stringify(value);
}

// the information for a node, or null when there is nothing to say
export function hoverInfo(node: HoveredNode, catalog: LabNodeInfo[]): HoverInfo | null {
  const info = catalog.find((n) => n.type === node.type);
  if (node.held !== undefined) {
    const count = node.held === 1 ? "1 node" : `${node.held} nodes`;
    return {
      title: node.title,
      description: `A group of ${count}, saved in this lab. Press Ungroup, or Ctrl+Shift+G, to edit them.`,
      inputs: info ? inputNames(info) : "",
      settings: [],
    };
  }
  const description = info?.description ?? node.desc ?? "";
  if (!description) return null;
  return {
    title: node.title,
    description,
    inputs: info ? inputNames(info) : "",
    settings: (info?.settings ?? []).map((setting) => {
      const value = node.properties[setting.name] ?? setting.default;
      return {
        name: setting.name,
        value: showValue(value),
        description: setting.description,
        choice: setting.choice_docs[String(value)] ?? "",
      };
    }),
  };
}

export interface Box {
  left: number;
  top: number;
  right: number;
  bottom: number;
}

export interface TipPlace {
  left: number;
  top: number;
  // set only when neither side has room for the whole note, which then scrolls
  maxHeight: number | null;
}

const TIP_GAP = 16;
const TIP_MARGIN = 8;

// beside the pointer, on the other side of it when the note would pass an edge of `bounds`
export function placeTip(
  point: { x: number; y: number },
  size: { width: number; height: number },
  bounds: Box,
  gap = TIP_GAP,
  margin = TIP_MARGIN,
): TipPlace {
  const low = bounds.left + margin;
  const high = bounds.right - margin;
  let left = point.x + gap;
  if (left + size.width > high) left = point.x - gap - size.width;
  left = Math.max(low, Math.min(left, high - size.width));

  const below = bounds.bottom - margin - (point.y + gap);
  const above = point.y - gap - (bounds.top + margin);
  if (size.height <= below) return { left, top: point.y + gap, maxHeight: null };
  if (size.height <= above) return { left, top: point.y - gap - size.height, maxHeight: null };
  if (below >= above) return { left, top: point.y + gap, maxHeight: Math.max(0, below) };
  return { left, top: point.y - gap - above, maxHeight: Math.max(0, above) };
}

// how far to move a span so it sits between `low` and `high`, the far end giving way first if it fits neither
export function pushedBack(start: number, end: number, low: number, high: number): number {
  if (end > high) return Math.max(high - end, low - start);
  if (start < low) return low - start;
  return 0;
}

// the part of the window the Lab covers, read from the overlay the note is in, which leaves out a docked sidebar
export function labBounds(el: Element): Box {
  const overlay = el.closest("[data-tour-area='Signal Lab']")?.getBoundingClientRect();
  const width = document.documentElement.clientWidth || window.innerWidth;
  const height = document.documentElement.clientHeight || window.innerHeight;
  if (!overlay || overlay.width === 0) return { left: 0, top: 0, right: width, bottom: height };
  return {
    left: Math.max(0, overlay.left),
    top: Math.max(0, overlay.top),
    right: Math.min(width, overlay.right),
    bottom: Math.min(height, overlay.bottom),
  };
}

// the tooltip over the canvas
export function labHover() {
  return {
    info: null as HoverInfo | null,
    x: 0,
    y: 0,
    left: 0,
    top: 0,
    maxHeight: null as number | null,
    open: false,

    show(node: HoveredNode | null) {
      const info = node ? hoverInfo(node, window.mojoLabNodeList?.().flatMap((n) => (n.info ? [n.info] : [])) ?? []) : null;
      if (!node || !info) {
        this.hide();
        return;
      }
      this.info = info;
      this.x = node.x;
      this.y = node.y;
      this.maxHeight = null;
      // the note is measured once it holds this node's text
      void (this as unknown as AlpineMagics).$nextTick(() => this.place());
      this.open = true;
    },

    hide() {
      this.open = false;
    },

    place() {
      const el = (this as unknown as AlpineMagics).$el;
      const put = placeTip({ x: this.x, y: this.y }, { width: el.offsetWidth, height: el.offsetHeight }, labBounds(el));
      this.left = put.left;
      this.top = put.top;
      this.maxHeight = put.maxHeight;
      // whatever the arithmetic assumed about the page, the note is then moved by how far it really passes an edge
      void (this as unknown as AlpineMagics).$nextTick(() => this.settle());
    },

    settle() {
      const el = (this as unknown as AlpineMagics).$el;
      const box = el.getBoundingClientRect();
      if (box.width === 0) return;
      const bounds = labBounds(el);
      this.left += pushedBack(box.left, box.right, bounds.left + TIP_MARGIN, bounds.right - TIP_MARGIN);
      this.top += pushedBack(box.top, box.bottom, bounds.top + TIP_MARGIN, bounds.bottom - TIP_MARGIN);
    },

    get style(): string {
      const limit = this.maxHeight === null ? "" : `;max-height:${this.maxHeight}px`;
      return `left:${this.left}px;top:${this.top}px${limit}`;
    },
  };
}
