// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// how wide a docked sidebar is, which the user sets by dragging its inner edge: the table of contents on the left
// (lib/shell/toc.ts) and SensAI on the right (sensai.ts). the width is a CSS variable on the root element that the sidebar
// and the room it asks of the page (lib/shell/dock.ts) both read, and is saved so it stays. with none saved the variable's
// own default in styles/main.css applies

import type { DockSide } from "./dock";

export interface SidebarWidth {
  // where the width is saved
  key: string;
  // the variable that carries it, on the root element
  variable: string;
  // the side of the window it is docked to, which is the way a drag on its edge grows it
  side: DockSide;
  // narrow enough to give the page most of the window, wide enough to be used
  min: number;
  // the most that is worth taking from the page
  max: number;
}

export const TOC_WIDTH: SidebarWidth = {
  key: "mojo-toc-width",
  variable: "--toc-width",
  side: "left",
  min: 160,
  max: 480,
};

export const SENSAI_WIDTH: SidebarWidth = {
  key: "mojo-sensai-width",
  variable: "--sensai-width",
  side: "right",
  min: 320,
  max: 720,
};

// the Signal Lab's saved labs (lib/lab/library/list.ts), inside the lab's own window and not docked beside the page
export const LAB_LIST_WIDTH: SidebarWidth = {
  key: "mojo-lab-list-width",
  variable: "--lab-list-width",
  side: "left",
  min: 200,
  max: 480,
};

// the names a template gives its resize handle
export const SIDEBAR_WIDTHS: Record<string, SidebarWidth> = {
  toc: TOC_WIDTH,
  sensai: SENSAI_WIDTH,
  lab: LAB_LIST_WIDTH,
};

// the most of a window a sidebar may take
export const MAX_SHARE = 0.5;

// what an arrow key moves the edge by
export const KEY_STEP = 16;

// a width within what the sidebar can be, in a window `viewport` pixels wide
export function clampWidth(spec: SidebarWidth, px: number, viewport: number): number {
  const max = Math.max(spec.min, Math.min(spec.max, viewport * MAX_SHARE));
  return Math.round(Math.min(max, Math.max(spec.min, px)));
}

// the width after the edge, grabbed at `startX` when the sidebar was `startWidth` wide, is dragged to `x`. the edge of
// a sidebar on the right grows it by moving left
export function widthAfterDrag(spec: SidebarWidth, startWidth: number, startX: number, x: number, viewport: number): number {
  const moved = spec.side === "left" ? x - startX : startX - x;
  return clampWidth(spec, startWidth + moved, viewport);
}

// the saved width, or null when none is saved or storage cannot be read
export function loadWidth(spec: SidebarWidth): number | null {
  try {
    const saved = Number(localStorage.getItem(spec.key));
    return Number.isFinite(saved) && saved > 0 ? saved : null;
  } catch {
    return null;
  }
}

export function saveWidth(spec: SidebarWidth, px: number | null): void {
  try {
    if (px === null) localStorage.removeItem(spec.key);
    else localStorage.setItem(spec.key, String(px));
  } catch {
    /* ignore */
  }
}

// puts the width where the styles read it: none is the default of main.css
export function applyWidth(spec: SidebarWidth, px: number | null): void {
  const style = document.documentElement.style;
  if (px === null) style.removeProperty(spec.variable);
  else style.setProperty(spec.variable, `${px}px`);
}

// a separator that takes focus is a control, and ARIA has it say where it stands, as a slider does. the sidebar's
// size is watched, so a drag, a key, a reset and the stylesheet's default all reach a screen reader
export function describeEdge(edge: HTMLElement, spec: SidebarWidth, cleanup: (undo: () => void) => void): void {
  const sidebar = edge.parentElement;
  if (!sidebar) return;
  const watch = new ResizeObserver(() => {
    const width = Math.round(sidebar.getBoundingClientRect().width);
    // a hidden sidebar has no width, and keeps what was last said
    if (!width) return;
    edge.setAttribute("aria-valuemin", String(spec.min));
    edge.setAttribute("aria-valuemax", String(clampWidth(spec, spec.max, window.innerWidth)));
    edge.setAttribute("aria-valuenow", String(width));
    edge.setAttribute("aria-valuetext", `${width} pixels wide`);
  });
  watch.observe(sidebar);
  cleanup(() => watch.disconnect());
}

// drags a sidebar's edge, which is the element the pointer went down on, a child of the sidebar. the pointer is captured, so
// the drag goes on over the page and past the window. `set` is given each width on the way and `done` is called once the
// edge is let go
export function dragEdge(spec: SidebarWidth, e: PointerEvent, set: (px: number) => void, done: () => void): void {
  const edge = e.currentTarget as HTMLElement;
  const startWidth = (edge.parentElement ?? edge).getBoundingClientRect().width;
  const startX = e.clientX;
  edge.setPointerCapture(e.pointerId);
  // a drag across the page's text would select it
  document.body.classList.add("select-none");
  const move = (ev: PointerEvent) => set(widthAfterDrag(spec, startWidth, startX, ev.clientX, window.innerWidth));
  const end = () => {
    edge.removeEventListener("pointermove", move);
    edge.removeEventListener("pointerup", end);
    edge.removeEventListener("pointercancel", end);
    document.body.classList.remove("select-none");
    done();
  };
  edge.addEventListener("pointermove", move);
  edge.addEventListener("pointerup", end);
  edge.addEventListener("pointercancel", end);
}
