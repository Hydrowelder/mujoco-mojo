// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// a sidebar docked beside the page tells the page how much room it takes, and the page keeps clear of it
// (`[data-dock-room]` in styles/main.css, on the header and the footer, which base.html marks as `centered` or, in
// fullscreen, `full`). a centered page stays where it is while its own margin has room and only moves as far as it has
// to; a fullscreen page gives up exactly the sidebar's width.
//
// each side has one variable, `--dock-left` and `--dock-right`, on the root element. a sidebar sets it to a CSS length,
// which is usually the variable that sizes it (`var(--toc-room)`) so that a drag on its edge needs no more than that,
// and removes it when it is closed or not beside the page
//
// with a sidebar on the right the body scrolls in place of the window (lib/shell/page-scroll.ts), so that the page's
// scrollbar is at that sidebar's edge and not behind it

import { scrollPageInBody } from "./page-scroll";

export type DockSide = "left" | "right";

export const dockVariable = (side: DockSide): string => `--dock-${side}`;

// plots follow only the window's width, so a page that changed its own is announced as a resize, a frame later so the
// page has its new one
export function announceResize(): void {
  requestAnimationFrame(() => window.dispatchEvent(new Event("resize")));
}

// reserves `width` (a CSS length) down one side of the page, or gives the room back with null
export function setDock(side: DockSide, width: string | null): void {
  const style = document.documentElement.style;
  if (width === null) style.removeProperty(dockVariable(side));
  else style.setProperty(dockVariable(side), width);
  if (side === "right") scrollPageInBody(width !== null);
}
