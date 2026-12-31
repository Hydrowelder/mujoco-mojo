// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// the page scrolls in the window, or in the body while a sidebar is docked on the right, so that
// the page's scrollbar stops at that sidebar (styles/main.css). these read and move whichever
// one it is, so nothing else has to know

export const PAGE_SCROLLS_ATTRIBUTE = "data-dock-right";

const inBody = (): boolean => document.documentElement.hasAttribute(PAGE_SCROLLS_ATTRIBUTE);

// the one of the two that is not scrolling is at zero
export const pageScrollX = (): number => window.scrollX + document.body.scrollLeft;
export const pageScrollY = (): number => window.scrollY + document.body.scrollTop;

export const pageScrollHeight = (): number => (inBody() ? document.body : document.documentElement).scrollHeight;

export function scrollPageTo(options: ScrollToOptions): void {
  if (inBody()) document.body.scrollTo(options);
  else window.scrollTo(options);
}

export function scrollPageBy(x: number, y: number): void {
  if (inBody()) document.body.scrollBy(x, y);
  else window.scrollBy(x, y);
}

// hands the scrolling from the window to the body or back, keeping the place
export function scrollPageInBody(on: boolean): void {
  if (on === inBody()) return;
  const place = { left: pageScrollX(), top: pageScrollY(), behavior: "instant" as const };
  // cleared first, as a box that stops scrolling can keep its offset
  scrollPageTo({ left: 0, top: 0, behavior: "instant" });
  document.documentElement.toggleAttribute(PAGE_SCROLLS_ATTRIBUTE, on);
  scrollPageTo(place);
}
