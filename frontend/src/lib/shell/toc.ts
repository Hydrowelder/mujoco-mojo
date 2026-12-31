// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// the table of contents (partials/_toc.html): a sidebar down the left of a page that lists the page's sections and
// jumps to one. a section is any element marked `data-toc="<its name>"`. the button back to the top of the page,
// beside the sidebar's own, lives here too.
//
// the sidebar sits beside the page, shown unless collapsed, and moves the page aside. fullscreen keeps its own saved
// choice, so it can be hidden there alone. only a narrow window has no width to give, so there it opens over the page

import type { DojoStore } from "../../models";
import type { AlpineMagics } from "../../types/global";
import { setDock } from "./dock";
import { isTextBox } from "./escape-guard";
import { pageScrollHeight, pageScrollY, scrollPageTo } from "./page-scroll";
import { loadFlag, saveFlag } from "../shared/stored-flag";
import { TOC_WIDTH, dragEdge } from "./sidebar-width";
import { KEY_STEP, applyWidth, clampWidth, loadWidth, saveWidth } from "./toc-width";

export const COLLAPSED_KEY = "mojo-toc-collapsed";

// the same choice while the page is fullscreen, where it is collapsed until the user opens it
export const FULLSCREEN_COLLAPSED_KEY = "mojo-toc-collapsed-fullscreen";

// a narrower window than this has no width to give a sidebar
export const WIDE_QUERY = "(min-width: 64rem)";

// a page with fewer sections than this has nothing to jump between, so it gets no table of contents
export const MIN_SECTIONS = 2;

// a section is being read once its top is within this many pixels of the top of the window
export const READING_LINE = 120;

// a page scrolled further than this many pixels offers a way back to its top
export const TOP_AFTER = 300;

// a little longer than a collapsed section takes to open (styles/expander.css)
export const REVEAL_MS = 250;

// sent to a section that is jumped to, so that a collapsed one can open
export const REVEAL_EVENT = "mojo-reveal";

// how far the window is scrolled, how far it can be, and how tall it is
export interface PageScroll {
  y: number;
  max: number;
  viewHeight: number;
}

// the marked sections that are drawn, in page order
export function shownSections(root: ParentNode): HTMLElement[] {
  // a hidden element, or one inside a hidden element, has no boxes
  return [...root.querySelectorAll<HTMLElement>("[data-toc]")].filter((el) => el.getClientRects().length > 0);
}

const titleOf = (section: HTMLElement): string => section.dataset["toc"] ?? "";

// the path of the icon a section draws before its name, which the sidebar draws too, so each is written once. a
// header's own icon is marked `data-toc-icon` (partials/_expander.html), and a section with no header names its icon
// in that attribute itself. empty for a section with none
export function iconOf(section: HTMLElement): string {
  return section.dataset["tocIcon"] || section.querySelector("svg[data-toc-icon] path")?.getAttribute("d") || "";
}

// the index of the section being read, given the top of each in the window and the one last jumped to.
//
// that is the last section to have passed the reading line. a page's final sections may be too short to ever
// reach it, so once the page can scroll no further it is the one jumped to if that is in view, else the last
export function currentSection(tops: readonly number[], page: PageScroll, jumpedTo: number): number {
  // a pixel of slack, since a zoomed page scrolls to a fraction short of its end
  if (page.y >= page.max - 1) {
    const top = tops[jumpedTo];
    if (top !== undefined && top >= 0 && top < page.viewHeight) return jumpedTo;
    // a page too short to scroll is at its end and its start at once
    if (page.y > 0) return tops.length - 1;
  }
  let current = 0;
  tops.forEach((top, i) => {
    if (top <= READING_LINE) current = i;
  });
  return current;
}

const scrollBehavior = (): ScrollBehavior =>
  window.matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth";

function scrollToSection(section: HTMLElement): void {
  section.scrollIntoView({ behavior: scrollBehavior(), block: "start" });
}

// opens a section if it is collapsed, and brings it to the top of the window
export function revealSection(section: HTMLElement): void {
  section.dispatchEvent(new CustomEvent(REVEAL_EVENT));
  scrollToSection(section);
  // a section that was collapsed adds the height the page may have lacked to scroll this far
  window.setTimeout(() => scrollToSection(section), REVEAL_MS);
}

const dojo = (): DojoStore => Alpine.store("dojo") as DojoStore;

// where the choice to collapse the sidebar is saved, which is not the same in fullscreen
const collapsedKey = (): string => (dojo().isFullscreen ? FULLSCREEN_COLLAPSED_KEY : COLLAPSED_KEY);

// the saved choice for the page as it is now, shown when there is none
const savedCollapsed = (): boolean => loadFlag(collapsedKey());

export function tableOfContents() {
  return {
    // the saved choice for the sidebar beside the page, in fullscreen or out of it
    collapsed: false,
    // whether it is open over the page, which is never saved
    overlaid: false,
    wide: true,
    // whether the page is far enough down to offer a way back to its top
    scrolled: false,
    titles: [] as string[],
    // the icon path of each title, in its order, empty for one with none
    icons: [] as string[],
    current: "",
    jumpedTo: "",
    // the width the user dragged the sidebar to, in pixels, or null for the default
    width: null as number | null,
    _frame: null as number | null,
    _stop: null as AbortController | null,

    get available(): boolean {
      return this.titles.length >= MIN_SECTIONS;
    },

    // whether the sidebar belongs beside the page rather than over it
    get beside(): boolean {
      return this.wide;
    },

    get open(): boolean {
      return this.beside ? !this.collapsed : this.overlaid;
    },

    init() {
      this.collapsed = savedCollapsed();
      this.width = loadWidth();
      applyWidth(this.width);
      const stop = new AbortController();
      this._stop = stop;
      const wide = window.matchMedia(WIDE_QUERY);
      this.wide = wide.matches;
      wide.addEventListener(
        "change",
        () => {
          this.wide = wide.matches;
          this._relayout();
        },
        { signal: stop.signal },
      );
      (this as unknown as AlpineMagics).$watch("$store.dojo.isFullscreen", () => this._relayout());
      (this as unknown as AlpineMagics).$watch("$store.dojo.pageCovered", () => this._relayout());
      (this as unknown as AlpineMagics).$watch("$store.dojo.isPageReady", () => this._schedule());
      // in the capture phase, which also hears the body when it is what scrolls
      window.addEventListener(
        "scroll",
        () => {
          this.scrolled = pageScrollY() > TOP_AFTER;
          if (this.open) this._schedule();
        },
        { capture: true, passive: true, signal: stop.signal },
      );
      // capture, to run ahead of base.html's escape handler, which leaves fullscreen
      window.addEventListener("keydown", (e) => this._onKey(e), { capture: true, signal: stop.signal });
      // sections come and go with x-show and x-if, which changes the height of the page's contents
      const content = document.getElementById("page-content");
      if (content && typeof ResizeObserver !== "undefined") {
        const observer = new ResizeObserver(() => this._schedule());
        observer.observe(content);
        stop.signal.addEventListener("abort", () => observer.disconnect());
      }
      this._schedule();
    },

    // called by Alpine when the component is removed from the page
    destroy() {
      this._stop?.abort();
      setDock("left", null);
      if (this._frame !== null) cancelAnimationFrame(this._frame);
      this._frame = null;
    },

    // refreshes on the next frame, once however many changes asked for it
    _schedule() {
      if (this._frame !== null) return;
      this._frame = requestAnimationFrame(() => {
        this._frame = null;
        this.refresh();
      });
    },

    // reads the page's sections again, and which of them is being read
    refresh() {
      const sections = shownSections(document);
      const titles = sections.map(titleOf);
      // assigned only on a change, so the list is not redrawn on every scroll
      if (titles.join("\n") !== this.titles.join("\n")) this.titles = titles;
      const icons = sections.map(iconOf);
      if (icons.join("\n") !== this.icons.join("\n")) this.icons = icons;
      this.scrolled = pageScrollY() > TOP_AFTER;
      const page = {
        y: pageScrollY(),
        max: pageScrollHeight() - window.innerHeight,
        viewHeight: window.innerHeight,
      };
      const tops = sections.map((el) => el.getBoundingClientRect().top);
      this.current = titles[currentSection(tops, page, titles.indexOf(this.jumpedTo))] ?? "";
      this._makeRoom();
    },

    // tells the page whether to keep room beside itself for the sidebar
    _makeRoom() {
      const store = dojo();
      // none is kept while the page is covered, since the sidebar does not show then
      const docked = this.beside && this.open && this.available && !store.pageCovered;
      // a loading page may not have drawn its sections yet, so the room base.html held for the sidebar stays
      if (!docked && this.beside && this.open && !store.isPageReady) return;
      if (store.tocDocked === docked) return;
      store.tocDocked = docked;
      // the width is the variable that sizes the sidebar, so a drag on its edge moves the page without more than that
      setDock("left", docked ? "var(--toc-room)" : null);
      // plots follow only the window's width, so they are told it changed once the page has its new one
      void (this as unknown as AlpineMagics).$nextTick(() => window.dispatchEvent(new Event("resize")));
    },

    // for a change of fullscreen, which has its own choice, or of window width, which may move the sidebar beside the
    // page or over it
    _relayout() {
      this.collapsed = savedCollapsed();
      this.overlaid = false;
      this._makeRoom();
      this._schedule();
    },

    toggle() {
      if (this.beside) {
        this.collapsed = !this.collapsed;
        saveFlag(collapsedKey(), this.collapsed);
      } else {
        this.overlaid = !this.overlaid;
      }
      this.refresh();
    },

    // sets the width, which the page beside the sidebar follows through the CSS variable. null is the default
    _setWidth(px: number | null) {
      this.width = px === null ? null : clampWidth(px, window.innerWidth);
      applyWidth(this.width);
    },

    // plots follow only the window's width, so they are told it changed once the page has its new one
    _widthChanged() {
      saveWidth(this.width);
      void (this as unknown as AlpineMagics).$nextTick(() => window.dispatchEvent(new Event("resize")));
    },

    // drags the sidebar's right edge
    startResize(e: PointerEvent) {
      dragEdge(TOC_WIDTH, e, (px) => this._setWidth(px), () => this._widthChanged());
    },

    // the arrow keys move the edge when it has the focus
    nudgeWidth(direction: -1 | 1, from: number) {
      this._setWidth((this.width ?? from) + direction * KEY_STEP);
      this._widthChanged();
    },

    // a double click puts the default back
    resetWidth() {
      this._setWidth(null);
      this._widthChanged();
    },

    // closes a sidebar that is over the page. one beside it stays
    dismiss() {
      this.overlaid = false;
    },

    jump(title: string) {
      const section = shownSections(document).find((el) => titleOf(el) === title);
      if (!section) return;
      this.jumpedTo = title;
      this.current = title;
      revealSection(section);
      this.dismiss();
    },

    toTop() {
      this.jumpedTo = "";
      scrollPageTo({ top: 0, behavior: scrollBehavior() });
      this.dismiss();
    },

    _onKey(e: KeyboardEvent) {
      if (e.key !== "Escape" || !this.overlaid || !this.available || isTextBox(e.target)) return;
      const { dialog, changelogOpen, settingsOpen } = dojo();
      // a window over the page takes the key first
      if (dialog.show || changelogOpen || settingsOpen) return;
      this.dismiss();
      // one press closes one thing: without this it would also leave fullscreen
      e.stopPropagation();
    },
  };
}
