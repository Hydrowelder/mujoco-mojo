// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// @vitest-environment happy-dom
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import {
  COLLAPSED_KEY,
  FULLSCREEN_COLLAPSED_KEY,
  READING_LINE,
  REVEAL_EVENT,
  REVEAL_MS,
  TOP_AFTER,
  WIDE_QUERY,
  currentSection,
  iconOf,
  shownSections,
  tableOfContents,
} from "./toc";
import { KEY_STEP, MAX_WIDTH, MIN_WIDTH, WIDTH_KEY, WIDTH_VARIABLE } from "./toc-width";

// a page 800 px tall that can scroll 1000
const page = (y: number) => ({ y, max: 1000, viewHeight: 800 });

describe("currentSection", () => {
  it("is the first one before any has reached the reading line", () => {
    expect(currentSection([200, 600, 900], page(0), -1)).toBe(0);
  });

  it("is the last to have passed the reading line", () => {
    expect(currentSection([-500, READING_LINE, 400], page(500), -1)).toBe(1);
    expect(currentSection([-500, READING_LINE + 1, 400], page(500), -1)).toBe(0);
  });

  it("is the last one at the end of the scroll, which it may be too short to reach the line from", () => {
    expect(currentSection([-900, 300, 600], page(1000), -1)).toBe(2);
    // a zoomed page stops a fraction short
    expect(currentSection([-900, 300, 600], page(999.5), -1)).toBe(2);
  });

  it("is the one jumped to at the end of the scroll, while it is in view", () => {
    expect(currentSection([-900, 300, 600], page(1000), 1)).toBe(1);
    expect(currentSection([-900, 300, 600], page(1000), 0)).toBe(2);
  });

  it("follows the scroll again once the page leaves its end", () => {
    expect(currentSection([-500, 50, 600], page(500), 2)).toBe(1);
  });

  it("is the first one, or the one jumped to, on a page too short to scroll", () => {
    const short = { y: 0, max: 0, viewHeight: 800 };
    expect(currentSection([100, 300, 500], short, -1)).toBe(0);
    expect(currentSection([100, 300, 500], short, 2)).toBe(2);
  });
});

// happy-dom lays nothing out, so a test says which elements are drawn
function section(title: string, drawn = true): HTMLElement {
  const el = document.createElement("div");
  el.dataset["toc"] = title;
  el.getClientRects = () => ({ length: drawn ? 1 : 0 }) as DOMRectList;
  el.scrollIntoView = vi.fn();
  document.getElementById("page-content")!.appendChild(el);
  return el;
}

const dojoStore = {
  tocDocked: false,
  pageCovered: false,
  isFullscreen: false,
  isPageReady: true,
  changelogOpen: false,
  settingsOpen: false,
  dialog: { show: false },
};

let made: ReturnType<typeof tableOfContents>[] = [];
let watchers: (() => void)[] = [];
// stands in for the query of the window's width
let wide: EventTarget & { matches: boolean };

function boot() {
  const toc = Object.assign(tableOfContents(), {
    $nextTick: (done: () => void) => {
      done();
      return Promise.resolve();
    },
    $watch: (_expr: string, changed: () => void) => {
      watchers.push(changed);
    },
  });
  toc.init();
  toc.refresh();
  made.push(toc);
  return toc;
}

function setFullscreen(on: boolean) {
  dojoStore.isFullscreen = on;
  for (const changed of watchers) changed();
}

function setWide(on: boolean) {
  wide.matches = on;
  wide.dispatchEvent(new Event("change"));
}

// a page with enough sections to list
function twoSections() {
  return [section("Plot"), section("Logs")] as const;
}

beforeEach(() => {
  localStorage.clear();
  document.body.innerHTML = '<div id="page-content"></div>';
  Object.assign(dojoStore, {
    tocDocked: false,
    pageCovered: false,
    isFullscreen: false,
    isPageReady: true,
    changelogOpen: false,
    settingsOpen: false,
    dialog: { show: false },
  });
  watchers = [];
  wide = Object.assign(new EventTarget(), { matches: true });
  vi.spyOn(window, "matchMedia").mockImplementation(
    (query) => (query === WIDE_QUERY ? wide : { matches: false }) as unknown as MediaQueryList,
  );
  vi.stubGlobal("Alpine", { store: () => dojoStore });
});

afterEach(() => {
  for (const toc of made) toc.destroy();
  made = [];
  vi.useRealTimers();
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

describe("shownSections", () => {
  it("lists the marked elements that are drawn, in page order", () => {
    section("Plot");
    section("Animation", false);
    section("Logs");
    expect(shownSections(document).map((el) => el.dataset["toc"])).toEqual(["Plot", "Logs"]);
  });
});

describe("iconOf", () => {
  it("reads the icon of a section's header", () => {
    const el = section("Logs");
    el.innerHTML = '<svg data-toc-icon><path d="M1 1h2"/></svg><svg><path d="M9 9"/></svg>';
    expect(iconOf(el)).toBe("M1 1h2");
  });

  it("reads the icon a section with no header names itself", () => {
    const el = section("Plot");
    el.dataset["tocIcon"] = "M3 3v18";
    expect(iconOf(el)).toBe("M3 3v18");
  });

  it("is empty for a section with none, and ignores an unmarked icon", () => {
    const el = section("Logs");
    el.innerHTML = '<svg><path d="M9 9"/></svg>';
    expect(iconOf(el)).toBe("");
  });
});

describe("tableOfContents", () => {
  it("lists the icon of each section, empty for one with none", () => {
    section("Plot").dataset["tocIcon"] = "M3 3v18";
    section("Logs");
    expect(boot().icons).toEqual(["M3 3v18", ""]);
  });

  it("is available only with sections to jump between", () => {
    section("Plot");
    const toc = boot();
    expect(toc.available).toBe(false);
    expect(dojoStore.tocDocked).toBe(false);
    section("Logs");
    toc.refresh();
    expect(toc.titles).toEqual(["Plot", "Logs"]);
    expect(toc.available).toBe(true);
    expect(dojoStore.tocDocked).toBe(true);
  });

  it("is shown beside the page until it is collapsed, and comes back as it was left", () => {
    twoSections();
    const first = boot();
    expect([first.beside, first.open, dojoStore.tocDocked]).toEqual([true, true, true]);
    first.toggle();
    expect([first.open, dojoStore.tocDocked]).toEqual([false, false]);
    expect(localStorage.getItem(COLLAPSED_KEY)).toBe("1");

    const next = boot();
    expect(next.open).toBe(false);
    next.toggle();
    expect(boot().open).toBe(true);
  });

  it("starts collapsed in a narrow window, opens over the page and saves nothing", () => {
    twoSections();
    wide.matches = false;
    const toc = boot();
    expect([toc.beside, toc.open]).toEqual([false, false]);
    toc.toggle();
    expect([toc.open, dojoStore.tocDocked]).toEqual([true, false]);
    expect(localStorage.getItem(COLLAPSED_KEY)).toBeNull();
  });

  it("tells the page how much room it takes while it is beside it, and gives it back when it is not", () => {
    twoSections();
    const toc = boot();
    expect(document.documentElement.style.getPropertyValue("--dock-left")).toBe("var(--toc-room)");
    toc.toggle();
    expect(document.documentElement.style.getPropertyValue("--dock-left")).toBe("");
    toc.toggle();
    toc.destroy();
    expect(document.documentElement.style.getPropertyValue("--dock-left")).toBe("");
  });

  it("is shown in fullscreen too until it is collapsed there, which is remembered apart from the other choice", () => {
    twoSections();
    dojoStore.isFullscreen = true;
    const toc = boot();
    expect([toc.open, dojoStore.tocDocked]).toEqual([true, true]);
    toc.toggle();
    expect([toc.open, dojoStore.tocDocked]).toEqual([false, false]);
    expect(localStorage.getItem(FULLSCREEN_COLLAPSED_KEY)).toBe("1");
    expect(localStorage.getItem(COLLAPSED_KEY)).toBeNull();
    expect(boot().open).toBe(false);
  });

  it("keeps the room the first paint held while the page is still drawing its sections", () => {
    dojoStore.isPageReady = false;
    dojoStore.tocDocked = true;
    const toc = boot();
    expect(dojoStore.tocDocked).toBe(true);
    dojoStore.isPageReady = true;
    toc.refresh();
    expect(dojoStore.tocDocked).toBe(false);
  });

  it("keeps no room while the page is covered, and takes it once it is not", () => {
    twoSections();
    dojoStore.pageCovered = true;
    boot();
    expect(dojoStore.tocDocked).toBe(false);

    dojoStore.pageCovered = false;
    for (const changed of watchers) changed();
    expect(dojoStore.tocDocked).toBe(true);
  });

  it("has a choice for fullscreen and one for the page out of it, each kept as it was left", () => {
    twoSections();
    const toc = boot();
    expect(toc.open).toBe(true);
    setFullscreen(true);
    expect([toc.open, dojoStore.tocDocked]).toEqual([true, true]);
    toc.toggle();
    expect([toc.open, dojoStore.tocDocked]).toEqual([false, false]);
    setFullscreen(false);
    expect([toc.open, dojoStore.tocDocked]).toEqual([true, true]);
    toc.toggle();
    expect(toc.open).toBe(false);
    setFullscreen(true);
    expect(toc.open).toBe(false);
    setFullscreen(false);
    expect(toc.open).toBe(false);
  });

  it("follows the window's width", () => {
    twoSections();
    const toc = boot();
    setWide(false);
    expect([toc.open, dojoStore.tocDocked]).toEqual([false, false]);
    setWide(true);
    expect([toc.open, dojoStore.tocDocked]).toEqual([true, true]);
  });

  it("tells the plots only when the room beside the page changes", () => {
    twoSections();
    const resized = vi.fn();
    window.addEventListener("resize", resized);
    const toc = boot();
    expect(resized).toHaveBeenCalledTimes(1);
    toc.refresh();
    expect(resized).toHaveBeenCalledTimes(1);
    toc.toggle();
    expect(resized).toHaveBeenCalledTimes(2);
    window.removeEventListener("resize", resized);
  });

  it("opens a section it jumps to, and scrolls to it again once it has opened", () => {
    vi.useFakeTimers();
    const [, logs] = twoSections();
    const revealed = vi.fn();
    logs.addEventListener(REVEAL_EVENT, revealed);
    const toc = boot();

    toc.jump("Logs");

    expect(revealed).toHaveBeenCalledOnce();
    expect(logs.scrollIntoView).toHaveBeenCalledTimes(1);
    expect(toc.current).toBe("Logs");
    vi.advanceTimersByTime(REVEAL_MS);
    expect(logs.scrollIntoView).toHaveBeenCalledTimes(2);
  });

  it("stays open after a jump or a click elsewhere when beside the page", () => {
    twoSections();
    const toc = boot();
    toc.jump("Logs");
    toc.dismiss();
    expect(toc.open).toBe(true);
  });

  it("offers a way back to the top once the page is scrolled down, with sections or without", () => {
    const toc = boot();
    expect(toc.scrolled).toBe(false);
    vi.stubGlobal("scrollY", TOP_AFTER + 1);
    window.dispatchEvent(new Event("scroll"));
    expect(toc.scrolled).toBe(true);
    vi.stubGlobal("scrollY", TOP_AFTER);
    window.dispatchEvent(new Event("scroll"));
    expect(toc.scrolled).toBe(false);
  });

  it("scrolls back to the top, closing a sidebar over the page", () => {
    twoSections();
    wide.matches = false;
    const scrollTo = vi.spyOn(window, "scrollTo").mockImplementation(() => {});
    const toc = boot();
    toc.toggle();
    toc.toTop();
    expect(scrollTo).toHaveBeenCalledWith({ top: 0, behavior: "smooth" });
    expect(toc.open).toBe(false);
  });

  it("closes after a jump when over the page", () => {
    twoSections();
    wide.matches = false;
    const toc = boot();
    toc.toggle();
    toc.jump("Logs");
    expect(toc.open).toBe(false);
  });
});

describe("escape", () => {
  // stands in for base.html's handler, which leaves fullscreen
  const leaveFullscreen = vi.fn();

  beforeEach(() => {
    leaveFullscreen.mockClear();
    window.addEventListener("keydown", leaveFullscreen);
  });

  afterEach(() => window.removeEventListener("keydown", leaveFullscreen));

  const pressEscape = () => document.body.dispatchEvent(new KeyboardEvent("keydown", { key: "Escape", bubbles: true }));

  // only a narrow window opens the sidebar over the page, where Escape is its to take
  const openedInFullscreen = () => {
    twoSections();
    wide.matches = false;
    dojoStore.isFullscreen = true;
    const toc = boot();
    toc.toggle();
    return toc;
  };

  it("closes the contents first and leaves fullscreen only on the next press", () => {
    const toc = openedInFullscreen();
    pressEscape();
    expect(toc.open).toBe(false);
    expect(leaveFullscreen).not.toHaveBeenCalled();
    pressEscape();
    expect(leaveFullscreen).toHaveBeenCalledOnce();
  });

  it("passes a sidebar beside the page by", () => {
    twoSections();
    const toc = boot();
    pressEscape();
    expect(toc.open).toBe(true);
    expect(leaveFullscreen).toHaveBeenCalledOnce();
  });

  it("passes a sidebar beside a fullscreen page by, which Escape leaves fullscreen from", () => {
    twoSections();
    dojoStore.isFullscreen = true;
    const toc = boot();
    pressEscape();
    expect(toc.open).toBe(true);
    expect(leaveFullscreen).toHaveBeenCalledOnce();
  });

  it.each(["changelogOpen", "settingsOpen"] as const)("leaves the key to a window over the page (%s)", (flag) => {
    const toc = openedInFullscreen();
    dojoStore[flag] = true;
    pressEscape();
    expect(toc.open).toBe(true);
    expect(leaveFullscreen).toHaveBeenCalledOnce();
  });

  it("is no longer listened for once the component is gone", () => {
    const toc = openedInFullscreen();
    toc.destroy();
    pressEscape();
    expect(toc.open).toBe(true);
    expect(leaveFullscreen).toHaveBeenCalledOnce();
  });
});

describe("the width of the sidebar", () => {
  const variable = () => document.documentElement.style.getPropertyValue(WIDTH_VARIABLE);

  // the edge that is dragged, in a sidebar that is `width` wide
  function edge(width = 192) {
    const nav = document.createElement("nav");
    nav.getBoundingClientRect = () => ({ width }) as DOMRect;
    const handle = document.createElement("div");
    handle.setPointerCapture = vi.fn();
    nav.appendChild(handle);
    document.body.appendChild(nav);
    return handle;
  }

  const grab = (toc: ReturnType<typeof tableOfContents>, handle: HTMLElement, x: number) =>
    toc.startResize({ currentTarget: handle, clientX: x, pointerId: 1 } as unknown as PointerEvent);

  const pointer = (handle: HTMLElement, type: string, x = 0) =>
    handle.dispatchEvent(Object.assign(new Event(type), { clientX: x }));

  beforeEach(() => {
    document.documentElement.style.removeProperty(WIDTH_VARIABLE);
    twoSections();
  });

  afterEach(() => {
    document.documentElement.style.removeProperty(WIDTH_VARIABLE);
    document.body.classList.remove("select-none");
  });

  it("is the default until the user drags it", () => {
    const toc = boot();
    expect(toc.width).toBeNull();
    expect(variable()).toBe("");
  });

  it("comes back as it was saved", () => {
    localStorage.setItem(WIDTH_KEY, "300");
    expect(boot().width).toBe(300);
    expect(variable()).toBe("300px");
  });

  it("follows the pointer while the edge is dragged, and is saved when it is let go", () => {
    const toc = boot();
    const handle = edge(192);
    grab(toc, handle, 190);
    pointer(handle, "pointermove", 250);
    expect([toc.width, variable()]).toEqual([252, "252px"]);
    expect(localStorage.getItem(WIDTH_KEY)).toBeNull();
    pointer(handle, "pointerup");
    expect(localStorage.getItem(WIDTH_KEY)).toBe("252");
    // a move after the drop is not part of it
    pointer(handle, "pointermove", 400);
    expect(toc.width).toBe(252);
  });

  it("captures the pointer, and stops the page's text being selected while it is dragged", () => {
    const toc = boot();
    const handle = edge();
    grab(toc, handle, 190);
    expect(handle.setPointerCapture).toHaveBeenCalledWith(1);
    expect(document.body.classList.contains("select-none")).toBe(true);
    pointer(handle, "pointercancel");
    expect(document.body.classList.contains("select-none")).toBe(false);
  });

  it("stays within what a sidebar can be", () => {
    const toc = boot();
    const handle = edge(192);
    grab(toc, handle, 190);
    pointer(handle, "pointermove", -500);
    expect(toc.width).toBe(MIN_WIDTH);
    pointer(handle, "pointermove", 5000);
    expect(toc.width).toBe(MAX_WIDTH);
    pointer(handle, "pointerup");
  });

  it("tells the plots once it is let go, not on every move", () => {
    const toc = boot();
    const resized = vi.fn();
    window.addEventListener("resize", resized);
    const handle = edge();
    grab(toc, handle, 190);
    pointer(handle, "pointermove", 220);
    pointer(handle, "pointermove", 260);
    expect(resized).not.toHaveBeenCalled();
    pointer(handle, "pointerup");
    expect(resized).toHaveBeenCalledOnce();
    window.removeEventListener("resize", resized);
  });

  it("is moved by the arrow keys from the width it has", () => {
    const toc = boot();
    toc.nudgeWidth(1, 192);
    expect(toc.width).toBe(192 + KEY_STEP);
    toc.nudgeWidth(-1, 192);
    toc.nudgeWidth(-1, 192);
    expect(toc.width).toBe(192 - KEY_STEP);
    expect(localStorage.getItem(WIDTH_KEY)).toBe(String(192 - KEY_STEP));
  });

  it("goes back to the default on a double click, and forgets the saved width", () => {
    localStorage.setItem(WIDTH_KEY, "300");
    const toc = boot();
    toc.resetWidth();
    expect(toc.width).toBeNull();
    expect(variable()).toBe("");
    expect(localStorage.getItem(WIDTH_KEY)).toBeNull();
  });
});
