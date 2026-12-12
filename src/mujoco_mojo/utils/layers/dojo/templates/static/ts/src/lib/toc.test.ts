// @vitest-environment happy-dom
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import {
  COLLAPSED_KEY,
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
  isFullscreen: false,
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
    isFullscreen: false,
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

  it.each([
    ["in fullscreen", () => (dojoStore.isFullscreen = true)],
    ["in a narrow window", () => (wide.matches = false)],
  ])("starts collapsed %s, opens over the page and saves nothing", (_where, arrange) => {
    twoSections();
    arrange();
    const toc = boot();
    expect([toc.beside, toc.open]).toEqual([false, false]);
    toc.toggle();
    expect([toc.open, dojoStore.tocDocked]).toEqual([true, false]);
    expect(localStorage.getItem(COLLAPSED_KEY)).toBeNull();
  });

  it("moves with fullscreen, which it never stays open into or out of", () => {
    twoSections();
    const toc = boot();
    setFullscreen(true);
    expect([toc.open, dojoStore.tocDocked]).toEqual([false, false]);
    toc.toggle();
    setFullscreen(false);
    expect([toc.open, dojoStore.tocDocked]).toEqual([true, true]);
    setFullscreen(true);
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
    dojoStore.isFullscreen = true;
    const scrollTo = vi.spyOn(window, "scrollTo").mockImplementation(() => {});
    const toc = boot();
    toc.toggle();
    toc.toTop();
    expect(scrollTo).toHaveBeenCalledWith({ top: 0, behavior: "smooth" });
    expect(toc.open).toBe(false);
  });

  it("closes after a jump when over the page", () => {
    twoSections();
    dojoStore.isFullscreen = true;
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

  const openedInFullscreen = () => {
    twoSections();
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
