// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// keeps a page's place across a reload when its content arrives after it loads. the browser puts the scroll back as
// the page loads, while it is still short, which loses the place

import { pageScrollHeight, pageScrollY, scrollPageTo } from "./page-scroll";

// how a page was come to when its old place is wanted back, which a followed link is not
const RETURNS = new Set<string>(["reload", "back_forward"]);

const SCROLL_KEYS = new Set(["ArrowUp", "ArrowDown", "PageUp", "PageDown", "Home", "End", " "]);

// how often the page's height is looked at, how many looks it has to hold still for, and when to stop waiting
const STEP_MS = 100;
const STILL_LOOKS = 3;
const GIVE_UP_MS = 5000;

export interface Place {
  // where the page was scrolled to, when this load should go back there
  readonly saved: number | null;
  // waits for the page to be tall enough to hold the place and to stop growing, then scrolls there, unless the user
  // has moved on their own meanwhile
  restore(): Promise<void>;
}

export function rememberPlace(key: string): Place {
  const read = (): number | null => {
    try {
      const y = Number(sessionStorage.getItem(key));
      return y > 0 ? y : null;
    } catch {
      return null;
    }
  };
  const entry = performance.getEntriesByType("navigation")[0] as PerformanceNavigationTiming | undefined;
  const saved = entry && RETURNS.has(entry.type) ? read() : null;
  let pending = saved !== null;
  history.scrollRestoration = "manual";

  // once the user scrolls or clicks, where they are is their place
  const moved = () => {
    pending = false;
  };
  for (const type of ["wheel", "touchstart", "pointerdown"]) window.addEventListener(type, moved, { passive: true });
  window.addEventListener("keydown", (event) => {
    if (SCROLL_KEYS.has(event.key)) moved();
  });
  window.addEventListener("pagehide", () => {
    // reloaded again before the place was put back, so the one saved still stands
    if (pending) return;
    try {
      sessionStorage.setItem(key, String(pageScrollY()));
    } catch {
      // the page then opens at its top
    }
  });

  return {
    saved,
    async restore() {
      if (saved === null) return;
      let height = -1;
      let still = 0;
      for (let waited = 0; pending && waited < GIVE_UP_MS; waited += STEP_MS) {
        const now = pageScrollHeight();
        still = now === height ? still + 1 : 0;
        height = now;
        if (still >= STILL_LOOKS && height - window.innerHeight >= saved) break;
        await new Promise((resolve) => setTimeout(resolve, STEP_MS));
      }
      if (pending) scrollPageTo({ top: saved, behavior: "instant" });
      pending = false;
    },
  };
}
