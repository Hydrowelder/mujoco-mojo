// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// a quick tour is shown on the demo job (dojo/demo_job.py), which a cookie has the server answer this browser with.
// what the user chose for their own job is set aside meanwhile, and they are taken back to their page as the tour ends

export const PENDING_KEY = "mojo-quick-tour-demo"; // the tour this browser tab is taking
export const ALIVE_KEY = "mojo-quick-tour-alive"; // there while some tab's tour is playing
export const ASIDE_KEY = "mojo-quick-tour-aside"; // what was set aside
export const COOKIE_SECONDS = 180;
export const KEEP_MS = 30_000;

// what was chosen for a job, as opposed to how the Dojo is liked
export const JOB_KEYS = [
  "mojo_mosaic_config",
  "mojo_mosaic_history",
  "mojo:plot:tabs",
  "mojo:plot:activeTab",
  "mojo:plot:closedTabs",
  "mojo:plot:vs",
  "mojo:lab:tabs",
  "mojo:lab:activeTab",
  "mojo:lab:open",
  "mojo:lab:draft",
  "mojo:lab:name",
  "mojo:lab:search",
  "mojo:profile:search",
  "mojo:config:raw-draft",
  "mojo:media:file",
  "mojo:dists:filter-name",
  "mojo:dists:filter-categories",
  "mojo:dists:filter-types",
  "mojo:dists:filter-units",
  "mojo:metric-units",
  "mojo:metric-bounds",
  "mojo:input-pairs",
  "mojo:input-distribution",
  "mojo:correlation-pair",
  "mojo:correlation-categories",
  "mojo:curve-fits",
  "mojo:rule-output",
  "mojo:mosaic:pareto",
  "mojo:mosaic:optimization",
];
// those of them kept in sessionStorage
export const TAB_JOB_KEYS = ["mojo:mosaic-view", "mojo:mosaic-scroll"];

export interface DemoTour {
  page: string;
  back: string; // where the user was
  path: string; // where on the demo the tour is taken
}

export function demoPath(page: string, trial: string): string {
  if (page === "monitor") return "/monitor/";
  if (page === "mosaic") return "/mosaic/";
  return `/mosaic/${trial}`;
}

export function pendingTour(): DemoTour | null {
  try {
    return JSON.parse(sessionStorage.getItem(PENDING_KEY) ?? "null") as DemoTour | null;
  } catch {
    return null;
  }
}

function setCookie(name: string, on: boolean): void {
  document.cookie = `${name}=${on ? "1" : ""}; path=/; max-age=${on ? COOKIE_SECONDS : 0}; samesite=strict`;
}

// sets the job's choices aside on the demo, and puts them back off it. `fresh` starts the demo from none of them
export function swapJobState(storage: Storage, keys: string[], onDemo: boolean, fresh: boolean): void {
  const aside = storage.getItem(ASIDE_KEY);
  if (onDemo) {
    if (aside === null) {
      const kept = keys.flatMap((key) => {
        const value = storage.getItem(key);
        return value === null ? [] : [[key, value] as const];
      });
      // written before anything is removed, so a full storage loses nothing
      storage.setItem(ASIDE_KEY, JSON.stringify(Object.fromEntries(kept)));
    } else if (!fresh) return;
    for (const key of keys) storage.removeItem(key);
  } else if (aside !== null) {
    for (const key of keys) storage.removeItem(key);
    for (const [key, value] of Object.entries(JSON.parse(aside) as Record<string, string>)) storage.setItem(key, value);
    storage.removeItem(ASIDE_KEY);
  }
}

export interface LoadedPage {
  onDemo: boolean; // whether the server drew it with the demo
  cookie: string;
  path: string;
  reload: () => void;
}

// run as each page loads, before anything reads what it saved
export function settleDemo({ onDemo, cookie, path, reload }: LoadedPage): void {
  try {
    let tour = pendingTour();
    // the back button or a typed address led away from it, or the server could not show the demo
    const left = !!tour && (tour.path !== path || !onDemo);
    if (left) {
      sessionStorage.removeItem(PENDING_KEY);
      setCookie(cookie, false);
      tour = null;
    }
    swapJobState(localStorage, JOB_KEYS, onDemo, !!tour);
    swapJobState(sessionStorage, TAB_JOB_KEYS, onDemo, !!tour);
    if (!onDemo) return;
    if (tour?.page === "signal_lab") localStorage.setItem("mojo:lab:open", "1");
    // with no tour playing in any tab, there is nothing to show the demo for
    if (!tour && (left || localStorage.getItem(ALIVE_KEY) === null)) {
      setCookie(cookie, false);
      reload();
      return;
    }
    // a page taken from the browser's cache would still show the demo
    window.addEventListener("pageshow", (event) => {
      if (event.persisted) reload();
    });
  } catch {
    /* storage unavailable, so no tour went to the demo */
  }
}

export function goToDemo(tour: DemoTour, cookie: string): void {
  sessionStorage.setItem(PENDING_KEY, JSON.stringify(tour));
  setCookie(cookie, true);
  location.assign(tour.path);
}

// holds on to the demo while its tour plays, and gives back what returns to the user's own page
export function holdDemo(cookie: string): () => void {
  const keep = (): void => {
    setCookie(cookie, true);
    localStorage.setItem(ALIVE_KEY, "1");
  };
  const gone = (): void => localStorage.removeItem(ALIVE_KEY);
  keep();
  const timer = setInterval(keep, KEEP_MS);
  window.addEventListener("pagehide", gone);
  return () => {
    clearInterval(timer);
    window.removeEventListener("pagehide", gone);
    gone();
    const tour = pendingTour();
    sessionStorage.removeItem(PENDING_KEY);
    setCookie(cookie, false);
    // replaced, so the back button does not return to the demo
    if (tour) location.replace(tour.back);
  };
}
