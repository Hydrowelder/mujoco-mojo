// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// the light and dark theme: the choice saved in the browser, and putting it on the page. the whole page is faded as one
// picture, because the elements' own color transitions run at different speeds and would arrive one after another.
// base.html's blocking script reads the same choice ahead of the first paint

export type ThemeChoice = "light" | "dark" | "system";

// on the root element while the colors change, which styles/main.css reads to hold every other animation still
export const SWITCHING_ATTRIBUTE = "data-theme-switching";

const KEY = "theme";

export function savedTheme(): ThemeChoice {
  const saved = localStorage.getItem(KEY);
  return saved === "light" || saved === "dark" ? saved : "system";
}

const isDark = (choice: ThemeChoice): boolean =>
  choice === "system" ? window.matchMedia("(prefers-color-scheme: dark)").matches : choice === "dark";

// how many switches have started, so that one overtaken by the next leaves the attribute to it
let switches = 0;

function showDark(dark: boolean): void {
  const root = document.documentElement;
  if (root.classList.contains("dark") === dark) return;
  const mine = ++switches;
  const done = () => {
    if (mine === switches) root.removeAttribute(SWITCHING_ATTRIBUTE);
  };
  const change = () => {
    root.classList.toggle("dark", dark);
  };
  root.setAttribute(SWITCHING_ATTRIBUTE, "");
  if (!("startViewTransition" in document) || window.matchMedia("(prefers-reduced-motion: reduce)").matches) {
    change();
    // the new colors are in place by the second frame, so transitions can come back without replaying them
    requestAnimationFrame(() => requestAnimationFrame(done));
    return;
  }
  void document.startViewTransition(change).finished.finally(done);
}

// saves the choice and shows it. `system` is saved as no choice at all, so it goes on following the system
export function chooseTheme(choice: ThemeChoice): void {
  if (choice === "system") localStorage.removeItem(KEY);
  else localStorage.setItem(KEY, choice);
  showDark(isDark(choice));
}
