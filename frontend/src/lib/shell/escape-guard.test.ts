// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// @vitest-environment happy-dom

import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { installEscapeGuard, isTextBox } from "./escape-guard";

let dialog = false;
installEscapeGuard(() => dialog);

// what the page would close on escape, as `@keydown.escape.window` listens
const page = vi.fn();
window.addEventListener("keydown", page);

beforeEach(() => {
  vi.useFakeTimers();
  page.mockClear();
  dialog = false;
});

afterEach(() => {
  vi.useRealTimers();
  document.body.innerHTML = "";
});

function focused(html: string): HTMLElement {
  document.body.innerHTML = html;
  const el = document.body.firstElementChild as HTMLElement;
  el.focus();
  return el;
}

function press(el: Element, init: KeyboardEventInit = {}): void {
  el.dispatchEvent(new KeyboardEvent("keydown", { key: "Escape", bubbles: true, cancelable: true, ...init }));
  vi.runAllTimers();
}

describe("a box you type in", () => {
  it("is told from a control that is pressed or picked", () => {
    const made = (html: string) => isTextBox(focused(html));

    expect(made("<input>")).toBe(true);
    expect(made('<input type="number">')).toBe(true);
    expect(made("<textarea></textarea>")).toBe(true);
    expect(made('<input type="checkbox">')).toBe(false);
    expect(made('<input type="range">')).toBe(false);
    expect(made("<button></button>")).toBe(false);
    expect(isTextBox(null)).toBe(false);
  });

  it("takes escape for itself: it is left, and the page does not hear", () => {
    const box = focused("<input>");

    press(box);

    expect(page).not.toHaveBeenCalled();
    expect(document.activeElement).not.toBe(box);
  });

  it("still has its own handler run first, and is left even if that stops the key", () => {
    const box = focused("<input>");
    const heard = vi.fn((e: Event) => {
      expect(document.activeElement).toBe(box);
      e.stopPropagation();
    });
    box.addEventListener("keydown", heard);

    press(box);

    expect(heard).toHaveBeenCalledOnce();
    expect(document.activeElement).not.toBe(box);
  });

  it("keeps the focus when it used the key, and the page still does not hear", () => {
    const box = focused("<textarea></textarea>");
    box.addEventListener("keydown", (e) => e.preventDefault());

    press(box);

    expect(document.activeElement).toBe(box);
    expect(page).not.toHaveBeenCalled();
  });

  it("leaves other keys alone", () => {
    const box = focused("<input>");

    press(box, { key: "Enter" });

    expect(page).toHaveBeenCalledOnce();
    expect(document.activeElement).toBe(box);
  });
});

describe("the page's escape", () => {
  it("is heard from anything else", () => {
    press(focused("<button></button>"));

    expect(page).toHaveBeenCalledOnce();
  });

  it("is not heard from a key held down", () => {
    press(document.body, { repeat: true });

    expect(page).not.toHaveBeenCalled();
  });

  it("is heard from a box behind a dialog, which the dialog closes on", () => {
    dialog = true;
    const box = focused("<input>");

    press(box);

    expect(page).toHaveBeenCalledOnce();
    expect(document.activeElement).toBe(box);
  });
});
