// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// @vitest-environment happy-dom
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { HOLD_MS, installHoldButton } from "./hold-button";

const setup = () => {
  document.body.innerHTML = `<button><svg></svg>Deselect All</button>`;
  const el = document.querySelector("button")!;
  const onConfirm = vi.fn();
  const cleanups: (() => void)[] = [];
  installHoldButton(el, onConfirm, (fn) => cleanups.push(fn));
  const fill = el.querySelector<HTMLElement>(".hold-fill")!;
  return { el, fill, onConfirm, cleanups };
};

const press = (el: Element) => el.dispatchEvent(new MouseEvent("pointerdown", { button: 0, bubbles: true, cancelable: true }));
const letGo = (el: Element) => el.dispatchEvent(new MouseEvent("pointerup", { bubbles: true }));
const key = (el: Element, type: "keydown" | "keyup", k: string, repeat = false) =>
  el.dispatchEvent(new KeyboardEvent(type, { key: k, repeat, bubbles: true, cancelable: true }));

describe("installHoldButton", () => {
  beforeEach(() => vi.useFakeTimers());
  afterEach(() => vi.useRealTimers());

  it("holds a hidden copy of the button's contents for the fill", () => {
    const { fill } = setup();
    expect(fill.textContent).toBe("Deselect All");
    expect(fill.querySelector("svg")).not.toBeNull();
    expect(fill.getAttribute("aria-hidden")).toBe("true");
    expect(fill.style.clipPath).toBe("inset(0 100% 0 0)");
  });

  it("does nothing on a plain click or a short press", () => {
    const { el, fill, onConfirm } = setup();
    el.click();
    press(el);
    vi.advanceTimersByTime(HOLD_MS - 1);
    letGo(el);
    vi.advanceTimersByTime(HOLD_MS * 2);
    expect(onConfirm).not.toHaveBeenCalled();
    expect(fill.style.clipPath).toBe("inset(0 100% 0 0)");
  });

  it("fills over the hold and confirms once it is over", () => {
    const { el, fill, onConfirm } = setup();
    press(el);
    expect(fill.style.clipPath).toBe("inset(0 0 0 0)");
    expect(fill.style.transition).toContain(`${HOLD_MS}ms linear`);
    vi.advanceTimersByTime(HOLD_MS - 1);
    expect(onConfirm).not.toHaveBeenCalled();
    vi.advanceTimersByTime(1);
    expect(onConfirm).toHaveBeenCalledTimes(1);
  });

  it("stays full while it takes effect, then empties for the next hold", () => {
    const { el, fill } = setup();
    press(el);
    vi.advanceTimersByTime(HOLD_MS);
    letGo(el);
    expect(fill.style.clipPath).toBe("inset(0 0 0 0)");
    vi.advanceTimersByTime(1000);
    expect(fill.style.clipPath).toBe("inset(0 100% 0 0)");
  });

  it("is held with Enter or Space, ignoring key repeat", () => {
    const { el, onConfirm } = setup();
    key(el, "keydown", "Enter");
    vi.advanceTimersByTime(HOLD_MS / 2);
    key(el, "keydown", "Enter", true);
    vi.advanceTimersByTime(HOLD_MS / 2);
    expect(onConfirm).toHaveBeenCalledTimes(1);
    vi.advanceTimersByTime(1000);

    key(el, "keydown", " ");
    vi.advanceTimersByTime(HOLD_MS / 2);
    key(el, "keyup", " ");
    vi.advanceTimersByTime(HOLD_MS);
    expect(onConfirm).toHaveBeenCalledTimes(1);
  });

  it("is let go when the pointer leaves or the button loses focus", () => {
    const { el, onConfirm } = setup();
    press(el);
    el.dispatchEvent(new MouseEvent("pointerleave"));
    vi.advanceTimersByTime(HOLD_MS * 2);
    press(el);
    el.dispatchEvent(new Event("blur"));
    vi.advanceTimersByTime(HOLD_MS * 2);
    expect(onConfirm).not.toHaveBeenCalled();
  });

  it("ignores the other mouse buttons", () => {
    const { el, onConfirm } = setup();
    el.dispatchEvent(new MouseEvent("pointerdown", { button: 2, bubbles: true }));
    vi.advanceTimersByTime(HOLD_MS * 2);
    expect(onConfirm).not.toHaveBeenCalled();
  });

  it("stops listening and drops the fill when cleaned up", () => {
    const { el, onConfirm, cleanups } = setup();
    press(el);
    for (const fn of cleanups) fn();
    vi.advanceTimersByTime(HOLD_MS * 2);
    press(el);
    vi.advanceTimersByTime(HOLD_MS * 2);
    expect(onConfirm).not.toHaveBeenCalled();
    expect(el.querySelector(".hold-fill")).toBeNull();
  });
});
