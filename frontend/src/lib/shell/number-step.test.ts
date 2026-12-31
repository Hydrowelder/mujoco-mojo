// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// @vitest-environment happy-dom
import { afterEach, describe, expect, it } from "vitest";

import { installNumberStep, steppedValue } from "./number-step";

describe("the value after an arrow key", () => {
  it("moves by one step, or ten with shift", () => {
    expect(steppedValue("10", "", 1, { step: 1 })).toBe("11");
    expect(steppedValue("10", "", -1, { step: 1 })).toBe("9");
    expect(steppedValue("10", "", 1, { step: 1 }, true)).toBe("20");
  });

  it("keeps to the least and greatest value", () => {
    expect(steppedValue("2", "", -1, { step: 1, min: 2 })).toBe("2");
    expect(steppedValue("20", "", 1, { step: 1, max: 20 })).toBe("20");
    expect(steppedValue("15", "", 1, { step: 10, max: 20 }, true)).toBe("20");
  });

  it("does not leave float noise behind a fractional step", () => {
    expect(steppedValue("0.2", "", 1, { step: 0.1 })).toBe("0.3");
    expect(steppedValue("1", "", 1, { step: 0.5 })).toBe("1.5");
  });

  it("starts an empty box from its placeholder, else its least value, else zero", () => {
    expect(steppedValue("", "30", 1, { step: 1 })).toBe("31");
    expect(steppedValue("", "#", 1, { step: 1, min: 5 })).toBe("6");
    expect(steppedValue("", "", -1, { step: 1 })).toBe("-1");
  });

  it("starts from the placeholder when what is typed is not a number", () => {
    expect(steppedValue("many", "30", -1, { step: 1 })).toBe("29");
  });

  it("does nothing without a usable step", () => {
    expect(steppedValue("1", "", 1, { step: 0 })).toBeNull();
    expect(steppedValue("1", "", 1, { step: Number.NaN })).toBeNull();
  });
});

describe("a box with a step", () => {
  let remove = () => {};

  afterEach(() => {
    remove();
    document.body.innerHTML = "";
  });

  function mount(attributes: string): HTMLInputElement {
    document.body.innerHTML = `<input type="text" ${attributes} />`;
    remove = installNumberStep(document);
    return document.querySelector("input")!;
  }

  const press = (el: HTMLElement, key: string, init: KeyboardEventInit = {}) => {
    const event = new KeyboardEvent("keydown", { key, bubbles: true, cancelable: true, ...init });
    el.dispatchEvent(event);
    return event;
  };

  it("steps on the arrow keys and tells what listens to it", () => {
    const el = mount('data-step="1" data-min="2" value="5"');
    const heard: string[] = [];
    el.addEventListener("input", () => heard.push("input"));
    el.addEventListener("change", () => heard.push("change"));

    const event = press(el, "ArrowUp");

    expect(el.value).toBe("6");
    expect(event.defaultPrevented).toBe(true);
    expect(heard).toEqual(["input", "change"]);
    press(el, "ArrowDown", { shiftKey: true });
    expect(el.value).toBe("2");
  });

  it("leaves a box without a step alone", () => {
    const el = mount('value="5"');

    const event = press(el, "ArrowUp");

    expect(el.value).toBe("5");
    expect(event.defaultPrevented).toBe(false);
  });

  it("leaves other keys, shortcuts and read-only boxes alone", () => {
    const el = mount('data-step="1" value="5"');

    press(el, "a");
    press(el, "ArrowUp", { ctrlKey: true });
    expect(el.value).toBe("5");
    el.readOnly = true;
    press(el, "ArrowUp");
    expect(el.value).toBe("5");
  });

  it("stops listening once removed", () => {
    const el = mount('data-step="1" value="5"');

    remove();
    press(el, "ArrowUp");

    expect(el.value).toBe("5");
  });
});
