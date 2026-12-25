// @vitest-environment happy-dom
import { beforeEach, describe, expect, it, vi } from "vitest";

import { forwardColumnHandles, noteLayer, type NoteBox } from "./note-layer";

const at: NoteBox = { x: 10, y: 20, width: 260, height: 100, scale: 2 };
const TABLE = "| a | b |\n| --- | --- |\n| 1 | 2 |\n";

let layer: HTMLElement;

// happy-dom has no layout, so the test says when a size changes
let observed: Set<Element>;
let changeSize: () => void;
const resized = vi.fn();
const newLayer = () => noteLayer(layer, resized);

beforeEach(() => {
  observed = new Set();
  resized.mockClear();
  vi.stubGlobal(
    "ResizeObserver",
    class {
      constructor(callback: () => void) {
        changeSize = callback;
      }
      observe(el: Element) {
        observed.add(el);
      }
      unobserve(el: Element) {
        observed.delete(el);
      }
    },
  );
  document.body.innerHTML = "<div></div><canvas></canvas>";
  layer = document.querySelector("div")!;
});

describe("a note's words", () => {
  it("are rendered as a reply's markdown is, a line end kept and a table made the Dojo's", () => {
    newLayer().show({}, `first\nsecond\n\n${TABLE}`, at);

    expect(layer.querySelector(".lab-note > .sensai-md p br")).not.toBeNull();
    expect(layer.querySelector(".data-table-frame > table.data-table .col-handle")).not.toBeNull();
  });

  it("lie where the note's box is on the screen, at the canvas's zoom", () => {
    newLayer().show({}, "hello", at);

    const box = layer.querySelector<HTMLElement>(".lab-note")!;
    expect(box.style.transform).toBe("translate(10px,20px) scale(2)");
    expect(box.style.width).toBe("260px");
  });

  it("are rendered again only when they change", () => {
    const notes = newLayer();
    const key = {};
    notes.show(key, "one", at);
    const first = layer.querySelector("p");

    notes.show(key, "one", { ...at, x: 11 });
    expect(layer.querySelector("p")).toBe(first);

    notes.show(key, "two", at);
    expect(layer.querySelector("p")!.textContent).toBe("two");
    expect(layer.querySelectorAll(".lab-note")).toHaveLength(1);
  });

  it("say when the room they take changes, until their note goes", () => {
    const notes = newLayer();
    notes.show({}, "hello", at);
    expect([...observed]).toEqual([layer.querySelector(".sensai-md")]);

    changeSize();
    expect(resized).toHaveBeenCalledOnce();

    notes.keep(new Set());
    expect(observed.size).toBe(0);
  });

  it("go when their note does", () => {
    const notes = newLayer();
    const kept = {};
    notes.show(kept, "kept", at);
    notes.show({}, "gone", at);

    notes.keep(new Set([kept]));

    expect(layer.textContent.trim()).toBe("kept");
  });
});

describe("a column handle in a note", () => {
  it("is given the presses the canvas over it gets, and keeps them from the canvas", () => {
    const notes = newLayer();
    const key = {};
    notes.show(key, TABLE, at);
    const handle = layer.querySelector<HTMLElement>(".col-handle")!;
    // happy-dom has no layout
    handle.getBoundingClientRect = () => ({ left: 0, right: 10, top: 0, bottom: 10 }) as DOMRect;
    const canvas = document.querySelector("canvas")!;
    const passed = vi.fn();
    const dragged = vi.fn();
    handle.addEventListener("pointerdown", passed);
    forwardColumnHandles(canvas, notes, () => key);
    canvas.addEventListener("pointerdown", dragged);

    canvas.dispatchEvent(new PointerEvent("pointerdown", { clientX: 5, clientY: 5, button: 0, cancelable: true }));
    expect(passed).toHaveBeenCalledOnce();
    expect(dragged).not.toHaveBeenCalled();

    canvas.dispatchEvent(new PointerEvent("pointerdown", { clientX: 50, clientY: 5, button: 0, cancelable: true }));
    expect(passed).toHaveBeenCalledOnce();
    expect(dragged).toHaveBeenCalledOnce();
  });
});
