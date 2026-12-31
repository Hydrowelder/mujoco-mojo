// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// @vitest-environment happy-dom
import { afterEach, describe, expect, it, vi } from "vitest";

import {
  MAX_SHARE,
  SENSAI_WIDTH,
  TOC_WIDTH,
  applyWidth,
  clampWidth,
  describeEdge,
  dragEdge,
  loadWidth,
  saveWidth,
  widthAfterDrag,
} from "./sidebar-width";

afterEach(() => {
  localStorage.clear();
  document.documentElement.style.removeProperty(SENSAI_WIDTH.variable);
  document.body.classList.remove("select-none");
  vi.unstubAllGlobals();
});

describe("a sidebar on each side", () => {
  it("keeps its own key and variable, so the two never share a width", () => {
    expect(SENSAI_WIDTH.key).not.toBe(TOC_WIDTH.key);
    expect(SENSAI_WIDTH.variable).not.toBe(TOC_WIDTH.variable);
    expect([TOC_WIDTH.side, SENSAI_WIDTH.side]).toEqual(["left", "right"]);
  });

  it("is limited by its own bounds, and by the share of a narrow window", () => {
    expect(clampWidth(SENSAI_WIDTH, 100, 1600)).toBe(SENSAI_WIDTH.min);
    expect(clampWidth(SENSAI_WIDTH, 9000, 1600)).toBe(SENSAI_WIDTH.max);
    expect(clampWidth(SENSAI_WIDTH, 9000, 1000)).toBe(1000 * MAX_SHARE);
    // and never below its minimum, whatever the window
    expect(clampWidth(SENSAI_WIDTH, 9000, 300)).toBe(SENSAI_WIDTH.min);
  });

  it("is grown by dragging its edge toward the page: right for the left one, left for the right one", () => {
    expect(widthAfterDrag(TOC_WIDTH, 200, 200, 260, 1600)).toBe(260);
    expect(widthAfterDrag(SENSAI_WIDTH, 480, 1400, 1340, 1600)).toBe(540);
    expect(widthAfterDrag(SENSAI_WIDTH, 480, 1400, 1460, 1600)).toBe(420);
  });
});

describe("the saved width of a sidebar", () => {
  it("is kept apart from the other's", () => {
    saveWidth(SENSAI_WIDTH, 500);
    expect(loadWidth(SENSAI_WIDTH)).toBe(500);
    expect(loadWidth(TOC_WIDTH)).toBeNull();
    saveWidth(SENSAI_WIDTH, null);
    expect(loadWidth(SENSAI_WIDTH)).toBeNull();
  });

  it("is written to its own variable", () => {
    applyWidth(SENSAI_WIDTH, 500);
    expect(document.documentElement.style.getPropertyValue("--sensai-width")).toBe("500px");
    applyWidth(SENSAI_WIDTH, null);
    expect(document.documentElement.style.getPropertyValue("--sensai-width")).toBe("");
  });
});

describe("describeEdge", () => {
  it("tells a screen reader the sidebar's width each time it changes, and keeps it while hidden", () => {
    let resized = () => {};
    const disconnect = vi.fn();
    vi.stubGlobal(
      "ResizeObserver",
      class {
        constructor(changed: () => void) {
          resized = changed;
        }
        observe() {}
        disconnect = disconnect;
      },
    );
    vi.stubGlobal("innerWidth", 1600);
    let width = 320;
    const panel = document.createElement("div");
    panel.getBoundingClientRect = () => ({ width }) as DOMRect;
    const handle = panel.appendChild(document.createElement("div"));
    const cleanups: (() => void)[] = [];

    describeEdge(handle, SENSAI_WIDTH, (undo) => cleanups.push(undo));
    resized();
    expect(handle.getAttribute("aria-valuenow")).toBe("320");
    expect(handle.getAttribute("aria-valuemin")).toBe("320");
    expect(handle.getAttribute("aria-valuemax")).toBe("720");
    expect(handle.getAttribute("aria-valuetext")).toBe("320 pixels wide");

    width = 0;
    resized();
    expect(handle.getAttribute("aria-valuenow")).toBe("320");
    cleanups[0]!();
    expect(disconnect).toHaveBeenCalled();
  });
});

describe("dragEdge", () => {
  // an edge on the left of a panel that is `width` wide
  function edge(width: number) {
    const panel = document.createElement("div");
    panel.getBoundingClientRect = () => ({ width }) as DOMRect;
    const handle = document.createElement("div");
    handle.setPointerCapture = vi.fn();
    panel.appendChild(handle);
    document.body.appendChild(panel);
    return handle;
  }
  const down = (handle: HTMLElement, x: number) => ({ currentTarget: handle, clientX: x, pointerId: 3 }) as unknown as PointerEvent;
  const pointer = (handle: HTMLElement, type: string, x = 0) =>
    handle.dispatchEvent(Object.assign(new Event(type), { clientX: x }));

  it("follows the pointer by the side the sidebar is on, and is done when the edge is let go", () => {
    vi.stubGlobal("innerWidth", 1600);
    const handle = edge(480);
    const widths: number[] = [];
    const done = vi.fn();
    dragEdge(SENSAI_WIDTH, down(handle, 1120), (px) => widths.push(px), done);
    expect(handle.setPointerCapture).toHaveBeenCalledWith(3);
    expect(document.body.classList.contains("select-none")).toBe(true);
    pointer(handle, "pointermove", 1060);
    pointer(handle, "pointermove", 1000);
    expect(widths).toEqual([540, 600]);
    expect(done).not.toHaveBeenCalled();
    pointer(handle, "pointerup");
    expect(done).toHaveBeenCalledOnce();
    expect(document.body.classList.contains("select-none")).toBe(false);
    pointer(handle, "pointermove", 900);
    expect(widths).toHaveLength(2);
  });
});
