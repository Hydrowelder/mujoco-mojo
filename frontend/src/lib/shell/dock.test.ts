// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// @vitest-environment happy-dom
import { afterEach, describe, expect, it, vi } from "vitest";

import { announceResize, dockVariable, setDock } from "./dock";

const read = (name: string) => document.documentElement.style.getPropertyValue(name);

afterEach(() => {
  setDock("left", null);
  setDock("right", null);
});

describe("announceResize", () => {
  // a frame later, so a plot measures the page after its width changed
  it("sends a window resize on the next frame", () => {
    const frames: FrameRequestCallback[] = [];
    vi.stubGlobal("requestAnimationFrame", (frame: FrameRequestCallback) => frames.push(frame));
    const resized = vi.fn();
    window.addEventListener("resize", resized);
    announceResize();
    expect(resized).not.toHaveBeenCalled();
    frames.forEach((frame) => frame(0));
    expect(resized).toHaveBeenCalledOnce();
    window.removeEventListener("resize", resized);
    vi.unstubAllGlobals();
  });
});

describe("setDock", () => {
  it("names a variable for each side", () => {
    expect(dockVariable("left")).toBe("--dock-left");
    expect(dockVariable("right")).toBe("--dock-right");
  });

  it("reserves room on one side without touching the other", () => {
    setDock("left", "var(--toc-room)");
    expect(read("--dock-left")).toBe("var(--toc-room)");
    expect(read("--dock-right")).toBe("");
  });

  it("gives the room back with null", () => {
    setDock("right", "20rem");
    setDock("right", null);
    expect(read("--dock-right")).toBe("");
  });
});
