// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// @vitest-environment happy-dom
import { afterEach, describe, expect, it, vi } from "vitest";

import { hoverInfo, labHover, placeTip, pushedBack, showValue, type HoveredNode } from "./hover";
import type { LabNodeInfo, LabPickerNode } from "./picker";

const COMPARE: LabNodeInfo = {
  type: "Comparison/compare",
  description: "1 where a is greater than b, else 0.",
  keywords: [],
  inputs: ["a", "b"],
  required: 2,
  repeats: false,
  settings: [
    {
      name: "operator",
      description: "How a and b are compared.",
      default: "gt",
      choices: ["gt", "lt"],
      choice_docs: { gt: "a is greater than b", lt: "a is less than b" },
    },
  ],
};

function hovered(extra: Partial<HoveredNode> = {}): HoveredNode {
  return { type: "Comparison/compare", title: "Compare", properties: {}, x: 100, y: 50, ...extra };
}

afterEach(() => vi.unstubAllGlobals());

describe("hoverInfo", () => {
  it("says what a node does, takes and is set to, with what its choice does", () => {
    const info = hoverInfo(hovered({ properties: { operator: "lt" } }), [COMPARE]);

    expect(info?.title).toBe("Compare");
    expect(info?.description).toContain("greater than");
    expect(info?.inputs).toBe("a, b");
    expect(info?.settings).toEqual([
      { name: "operator", value: "lt", description: "How a and b are compared.", choice: "a is less than b" },
    ]);
  });

  it("shows a setting that was never changed at its default", () => {
    const info = hoverInfo(hovered(), [COMPARE]);

    expect(info?.settings[0]?.value).toBe("gt");
    expect(info?.settings[0]?.choice).toBe("a is greater than b");
  });

  it("falls back on the node's own description when the catalog has none, and says nothing without either", () => {
    expect(hoverInfo(hovered({ type: "Template/template_in", desc: "An input of a template." }), [])?.description).toBe(
      "An input of a template.",
    );
    expect(hoverInfo(hovered({ type: "Made/up" }), [])).toBeNull();
  });

  it("says how many nodes a group holds, and how to open it", () => {
    const one = hoverInfo(hovered({ type: "Template/template_ref", title: "Group", held: 1 }), []);
    const many = hoverInfo(hovered({ type: "Template/template_ref", title: "Group", held: 4 }), []);

    expect(one?.description).toContain("A group of 1 node,");
    expect(many?.description).toContain("A group of 4 nodes,");
    expect(many?.description).toContain("Ctrl+Shift+G");
  });
});

describe("showValue", () => {
  it("writes each kind of value so it can be read", () => {
    expect(showValue(null)).toBe("not set");
    expect(showValue(undefined)).toBe("not set");
    expect(showValue("")).toBe("empty");
    expect(showValue("sin")).toBe("sin");
    expect(showValue(2.5)).toBe("2.5");
    expect(showValue(false)).toBe("false");
  });
});

describe("labHover", () => {
  function nodeList(): LabPickerNode[] {
    return [{ type: COMPARE.type, title: "Compare", info: COMPARE }];
  }

  function mounted(width: number, height: number) {
    const el = document.createElement("div");
    Object.defineProperty(el, "offsetWidth", { value: width });
    Object.defineProperty(el, "offsetHeight", { value: height });
    const nextTick = (callback?: () => void) => {
      callback?.();
      return Promise.resolve();
    };
    return Object.assign(labHover(), { $el: el, $nextTick: nextTick });
  }

  it("opens beside the pointer for a node it can describe and closes for any other", () => {
    vi.stubGlobal("innerWidth", 1200);
    vi.stubGlobal("innerHeight", 800);
    window.mojoLabNodeList = nodeList;
    const tip = mounted(384, 200);

    tip.show(hovered());
    expect(tip.open).toBe(true);
    expect(tip.info?.title).toBe("Compare");
    expect(tip.style).toBe("left:116px;top:66px");

    tip.show(hovered({ type: "Made/up" }));
    expect(tip.open).toBe(false);
    tip.show(hovered());
    tip.show(null);
    expect(tip.open).toBe(false);
  });

  it("goes to the other side of the pointer at the right and bottom edges", () => {
    vi.stubGlobal("innerWidth", 600);
    vi.stubGlobal("innerHeight", 500);
    window.mojoLabNodeList = nodeList;
    const tip = mounted(384, 200);

    tip.show(hovered({ x: 480, y: 450 }));

    expect(tip.style).toBe("left:80px;top:234px");
  });

  it("keeps clear of a sidebar docked on the right", () => {
    vi.stubGlobal("innerWidth", 1200);
    vi.stubGlobal("innerHeight", 800);
    window.mojoLabNodeList = nodeList;
    const tip = mounted(384, 200);
    const overlay = document.createElement("div");
    overlay.dataset.tourArea = "Signal Lab";
    overlay.getBoundingClientRect = () => ({ left: 0, top: 0, right: 800, bottom: 800, width: 800, height: 800 }) as DOMRect;
    overlay.append(tip.$el);

    tip.show(hovered({ x: 500, y: 100 }));

    expect(tip.left).toBe(100);
  });
});

describe("pushedBack", () => {
  it("moves a span in from the edge it passes, and leaves one that fits", () => {
    expect(pushedBack(700, 1100, 8, 992)).toBe(-108);
    expect(pushedBack(-20, 300, 8, 992)).toBe(28);
    expect(pushedBack(100, 300, 8, 992)).toBe(0);
    expect(pushedBack(0, 1200, 8, 992)).toBe(8);
  });
});

describe("placeTip", () => {
  const bounds = { left: 0, top: 0, right: 1000, bottom: 600 };
  const size = { width: 300, height: 200 };

  it("prefers the right of and below the pointer", () => {
    expect(placeTip({ x: 100, y: 100 }, size, bounds)).toEqual({ left: 116, top: 116, maxHeight: null });
  });

  it("flips left and up when the right and bottom have no room", () => {
    expect(placeTip({ x: 900, y: 550 }, size, bounds)).toEqual({ left: 584, top: 334, maxHeight: null });
  });

  it("is held inside when neither side fits the width", () => {
    expect(placeTip({ x: 100, y: 100 }, { width: 950, height: 100 }, bounds).left).toBe(8);
  });

  it("scrolls in the larger side when the note fits in neither", () => {
    const tall = { width: 300, height: 500 };

    expect(placeTip({ x: 100, y: 200 }, tall, bounds)).toEqual({ left: 116, top: 216, maxHeight: 376 });
    expect(placeTip({ x: 100, y: 400 }, tall, bounds)).toEqual({ left: 116, top: 8, maxHeight: 376 });
  });
});
