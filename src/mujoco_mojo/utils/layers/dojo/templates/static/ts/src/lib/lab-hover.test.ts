// @vitest-environment happy-dom
import { afterEach, describe, expect, it, vi } from "vitest";

import { hoverInfo, labHover, showValue, type HoveredNode } from "./lab-hover";
import type { LabNodeInfo, LabPickerNode } from "./lab-picker";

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

  it("opens beside the pointer for a node it can describe and closes for any other", () => {
    vi.stubGlobal("innerWidth", 1200);
    vi.stubGlobal("innerHeight", 800);
    window.mojoLabNodeList = nodeList;
    const tip = labHover();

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

  it("stays inside the window", () => {
    vi.stubGlobal("innerWidth", 500);
    vi.stubGlobal("innerHeight", 400);
    window.mojoLabNodeList = nodeList;
    const tip = labHover();

    tip.show(hovered({ x: 480, y: 390 }));

    expect(tip.style).toBe("left:100px;top:40px");
  });
});
