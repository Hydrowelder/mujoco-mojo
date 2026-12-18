// @vitest-environment happy-dom
import { afterEach, describe, expect, it, vi } from "vitest";

import { inputCount, inputNames, labPicker, searchNodes, type LabNodeInfo, type LabPickerNode } from "./lab-picker";

function info(type: string, extra: Partial<LabNodeInfo> = {}): LabNodeInfo {
  return { type, description: "", inputs: ["signal"], required: 1, repeats: false, settings: [], ...extra };
}

function choice(name: string, choices: string[]): LabNodeInfo["settings"][number] {
  return { name, description: "", default: choices[0], choices };
}

function node(type: string, title: string, extra: Partial<LabNodeInfo> = {}): LabPickerNode {
  return { type, title, info: info(type, extra) };
}

const NODES: LabPickerNode[] = [
  node("Smoothing/rolling_mean", "Rolling Mean"),
  node("Statistics/over_time", "Over Time", { settings: [choice("statistic", ["mean", "max"])] }),
  node("Statistics/across_signals", "Across Signals", {
    description: "Combines signals sample by sample",
    inputs: ["x0", "x1"],
    required: 2,
    repeats: true,
    settings: [choice("statistic", ["mean", "norm"])],
  }),
  node("Trigonometry/trig", "Trig", { settings: [choice("func", ["sin", "asin", "sinh"])] }),
  { type: "Template/template_in", title: "Template In", desc: "An input of a template." },
];

const labels = (query: string): string[] => searchNodes(NODES, query).map((e) => e.label);

afterEach(() => vi.unstubAllGlobals());

describe("searchNodes", () => {
  it("lists every node once by category, the categories alphabetical, when nothing is typed", () => {
    expect(labels("  ")).toEqual(["Rolling Mean", "Over Time", "Across Signals", "Template In", "Trig"]);
  });

  it("offers a node already set to the choice a search names", () => {
    const found = searchNodes(NODES, "mean");

    expect(found.map((e) => e.label)).toEqual(["Across Signals · mean", "Over Time · mean", "Rolling Mean"]);
    expect(found[0]?.settings).toEqual({ statistic: "mean" });
    expect(found[2]?.settings).toEqual({});
  });

  it("finds a choice by its start, and by its arc name", () => {
    expect(labels("sin")).toEqual(["Trig · sin", "Trig · sinh"]);
    expect(labels("arcsin")).toEqual(["Trig · asin"]);
    expect(labels("norm")).toEqual(["Across Signals · norm"]);
  });

  it("keeps a search's matches by category, the best match first", () => {
    const nodes = [node("Math/last", "Zab"), node("Other/long", "Abc"), node("Math/first", "Ab")];

    expect(searchNodes(nodes, "ab").map((e) => e.label)).toEqual(["Ab", "Zab", "Abc"]);
  });

  it("searches what a node does when its name does not match", () => {
    expect(labels("sample by")).toEqual(["Across Signals"]);
    expect(labels("template")).toEqual(["Template In"]);
    expect(labels("zzz")).toEqual([]);
  });
});

describe("sections", () => {
  it("lists them once, and jumping to one selects its first node", () => {
    const scrolled = { scrollTop: 0, querySelector: () => null };
    const picker = Object.assign(labPicker(), { $refs: { list: scrolled }, $nextTick: () => Promise.resolve() });
    vi.stubGlobal("window", { mojoLabNodeList: () => NODES });
    picker.show({ pos: [0, 0] });
    picker.query = "mean";
    picker.search();

    expect(picker.categories).toEqual(["Smoothing", "Statistics", "Template", "Trigonometry"]);
    picker.jump("Trigonometry");

    expect(picker.query).toBe("");
    expect(picker.current?.label).toBe("Trig");
  });

  it("keeps the search when the section has a match", () => {
    const picker = Object.assign(labPicker(), { $refs: {}, $nextTick: () => Promise.resolve() });
    vi.stubGlobal("window", { mojoLabNodeList: () => NODES });
    picker.show({ pos: [0, 0] });
    picker.query = "mean";
    picker.search();
    picker.jump("Smoothing");

    expect(picker.query).toBe("mean");
    expect(picker.current?.label).toBe("Rolling Mean");
  });
});

describe("inputs", () => {
  it("counts fixed, optional and growing inputs", () => {
    expect(inputCount(info("a/b"))).toBe("1");
    expect(inputCount(info("a/b", { inputs: ["signal", "wrt"] }))).toBe("1-2");
    expect(inputCount(info("a/b", { inputs: ["x0", "x1"], required: 2, repeats: true }))).toBe("2+");
  });

  it("names them", () => {
    expect(inputNames(info("a/b", { inputs: ["signal", "wrt"] }))).toBe("signal, wrt (optional)");
    expect(inputNames(info("a/b", { inputs: ["x0"], repeats: true }))).toBe("x0, and more as you wire them");
    expect(inputNames(info("a/b", { inputs: [], required: 0 }))).toBe("none");
  });
});

describe("labPicker", () => {
  function opened() {
    const added = vi.fn();
    window.mojoLabNodeList = () => NODES;
    window.mojoLabAddNode = added;
    const picker = Object.assign(labPicker(), { $nextTick: (done: () => void) => Promise.resolve(done()), $refs: {} });
    picker.init();
    picker.show({ pos: [3, 4] });
    return { picker, added };
  }

  it("adds the node the arrow keys chose, where the picker was opened", () => {
    const { picker, added } = opened();
    picker.query = "mean";
    picker.search();
    picker.move(1);
    picker.add();

    expect(added).toHaveBeenCalledWith("Statistics/over_time", { statistic: "mean" }, { pos: [3, 4] });
    expect(picker.open).toBe(false);
  });

  it("wraps around the list", () => {
    const { picker } = opened();
    picker.move(-1);

    expect(picker.current?.label).toBe("Trig");
  });

  it("closes for Escape only while it is open", () => {
    const { picker, added } = opened();

    expect(window.mojoLabClosePicker?.()).toBe(true);
    expect(window.mojoLabClosePicker?.()).toBe(false);
    picker.add();
    expect(added).not.toHaveBeenCalled();
  });
});
