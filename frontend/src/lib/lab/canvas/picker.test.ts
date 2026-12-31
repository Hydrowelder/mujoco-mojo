// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// @vitest-environment happy-dom
import { afterEach, describe, expect, it, vi } from "vitest";

import { inputCount, inputNames, labPicker, searchNodes, similarEntries, type LabNodeInfo, type LabPickerNode } from "./picker";
import { MEANING_DEBOUNCE_MS } from "../../trial/signals/meaning";

function info(type: string, extra: Partial<LabNodeInfo> = {}): LabNodeInfo {
  return { type, description: "", keywords: [], inputs: ["signal"], required: 1, repeats: false, settings: [], ...extra };
}

function choice(
  name: string,
  choices: string[],
  choice_docs: Record<string, string> = {},
): LabNodeInfo["settings"][number] {
  return { name, description: "", default: choices[0], choices, choice_docs };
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

// a picker that asks no server
const NO_MEANING = { warm: () => Promise.resolve(), search: () => Promise.resolve(null) };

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

  it("finds a node by its keywords, as if finds Select", () => {
    const nodes = [
      node("Logic/select", "Select", { keywords: ["if", "else", "ternary"] }),
      node("Logic/not", "Not", { keywords: ["invert"] }),
    ];

    expect(searchNodes(nodes, "if").map((e) => e.label)).toEqual(["Select"]);
    expect(searchNodes(nodes, "tern").map((e) => e.label)).toEqual(["Select"]);
    expect(searchNodes(nodes, "invert").map((e) => e.label)).toEqual(["Not"]);
  });

  it("does not list a node twice when its title and keywords both match", () => {
    const nodes = [node("Logic/select", "Select", { keywords: ["select"] })];

    expect(searchNodes(nodes, "select")).toHaveLength(1);
  });

  it("finds a choice by what it does", () => {
    const nodes = [
      node("Comparison/compare", "Compare", {
        settings: [choice("operator", ["gt", "lt"], { gt: "a is greater than b", lt: "a is less than b" })],
      }),
    ];
    const found = searchNodes(nodes, "greater");

    expect(found.map((e) => e.label)).toEqual(["Compare · gt"]);
    expect(found[0]?.settings).toEqual({ operator: "gt" });
    // a term too short to mean anything does not list every choice
    expect(searchNodes(nodes, "th").map((e) => e.label)).toEqual([]);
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
    const picker = Object.assign(labPicker(NO_MEANING), { $refs: { list: scrolled }, $nextTick: () => Promise.resolve() });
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
    const picker = Object.assign(labPicker(NO_MEANING), { $refs: {}, $nextTick: () => Promise.resolve() });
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
    const picker = Object.assign(labPicker(NO_MEANING), { $nextTick: (done: () => void) => Promise.resolve(done()), $refs: {} });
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

describe("RAG search in the picker", () => {
  function withMeaning(keys: string[] | null) {
    const meaning = { warm: vi.fn(() => Promise.resolve()), search: vi.fn(() => Promise.resolve(keys)) };
    window.mojoLabNodeList = () => NODES;
    const picker = Object.assign(labPicker(meaning), { $nextTick: (done: () => void) => Promise.resolve(done()), $refs: {} });
    picker.init();
    picker.show({ pos: [0, 0] });
    return { picker, meaning };
  }

  afterEach(() => vi.useRealTimers());

  it("lists the nodes near the query in meaning after the ones the words found", async () => {
    vi.useFakeTimers();
    const { picker, meaning } = withMeaning(["Trigonometry/trig", "Statistics/over_time:max", "Smoothing/rolling_mean"]);

    picker.query = "mean";
    picker.search();
    await vi.advanceTimersByTimeAsync(MEANING_DEBOUNCE_MS);

    expect(meaning.warm).toHaveBeenCalled();
    expect(picker.entries.map((e) => [e.label, !!e.similar])).toEqual([
      ["Across Signals · mean", false],
      ["Over Time · mean", false],
      ["Rolling Mean", false],
      ["Trig", true],
      ["Over Time · max", true],
    ]);
    expect(picker.startsSimilar(3)).toBe(true);
    expect(picker.startsSimilar(4)).toBe(false);
    expect(picker.startsSimilar(2)).toBe(false);
  });

  it("drops an answer for a query that has since changed", async () => {
    vi.useFakeTimers();
    const { picker } = withMeaning(["Trigonometry/trig"]);

    picker.query = "mean";
    picker.search();
    await vi.advanceTimersByTimeAsync(MEANING_DEBOUNCE_MS - 1);
    picker.query = "norm";
    picker.search();
    await vi.advanceTimersByTimeAsync(MEANING_DEBOUNCE_MS);

    expect(picker.entries.map((e) => e.label)).toEqual(["Across Signals · norm", "Trig"]);
  });

  it("adds nothing when there is no search", async () => {
    vi.useFakeTimers();
    const { picker } = withMeaning(null);

    picker.query = "mean";
    picker.search();
    await vi.advanceTimersByTimeAsync(MEANING_DEBOUNCE_MS);

    expect(picker.entries.some((e) => e.similar)).toBe(false);
  });

  it("does not jump to a section by a similar entry", async () => {
    vi.useFakeTimers();
    const { picker } = withMeaning(["Trigonometry/trig"]);

    picker.query = "mean";
    picker.search();
    await vi.advanceTimersByTimeAsync(MEANING_DEBOUNCE_MS);
    picker.jump("Trigonometry");

    expect(picker.entries[picker.selected]?.similar).not.toBe(true);
  });
});

describe("similarEntries", () => {
  it("marks them, skips the listed, unknown and repeated keys, and stops at the limit", () => {
    const keys = ["Statistics/over_time:max", "Made/up", "Trigonometry/trig", "Trigonometry/trig", "Smoothing/rolling_mean"];

    const found = similarEntries(NODES, keys, new Set(["Smoothing/rolling_mean"]), 2);

    expect(found.map((e) => e.label)).toEqual(["Over Time · max", "Trig"]);
    expect(found.every((e) => e.similar)).toBe(true);
    expect(found[0]?.settings).toEqual({ statistic: "max" });
  });

  it("skips a choice the first setting does not have", () => {
    expect(similarEntries(NODES, ["Statistics/over_time:median"], new Set())).toEqual([]);
  });
});
