// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

import { describe, expect, it } from "vitest";

import { catalogOf } from "./catalog";
import { LAB_CATALOG } from "../../generated/catalog.generated";
import { frameHead, layoutNode, nodeBox, portPosition, SLOT, TITLE, wirePoint } from "./geometry";
import { addNode, connect, createNode, emptyGraph, framesOf, type LabGraphJson } from "./graph";
import { HISTORY_LIMIT, labHistories } from "./history";
import { arrange, notesAbove } from "./layout";
import { MAP_HEIGHT, MAP_WIDTH, mapFit } from "./minimap";
import { emptyContext, graphStatus, type LabContext } from "./status";
import { fit, gridLevels, homeView, panBy, toGraph, toScreen, zoomAt } from "./viewport";

const catalog = catalogOf(LAB_CATALOG);

const add = (graph: LabGraphJson, type: string, properties: Record<string, unknown> = {}, pos: [number, number] = [0, 0]) => {
  const node = addNode(graph, createNode(catalog.get(type)!, pos));
  Object.assign(node.properties!, properties);
  return node;
};

const wire = (graph: LabGraphJson, from: number, to: number, slot = 0) =>
  connect(graph, catalog, { node: from, slot: 0 }, { node: to, slot });

describe("geometry", () => {
  it("puts a port on its slot row, and on the title of a collapsed node", () => {
    const node = createNode(catalog.get("Arithmetic/add")!, [100, 100]);

    expect(portPosition(node, "input", 1)).toEqual([110, 100 + 1.7 * SLOT]);
    node.flags!["collapsed"] = true;
    expect(portPosition(node, "input", 1)).toEqual([100, 100 - TITLE / 2]);
    expect(nodeBox(node).height).toBe(TITLE);
  });

  it("starts and ends a wire on its ports", () => {
    expect(wirePoint([0, 0], [100, 50], 0)).toEqual([0, 0]);
    expect(wirePoint([0, 0], [100, 50], 1)).toEqual([100, 50]);
  });

  it("makes a node as tall as what it shows", () => {
    const spec = catalog.get("Signal/signal_in")!;
    const node = createNode(spec, [0, 0]);
    const bare = layoutNode(node, spec);
    const told = layoutNode(node, spec, {
      description: "how fast it goes",
      lines: [{ text: "not in this trial", tone: "warn" }],
      buttons: ["open_lab"],
    });

    expect(told.height).toBeGreaterThan(bare.height);
  });

  it("keeps the height a plot was dragged to", () => {
    const spec = catalog.get("Display/inspector")!;
    const node = createNode(spec, [0, 0]);
    node.size = [400, 600];

    expect(layoutNode(node, spec)).toMatchObject({ width: 400, height: 600 });
  });
});

describe("the minimap", () => {
  it("centers everything on it, without stretching it", () => {
    const { scale, offset } = mapFit([
      { x: -1000, y: 0, width: 100, height: 100 },
      { x: 900, y: 100, width: 100, height: 100 },
    ]);
    const on = (x: number, y: number) => [x * scale + offset[0], y * scale + offset[1]];

    expect(on(0, 100)).toEqual([MAP_WIDTH / 2, MAP_HEIGHT / 2]);
    expect(on(-1000, 0)[0]).toBeCloseTo(8);
    expect(on(1000, 200)[0]).toBeCloseTo(MAP_WIDTH - 8);
  });
});

describe("the grid", () => {
  it("is 10 and 100 pixels apart at full size", () => {
    expect(gridLevels(1).map((level) => Math.round(level.spacing))).toEqual([10, 100, 1000]);
  });

  it.each([0.1, 0.37, 1, 2.5, 10])("has a level that is faint and one at full strength at %f", (scale) => {
    const [finest, , coarsest] = gridLevels(scale);

    expect(finest!.spacing).toBeGreaterThanOrEqual(4 - 1e-9);
    expect(finest!.spacing).toBeLessThan(40 + 1e-9);
    expect(coarsest!.strength).toBe(1);
  });

  it("does not jump as one level takes over from another", () => {
    // the finest level passes from 40 pixels apart to 4 here, as a finer one appears
    const [before, after] = [gridLevels(3.999), gridLevels(4.001)];

    expect(after[0]!.strength).toBeCloseTo(0, 2);
    expect(after[1]!.strength).toBeCloseTo(before[0]!.strength, 2);
  });
});

describe("viewport", () => {
  it("turns screen points into graph points and back", () => {
    const view = panBy(zoomAt(homeView(), [50, 50], 2), 10, -4);

    expect(toScreen(view, toGraph(view, [33, 44]))).toEqual([33, 44]);
  });

  it("holds the point under the pointer as it zooms", () => {
    const view = zoomAt(homeView(), [200, 100], 1.5);

    expect(toScreen(view, [200, 100])).toEqual([200, 100]);
  });

  it("fits every box in the window", () => {
    const view = fit([{ x: 0, y: 0, width: 4000, height: 200 }], 800, 600);
    const [left] = toScreen(view, [0, 0]);
    const [right] = toScreen(view, [4000, 0]);

    expect(left).toBeGreaterThanOrEqual(0);
    expect(right).toBeLessThanOrEqual(800);
  });
});

describe("arranging", () => {
  it("sets the nodes in columns by what feeds what and refits the frame", () => {
    const graph = emptyGraph();
    const out = add(graph, "Signal/signal_out");
    const source = add(graph, "Signal/signal_in");
    const filter = add(graph, "Smoothing/low_pass");
    const note = add(graph, "Display/note", {}, [5, 5]);
    wire(graph, source.id, filter.id);
    wire(graph, filter.id, out.id);
    framesOf(graph).push({ title: "all", bounding: [-50, -60, 600, 400] });
    arrange(graph);

    expect(source.pos[0]).toBeLessThan(filter.pos[0]);
    expect(filter.pos[0]).toBeLessThan(out.pos[0]);
    expect(note.pos).toEqual([5, 5]);
    const [x, , width] = framesOf(graph)[0]!.bounding;
    expect(x).toBeLessThan(source.pos[0]);
    expect(x + width).toBeGreaterThan(out.pos[0]);

    notesAbove(graph);
    expect(note.pos[1]).toBeLessThan(source.pos[1]);
  });

  it("puts the top left corner of the frames, or of the nodes without them, on the axes", () => {
    const graph = emptyGraph();
    const node = add(graph, "Signal/signal_in", {}, [700, 300]);
    arrange(graph);

    expect([nodeBox(node).x, nodeBox(node).y]).toEqual([0, 0]);

    framesOf(graph).push({ title: "all", bounding: [-50, -90, 600, 400], font_size: 48 });
    arrange(graph);
    const [x, y] = framesOf(graph)[0]!.bounding;

    expect([x, y]).toEqual([0, 0]);
    // a larger title has more room above the node
    expect(nodeBox(node).y).toBeGreaterThan(frameHead(48));
  });

  it("leaves a pinned frame and what it holds where they are", () => {
    const graph = emptyGraph();
    const inside = add(graph, "Signal/signal_in", {}, [900, 900]);
    const outside = add(graph, "Signal/signal_in", {}, [2000, 2000]);
    framesOf(graph).push({ title: "kept", bounding: [850, 800, 600, 400], flags: { pinned: true } });
    arrange(graph);

    expect(inside.pos).toEqual([900, 900]);
    expect(framesOf(graph)[0]!.bounding).toEqual([850, 800, 600, 400]);
    expect(outside.pos).not.toEqual([2000, 2000]);
  });

  it("leaves a pinned node where it is", () => {
    const graph = emptyGraph();
    const node = add(graph, "Signal/signal_in", {}, [900, 900]);
    node.flags!["pinned"] = true;
    arrange(graph);

    expect(node.pos).toEqual([900, 900]);
  });
});

describe("history", () => {
  it("steps back and forth, one stack for each tab", () => {
    const history = labHistories();
    history.show("a");
    expect(history.record("1")).toBe(false);
    expect(history.record("2")).toBe(true);
    expect(history.record("2")).toBe(false);

    history.show("b");
    expect(history.undo()).toBeNull();
    history.show("a");
    expect(history.undo()).toBe("1");
    expect(history.redo()).toBe("2");
  });

  it("folds a change made in steps into one", () => {
    const history = labHistories();
    history.show("a");
    history.record("1");
    history.outside("a", "1", false);
    history.record("2");
    history.outside("a", "2", true);
    history.record("3");

    expect(history.undo()).toBe("1");
  });

  it("forgets the oldest past its limit", () => {
    const history = labHistories();
    history.show("a");
    for (let i = 0; i < HISTORY_LIMIT + 5; i++) history.record(String(i));
    let steps = 0;
    while (history.undo() !== null) steps++;

    expect(steps).toBe(HISTORY_LIMIT - 1);
  });

  it("rewrites every state for a rename without making a step of it", () => {
    const history = labHistories();
    history.show("a");
    history.record("old 1");
    history.record("old 2");
    history.map((state) => state.replace("old", "new"));
    history.settle("new 2");

    expect(history.undo()).toBe("new 1");
  });
});

describe("status", () => {
  const context = (over: Partial<LabContext> = {}): LabContext => ({ ...emptyContext(), ...over });
  const schema = (name: string, outputs: string[], reads: string[]) => ({
    name,
    outputs,
    signal_in_columns: reads,
    modified: 0,
    valid: true,
    missing: [],
    circular: [],
    is_template: false,
    template_inputs: [],
    template_outputs: [],
  });
  const said = (graph: LabGraphJson, id: number, over: Partial<LabContext> = {}) =>
    graphStatus(graph, catalog, context(over)).nodes.get(id)!;

  it("says a signal is not in the trial and shows what one that is means", () => {
    const graph = emptyGraph();
    const node = add(graph, "Signal/signal_in", { column: "speed" });

    expect(said(graph, node.id).tone).toBe("warn");
    expect(said(graph, node.id, { columns: ["speed"], descriptions: { speed: "how fast" } })).toMatchObject({
      tone: "src",
      lines: [],
      description: "how fast",
    });
  });

  it("warns of two outputs with one name", () => {
    const graph = emptyGraph();
    const a = add(graph, "Signal/signal_out", { label: "v" });
    add(graph, "Signal/signal_out", { label: "v" });

    expect(said(graph, a.id).lines[0]!.text).toBe("duplicate in this lab");
  });

  it("marks what a loop between labs runs through", () => {
    const graph = emptyGraph();
    const source = add(graph, "Signal/signal_in", { column: "Lab/other/y" });
    const filter = add(graph, "Smoothing/low_pass");
    const out = add(graph, "Signal/signal_out", { label: "x" });
    wire(graph, source.id, filter.id);
    wire(graph, filter.id, out.id);
    const over = {
      currentName: "mine",
      columns: ["Lab/other/y"],
      schemas: [schema("other", ["y"], ["Lab/mine/x"])],
    };
    const status = graphStatus(graph, catalog, context(over));

    expect([...status.nodes.values()].map((n) => n.tone)).toEqual(["warn", "warn", "warn"]);
    expect(status.cyclicLinks.size).toBe(2);
    expect(status.nodes.get(source.id)!.buttons).toEqual(["open_lab"]);
  });

  it("asks a rotation for a vector and a base", () => {
    const graph = emptyGraph();
    const source = add(graph, "Signal/signal_in", { column: "v:x" });
    const node = add(graph, "Vector/rotation");
    wire(graph, source.id, node.id);
    const columns = ["v:x", "v:y", "v:z", "q:w", "q:x", "q:y", "q:z"];

    expect(said(graph, node.id, { columns }).lines).toHaveLength(1);
    node.properties!["quat_col"] = "q";
    expect(said(graph, node.id, { columns }).lines).toEqual([]);
  });

  it("asks a growing node for wires while its last input is free", () => {
    const graph = emptyGraph();
    const node = add(graph, "Arithmetic/expression");

    expect(said(graph, node.id).lines[0]!.text).toBe("wire to add inputs");
  });

  it("shows a group as one, with only the button to take it apart", () => {
    const graph = emptyGraph();
    const node = add(graph, "Template/template_ref", { name: "", graph: emptyGraph() });

    expect(said(graph, node.id)).toMatchObject({ group: true, title: "Group", buttons: ["ungroup"], lines: [] });
  });
});
