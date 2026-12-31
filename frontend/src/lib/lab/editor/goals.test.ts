// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

import { describe, expect, it } from "vitest";

import { LAB_CATALOG } from "../../generated/catalog.generated";
import tours from "../../shell/quick-tours.json";
import { catalogOf } from "./catalog";
import { DEMO_SIGNAL, LAB_GOALS, OTHER_SIGNAL, place, strays, takeBack } from "./goals";
import {
  addNode,
  connect,
  copyNodes,
  createNode,
  emptyGraph,
  pasteNodes,
  type LabGraphJson,
  type LabNodeJson,
} from "./graph";

const catalog = catalogOf(LAB_CATALOG);

// the goals in the order the Lab's tour asks for them
const asked: string[] = [
  ...new Set(tours.signal_lab.steps.flatMap((step) => ("goal" in step && step.goal ? [step.goal] : []))),
];

const make = (graph: LabGraphJson, goal: string): void => LAB_GOALS[goal]!.make(graph, catalog);

const met = (graph: LabGraphJson, goal: string): boolean => LAB_GOALS[goal]!.met(graph);

const wrong = (graph: LabGraphJson, goal: string): string => LAB_GOALS[goal]!.wrong?.(graph, catalog) ?? "";

// the graph as the tour has it when it reaches `goal`
const before = (goal: string): LabGraphJson => {
  const graph = emptyGraph();
  asked.slice(0, asked.indexOf(goal)).forEach((done) => make(graph, done));
  return graph;
};

const add = (graph: LabGraphJson, type: string): LabNodeJson =>
  addNode(graph, createNode(catalog.get(type)!, [0, 0]));

const node = (graph: LabGraphJson, type: string): LabNodeJson => graph.nodes.find((n) => n.type === type)!;

const wire = (graph: LabGraphJson, from: string, to: string, slot = 0): void =>
  void connect(graph, catalog, { node: node(graph, from).id, slot: 0 }, { node: node(graph, to).id, slot });

describe("the Lab tour's goals", () => {
  it("are all asked for by a step, and every step asks for a real one", () => {
    expect([...asked].sort()).toEqual(Object.keys(LAB_GOALS).sort());
  });

  it("are not met by an empty lab", () => {
    expect(asked.filter((goal) => met(emptyGraph(), goal))).toEqual([]);
  });

  it("can each be done in turn, leaving those before them done", () => {
    const graph = emptyGraph();
    asked.forEach((goal, at) => {
      expect([goal, met(graph, goal)]).toEqual([goal, false]);
      make(graph, goal);
      // turning Derivative back on undoes the bypass that the step before it asked for
      const undone = at >= asked.indexOf("restored") ? ["bypassed"] : [];
      expect(asked.slice(0, at + 1).filter((done) => !met(graph, done))).toEqual(undone);
    });
  });

  it.each(asked)("%s can be done on its own", (goal) => {
    const graph = emptyGraph();

    make(graph, goal);

    expect(met(graph, goal)).toBe(true);
  });

  it("add nothing when done again", () => {
    const graph = emptyGraph();
    asked.forEach((goal) => make(graph, goal));
    const built = JSON.stringify(graph);

    asked.forEach((goal) => make(graph, goal));

    expect(JSON.stringify(graph)).toBe(built);
  });

  it("have nothing to say of what was done as asked", () => {
    const graph = emptyGraph();
    for (const goal of asked) {
      expect([goal, wrong(graph, goal)]).toEqual([goal, ""]);
      make(graph, goal);
      expect([goal, wrong(graph, goal), strays(graph, LAB_GOALS[goal]!)]).toEqual([goal, "", []]);
    }
  });
});

describe("what was done instead", () => {
  it("takes off a node picked by mistake", () => {
    const graph = before("inspector");
    add(graph, "Calculus/derivative");

    expect(met(graph, "inspector")).toBe(false);
    expect(takeBack(graph, catalog, LAB_GOALS["inspector"]!)).toBe(
      "That added Derivative, so it was taken off again. This step adds Inspector.",
    );
    expect(graph.nodes.map((n) => n.type)).toEqual(["Signal/signal_in"]);
    expect(takeBack(graph, catalog, LAB_GOALS["inspector"]!)).toBe("");
  });

  it("takes off a second of one the tour already has", () => {
    const graph = before("inspector");
    add(graph, "Signal/signal_in");

    expect(takeBack(graph, catalog, LAB_GOALS["inspector"]!)).toContain("a second Signal In");
    expect(graph.nodes).toHaveLength(1);
  });

  it("leaves a node that is wired into the lab", () => {
    const graph = before("wired");
    add(graph, "Calculus/derivative");
    wire(graph, "Signal/signal_in", "Calculus/derivative");

    expect(takeBack(graph, catalog, LAB_GOALS["signal_out"]!)).toBe("");
    expect(graph.nodes).toHaveLength(4);
  });

  it("names the signal picked by mistake", () => {
    const graph = before("signal_picked");
    node(graph, "Signal/signal_in").properties!["column"] = "Bodies/box2/xpos:x";

    expect(met(graph, "signal_picked")).toBe(false);
    expect(wrong(graph, "signal_picked")).toContain(`This step reads ${DEMO_SIGNAL}`);
  });

  it("catches a wire to what the Inspector plots against, and takes it off when the step is passed over", () => {
    const graph = before("watched");
    wire(graph, "Signal/signal_in", "Display/inspector", 0);

    expect([met(graph, "watched"), wrong(graph, "watched")]).toEqual([
      false,
      "x is what the others are plotted against. Press Ctrl+Z, then drop on signal instead.",
    ]);
    make(graph, "watched");
    expect([met(graph, "watched"), graph.links.length]).toEqual([true, 1]);
  });

  it("catches a drop on the wrong wire, or a Derivative with nothing to work on", () => {
    const beside = before("inserted");
    wire(beside, "Signal/signal_in", "Calculus/derivative");
    wire(beside, "Calculus/derivative", "Display/inspector", 1);
    expect(wrong(beside, "inserted")).toContain("wire to the Inspector");

    const empty = before("inserted");
    wire(empty, "Calculus/derivative", "Signal/signal_out");
    expect(wrong(empty, "inserted")).toContain("has no signal to work on");
  });

  it("catches a line that takes the speed's place", () => {
    const graph = before("inspected");
    wire(graph, "Calculus/derivative", "Display/inspector", 1);

    expect([met(graph, "inspected"), wrong(graph, "inspected")]).toEqual([
      false,
      "That took the speed's place. Drag from Signal In to the empty signal input.",
    ]);
    make(graph, "inspected");
    expect(met(graph, "inspected")).toBe(true);
  });

  it("catches another node bypassed", () => {
    const graph = before("bypassed");
    node(graph, "Signal/signal_in").flags = { bypass: true };

    expect([met(graph, "bypassed"), wrong(graph, "bypassed")]).toEqual([
      false,
      "That bypassed Signal In. Choose Bypass on it again, then bypass Derivative.",
    ]);
  });
});

describe("copying to compare the two boxes", () => {
  const second = (graph: LabGraphJson, type: string): LabNodeJson => graph.nodes.filter((n) => n.type === type)[1]!;

  const paste = (graph: LabGraphJson, ...types: string[]): void => {
    const picked = new Set(types.map((type) => node(graph, type).id));
    pasteNodes(graph, copyNodes(graph, picked), null);
  };

  it("takes a Signal In and a Derivative pasted together, and puts them in their places", () => {
    const graph = before("copied");

    paste(graph, "Signal/signal_in", "Calculus/derivative");
    expect(met(graph, "copied")).toBe(true);
    expect(strays(graph, LAB_GOALS["copied"]!)).toEqual([]);

    place(graph, LAB_GOALS["copied"]!);
    expect(second(graph, "Signal/signal_in").pos).not.toEqual(node(graph, "Signal/signal_in").pos);
    expect(second(graph, "Calculus/derivative").pos).not.toEqual(node(graph, "Calculus/derivative").pos);
  });

  it("takes off one of the two copied alone", () => {
    const graph = before("copied");
    paste(graph, "Signal/signal_in");

    expect(takeBack(graph, catalog, LAB_GOALS["copied"]!)).toBe(
      "That copied only Signal In, so it was taken off again. Select both Signal In and Derivative, then copy.",
    );
    expect(graph.nodes).toHaveLength(4);
  });

  it("says so when the whole lab was copied", () => {
    const graph = before("copied");
    pasteNodes(graph, copyNodes(graph, new Set(graph.nodes.map((n) => n.id))), null);

    expect(met(graph, "copied")).toBe(false);
    expect(wrong(graph, "copied")).toContain("more than the two");
  });

  it("asks for the other box on the copy, not the first Signal In", () => {
    const graph = before("other_picked");

    node(graph, "Signal/signal_in").properties!["column"] = OTHER_SIGNAL;

    expect(met(graph, "other_picked")).toBe(false);
    expect(wrong(graph, "other_picked")).toContain("changed the first Signal In");
  });

  it("asks for the copy's Derivative on the Inspector", () => {
    const graph = before("compared");
    const inspector = node(graph, "Display/inspector");

    void connect(graph, catalog, { node: second(graph, "Signal/signal_in").id, slot: 0 }, { node: inspector.id, slot: 3 });

    expect([met(graph, "compared"), wrong(graph, "compared")]).toEqual([
      false,
      "That plots Signal In 2. Drag from Derivative 2 instead.",
    ]);
  });

  it("has a free input where each step drags to", () => {
    const dragged = tours.signal_lab.steps.flatMap((step) =>
      "to" in step && step.to && step.to.includes("'Inspector'") && step.goal ? [step] : [],
    );

    expect(dragged).toHaveLength(3);
    for (const step of dragged) {
      const port = /\[data-tour='input (\w+)'\]/.exec(step.to)![1];
      const free = node(before(step.goal), "Display/inspector").inputs!.find((i) => i.name === port);
      expect([step.goal, free?.link ?? null, !!free]).toEqual([step.goal, null, true]);
    }
  });
});

it("puts each node picked where it is clear of the others", () => {
  const graph = emptyGraph();
  const places = asked
    .map((goal) => LAB_GOALS[goal]!)
    .filter((goal) => goal.adds)
    .map((goal) => {
      const added = add(graph, goal.adds!);
      place(graph, goal);
      return added.pos.join();
    });

  expect(new Set(places).size).toBe(places.length);
});
