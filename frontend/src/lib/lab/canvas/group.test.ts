// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

import { describe, expect, it } from "vitest";

import { groupNodes, groupable, isGroup, ungroupNode, type LabGraphJson, type LabNodeJson } from "./group";

function node(id: number, type: string, x: number, inputs: number, outputs: number, properties = {}): LabNodeJson {
  return {
    id,
    type,
    pos: [x, 100],
    size: [180, 60],
    properties,
    inputs: Array.from({ length: inputs }, (_, i) => ({ name: `i${i}`, type: "series", link: null })),
    outputs: Array.from({ length: outputs }, () => ({ name: "signal", type: "series", links: [] as number[] })),
  };
}

// wires `from` to `to`, keeping the nodes' own records of it
function wire(graph: LabGraphJson, from: number, slot: number, to: number, toSlot: number): void {
  const id = (graph.last_link_id ?? 0) + 1;
  graph.last_link_id = id;
  graph.links.push([id, from, slot, to, toSlot, "series"]);
  graph.nodes.find((n) => n.id === from)?.outputs?.[slot]?.links?.push(id);
  const input = graph.nodes.find((n) => n.id === to)?.inputs?.[toSlot];
  if (input) input.link = id;
}

// x and y come in; add(x, y) then scale; the result goes out, and y also goes straight to a second output
function lab(): LabGraphJson {
  const graph: LabGraphJson = {
    nodes: [
      node(1, "Signal/signal_in", 0, 0, 1, { column: "x" }),
      node(2, "Signal/signal_in", 0, 0, 1, { column: "y" }),
      node(3, "Arithmetic/add", 300, 2, 1),
      node(4, "Smoothing/scale", 600, 1, 1, { factor: 2 }),
      node(5, "Signal/signal_out", 900, 1, 0, { label: "result" }),
      node(6, "Signal/signal_out", 900, 1, 0, { label: "other" }),
    ],
    links: [],
    last_node_id: 6,
    last_link_id: 0,
  };
  wire(graph, 1, 0, 3, 0);
  wire(graph, 2, 0, 3, 1);
  wire(graph, 3, 0, 4, 0);
  wire(graph, 4, 0, 5, 0);
  wire(graph, 4, 0, 6, 0);
  return graph;
}

const pairs = (graph: LabGraphJson): string[] =>
  graph.links.map(([, from, slot, to, toSlot]) => `${from}.${slot}>${to}.${toSlot}`).sort();

describe("groupNodes", () => {
  it("replaces the nodes with one that holds them, wired as they were", () => {
    const grouped = groupNodes(lab(), [3, 4]);

    expect(grouped).not.toBeNull();
    const group = grouped?.nodes.find((n) => isGroup(n));
    expect(grouped?.nodes.map((n) => n.id).sort()).toEqual([1, 2, 5, 6, group?.id].sort());
    expect(group?.properties?.["name"]).toBe("");
    expect(group?.inputs?.map((i) => i.name)).toEqual(["x", "y"]);
    // the one signal that fed both outputs goes out of the group twice
    expect(group?.outputs?.map((o) => o.name)).toEqual(["result", "other"]);
    expect(pairs(grouped as LabGraphJson)).toEqual(
      [`1.0>${group?.id}.0`, `2.0>${group?.id}.1`, `${group?.id}.0>5.0`, `${group?.id}.1>6.0`].sort(),
    );
  });

  it("holds the nodes with a Template In for each signal and a Template Out for each wire out", () => {
    const grouped = groupNodes(lab(), [3, 4]);
    const held = grouped?.nodes.find((n) => isGroup(n))?.properties?.["graph"] as LabGraphJson;

    const kinds = held.nodes.map((n) => n.type.split("/").pop());
    expect(kinds).toEqual(["template_in", "template_in", "add", "scale", "template_out", "template_out"]);
    expect(held.nodes.filter((n) => n.type.endsWith("template_in")).map((n) => n.properties?.["label"])).toEqual([
      "x",
      "y",
    ]);
    // every wire in the held graph has both of its ends in it, and its nodes' own records agree
    const ids = new Set(held.nodes.map((n) => n.id));
    for (const [id, from, slot, to, toSlot] of held.links) {
      expect(ids.has(from) && ids.has(to)).toBe(true);
      expect(held.nodes.find((n) => n.id === from)?.outputs?.[slot]?.links).toContain(id);
      expect(held.nodes.find((n) => n.id === to)?.inputs?.[toSlot]?.link).toBe(id);
    }
  });

  it("feeds a signal in once however many grouped nodes it fed", () => {
    const graph = lab();
    wire(graph, 1, 0, 4, 0);
    const grouped = groupNodes(graph, [3, 4]);
    const group = grouped?.nodes.find((n) => isGroup(n));

    expect(group?.inputs?.map((i) => i.name)).toEqual(["x", "y"]);
    expect(grouped?.nodes.find((n) => n.id === 1)?.outputs?.[0]?.links).toHaveLength(1);
  });

  it("gives ports their own names when two signals would be called the same", () => {
    const graph = lab();
    graph.nodes[1] = node(2, "Signal/signal_in", 0, 0, 1, { column: "x" });
    const grouped = groupNodes(graph, [3, 4]);

    expect(grouped?.nodes.find((n) => isGroup(n))?.inputs?.map((i) => i.name)).toEqual(["x", "x_2"]);
  });

  it("leaves a Signal Out outside, and refuses a selection of nothing else", () => {
    expect(groupable(lab(), [4, 5]).map((n) => n.id)).toEqual([4]);
    expect(groupNodes(lab(), [5, 6])).toBeNull();
  });

  it("does not change the graph it is given", () => {
    const before = JSON.stringify(lab());
    const graph = lab();
    groupNodes(graph, [3, 4]);

    expect(JSON.stringify(graph)).toBe(before);
  });
});

describe("ungroupNode", () => {
  it("puts the nodes back where they were, wired to what the group was", () => {
    const grouped = groupNodes(lab(), [3, 4]) as LabGraphJson;
    const group = grouped.nodes.find((n) => isGroup(n)) as LabNodeJson;
    const back = ungroupNode(grouped, group.id) as LabGraphJson;

    const add = back.nodes.find((n) => n.type === "Arithmetic/add");
    const scale = back.nodes.find((n) => n.type === "Smoothing/scale");
    expect(back.nodes).toHaveLength(6);
    expect(back.nodes.some((n) => isGroup(n))).toBe(false);
    expect(add?.pos).toEqual([300, 100]);
    expect(pairs(back)).toEqual(
      [`1.0>${add?.id}.0`, `2.0>${add?.id}.1`, `${add?.id}.0>${scale?.id}.0`, `${scale?.id}.0>5.0`, `${scale?.id}.0>6.0`].sort(),
    );
    // the nodes' own records agree with the wires
    for (const [id, from, slot, to, toSlot] of back.links) {
      expect(back.nodes.find((n) => n.id === from)?.outputs?.[slot]?.links).toContain(id);
      expect(back.nodes.find((n) => n.id === to)?.inputs?.[toSlot]?.link).toBe(id);
    }
  });

  it("moves the nodes with the group", () => {
    const grouped = groupNodes(lab(), [3, 4]) as LabGraphJson;
    const group = grouped.nodes.find((n) => isGroup(n)) as LabNodeJson;
    group.pos = [group.pos[0] + 50, group.pos[1] + 20];
    const back = ungroupNode(grouped, group.id) as LabGraphJson;

    expect(back.nodes.find((n) => n.type === "Arithmetic/add")?.pos).toEqual([350, 120]);
  });

  it("joins a signal that goes straight through the group to what it fed", () => {
    const graph: LabGraphJson = {
      nodes: [node(1, "Signal/signal_in", 0, 0, 1, { column: "x" }), node(2, "Smoothing/scale", 300, 1, 1), node(3, "Signal/signal_out", 600, 1, 0)],
      links: [],
      last_node_id: 3,
      last_link_id: 0,
    };
    wire(graph, 1, 0, 2, 0);
    wire(graph, 2, 0, 3, 0);
    const grouped = groupNodes(graph, [2]) as LabGraphJson;
    const group = grouped.nodes.find((n) => isGroup(n)) as LabNodeJson;
    const held = group.properties?.["graph"] as LabGraphJson;
    // an input wired straight to an output inside the group
    const inPort = held.nodes.find((n) => n.type.endsWith("template_in")) as LabNodeJson;
    const outPort = held.nodes.find((n) => n.type.endsWith("template_out")) as LabNodeJson;
    held.nodes = [inPort, outPort];
    held.links = [];
    wire(held, inPort.id, 0, outPort.id, 0);

    const back = ungroupNode(grouped, group.id) as LabGraphJson;

    expect(pairs(back)).toEqual(["1.0>3.0"]);
  });

  it("is refused for a node that is not a group", () => {
    expect(ungroupNode(lab(), 3)).toBeNull();
    expect(ungroupNode(lab(), 99)).toBeNull();
  });

  it("does not change the graph it is given", () => {
    const grouped = groupNodes(lab(), [3, 4]) as LabGraphJson;
    const group = grouped.nodes.find((n) => isGroup(n)) as LabNodeJson;
    const before = JSON.stringify(grouped);
    ungroupNode(grouped, group.id);

    expect(JSON.stringify(grouped)).toBe(before);
  });
});

describe("isGroup", () => {
  it("is a Template node with a held graph and no saved name", () => {
    const held = { nodes: [], links: [] };

    expect(isGroup({ ...node(1, "Template/template_ref", 0, 0, 0, { name: "", graph: held }) })).toBe(true);
    expect(isGroup(node(1, "Template/template_ref", 0, 0, 0, { name: "saved", graph: held }))).toBe(false);
    expect(isGroup(node(1, "Template/template_ref", 0, 0, 0, { name: "" }))).toBe(false);
    expect(isGroup(node(1, "Arithmetic/add", 0, 0, 0, { name: "", graph: held }))).toBe(false);
  });
});
