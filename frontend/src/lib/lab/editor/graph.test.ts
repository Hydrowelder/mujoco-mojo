// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

import { describe, expect, it } from "vitest";

import { catalogOf } from "./catalog";
import { LAB_CATALOG } from "../../generated/catalog.generated";
import { extractNodes } from "./extract";
import {
  addNode,
  canonical,
  connect,
  copyNodes,
  createNode,
  disconnectInput,
  emptyGraph,
  findNode,
  loadGraph,
  pasteNodes,
  removeNodes,
  setPorts,
  type LabGraphJson,
} from "./graph";

const catalog = catalogOf(LAB_CATALOG);

function build(...types: string[]): { graph: LabGraphJson; ids: number[] } {
  const graph = emptyGraph();
  const ids = types.map((type, i) => addNode(graph, createNode(catalog.get(type)!, [i * 300, 100])).id);
  return { graph, ids };
}

const wire = (graph: LabGraphJson, from: number, to: number, slot = 0, fromSlot = 0) =>
  connect(graph, catalog, { node: from, slot: fromSlot }, { node: to, slot });

const inputs = (graph: LabGraphJson, id: number) => findNode(graph, id)!.inputs!.map((i) => i.name);

describe("loading a saved lab", () => {
  it("gives back every node type as it was saved", () => {
    const { graph } = build(...LAB_CATALOG.map((s) => s.type));
    const loaded = loadGraph(graph, catalog);

    expect(loaded).toEqual(graph);
    expect(canonical(loaded)).toBe(canonical(graph));
  });

  it("keeps what it knows nothing about and drops what only went with a theme", () => {
    const saved = {
      ...emptyGraph(),
      custom: { kept: true },
      nodes: [
        {
          id: 4,
          type: "Old/unknown",
          pos: { "0": 10, "1": 20 },
          size: { "0": 100, "1": 40 },
          color: "#123456",
          bgcolor: "#000000",
          widgets_values: [1],
          properties: { a: 1 },
          extra_field: "stays",
        },
      ],
    };
    const loaded = loadGraph(saved, catalog);

    expect(loaded["custom"]).toEqual({ kept: true });
    expect(loaded.nodes[0]).toEqual({
      id: 4,
      type: "Old/unknown",
      pos: [10, 20],
      size: [100, 40],
      flags: {},
      properties: { a: 1 },
      extra_field: "stays",
    });
  });

  it("fills in the settings an older node lacks", () => {
    const saved = { ...emptyGraph(), nodes: [{ id: 1, type: "Bounding/clip", pos: [0, 0], properties: { min: 2 } }] };

    expect(loadGraph(saved, catalog).nodes[0]!.properties).toEqual({ min: 2, max: null });
  });

  it("drops a wire to a slot that is not there", () => {
    const { graph, ids } = build("Signal/signal_in", "Signal/signal_out");
    wire(graph, ids[0]!, ids[1]!);
    graph.links.push([9, 77, 0, ids[1]!, 0, "series"]);

    expect(loadGraph(graph, catalog).links).toHaveLength(1);
  });

  it("is not a change to lose the colors and widget values an older editor wrote", () => {
    const { graph } = build("Signal/signal_in");
    const older = JSON.parse(JSON.stringify(graph)) as LabGraphJson;
    Object.assign(older.nodes[0]!, { color: "#fff", widgets_values: ["time"], order: 3 });

    expect(canonical(loadGraph(older, catalog))).toBe(canonical(older));
    expect(canonical(older)).toBe(canonical(graph));
  });
});

describe("wiring", () => {
  it("writes a wire at both ends and takes the place of the one there", () => {
    const { graph, ids } = build("Signal/signal_in", "Signal/constant", "Signal/signal_out");
    const [a, b, out] = ids as [number, number, number];
    wire(graph, a, out);
    wire(graph, b, out);

    expect(graph.links).toHaveLength(1);
    expect(findNode(graph, a)!.outputs![0]!.links).toEqual([]);
    expect(findNode(graph, out)!.inputs![0]!.link).toBe(graph.links[0]![0]);
  });

  it("refuses a node wired to itself or a slot that is not there", () => {
    const { graph, ids } = build("Smoothing/low_pass");

    expect(wire(graph, ids[0]!, ids[0]!)).toBeNull();
    expect(wire(graph, ids[0]!, 99)).toBeNull();
  });

  it("grows an input as the last is wired, and drops the spares as they empty", () => {
    const { graph, ids } = build("Signal/signal_in", "Arithmetic/expression");
    const [signal, expression] = ids as [number, number];
    wire(graph, signal, expression, 0);
    expect(inputs(graph, expression)).toEqual(["a", "b"]);

    wire(graph, signal, expression, 1);
    expect(inputs(graph, expression)).toEqual(["a", "b", "c"]);
    wire(graph, signal, expression, 2);
    expect(inputs(graph, expression)).toEqual(["a", "b", "c", "d"]);

    disconnectInput(graph, catalog, expression, 2);
    expect(inputs(graph, expression)).toEqual(["a", "b", "c"]);
  });

  it("keeps a renamed input when pruning", () => {
    const { graph, ids } = build("Signal/signal_in", "Arithmetic/expression");
    const [signal, expression] = ids as [number, number];
    wire(graph, signal, expression, 1);
    findNode(graph, expression)!.inputs![2]!.label = "mass";
    disconnectInput(graph, catalog, expression, 1);

    expect(inputs(graph, expression)).toEqual(["a", "b", "c"]);
  });

  it("drops a removed node's wires from the nodes left", () => {
    const { graph, ids } = build("Signal/signal_in", "Smoothing/low_pass", "Signal/signal_out");
    const [a, b, c] = ids as [number, number, number];
    wire(graph, a, b);
    wire(graph, b, c);
    removeNodes(graph, catalog, new Set([b]));

    expect(graph.links).toEqual([]);
    expect(findNode(graph, a)!.outputs![0]!.links).toEqual([]);
    expect(findNode(graph, c)!.inputs![0]!.link).toBeNull();
  });

  it("keeps the wires of ports that did not change", () => {
    const { graph, ids } = build("Signal/signal_in", "Template/template_ref");
    const node = findNode(graph, ids[1]!)!;
    expect(setPorts(graph, catalog, node, ["x"], ["y"])).toBe(true);
    wire(graph, ids[0]!, node.id);

    expect(setPorts(graph, catalog, node, ["x"], ["y"])).toBe(false);
    expect(graph.links).toHaveLength(1);
    expect(setPorts(graph, catalog, node, ["z"], ["y"])).toBe(true);
    expect(graph.links).toHaveLength(0);
  });
});

describe("copying nodes", () => {
  it("brings the wires between them and not the ones leaving", () => {
    const { graph, ids } = build("Signal/signal_in", "Smoothing/low_pass", "Signal/signal_out");
    wire(graph, ids[0]!, ids[1]!);
    wire(graph, ids[1]!, ids[2]!);
    const added = pasteNodes(graph, copyNodes(graph, new Set([ids[0]!, ids[1]!])), [0, 500]);

    expect(added.map((n) => n.pos)).toEqual([
      [0, 500],
      [300, 500],
    ]);
    expect(graph.links).toHaveLength(3);
    expect(added[1]!.outputs![0]!.links).toBeNull();
  });
});

describe("extracting a selection as a lab", () => {
  it("puts a template port wherever a wire crossed", () => {
    const { graph, ids } = build("Signal/signal_in", "Arithmetic/expression", "Signal/signal_out");
    const [signal, expression, out] = ids as [number, number, number];
    findNode(graph, signal)!.properties!["column"] = "speed";
    findNode(graph, out)!.properties!["label"] = "fast";
    wire(graph, signal, expression, 0);
    wire(graph, signal, expression, 1);
    wire(graph, expression, out);

    const made = extractNodes(graph, catalog, new Set([expression]))!;
    const ports = made.nodes.filter((n) => n.type.startsWith("Template/"));

    expect(ports.map((n) => n.properties!["label"])).toEqual(["speed", "fast"]);
    expect(made.links).toHaveLength(3);
    expect(made.nodes[0]!.inputs!.map((i) => i.link != null)).toEqual([true, true, false]);
    expect(graph.links).toHaveLength(3);
  });
});
