// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

import { describe, expect, it } from "vitest";

import { isLoose, pullOut, toggleBypass, wireNewNode, wireUnder, type Wire, type WireNode } from "./wiring";

// nodes that wire as the graph's do: an input takes one wire, and a node whose inputs grow
// drops its trailing empty ones when a wire is taken off
function makeGraph() {
  const links: Record<number, Wire> = {};
  const nodes = new Map<number, Node>();
  let last = 0;

  class Node implements WireNode {
    inputs: { name: string; type: string; link: number | null }[];
    outputs: { links: number[] }[];
    flags: Record<string, unknown> = {};

    constructor(
      public id: number,
      inputs: number,
      outputs: number,
      private grows = false,
    ) {
      this.inputs = Array.from({ length: inputs }, (_, i) => ({ name: `x${i}`, type: "series", link: null }));
      this.outputs = Array.from({ length: outputs }, () => ({ links: [] }));
      nodes.set(id, this);
    }

    connect(slot: number, target: WireNode, targetSlot: number) {
      const to = target as Node;
      if (!this.outputs[slot] || !to.inputs[targetSlot]) return null;
      if (to.inputs[targetSlot].link != null) to.disconnectInput(targetSlot);
      const wire = { id: ++last, origin_id: this.id, origin_slot: slot, target_id: to.id, target_slot: targetSlot };
      links[wire.id] = wire;
      this.outputs[slot].links.push(wire.id);
      to.inputs[targetSlot].link = wire.id;
      return wire;
    }

    disconnectInput(slot: number) {
      const id = this.inputs[slot]?.link;
      if (id == null) return;
      const wire = links[id]!;
      const output = nodes.get(wire.origin_id)!.outputs[wire.origin_slot]!;
      output.links = output.links.filter((l) => l !== id);
      this.inputs[slot]!.link = null;
      delete links[id];
      const empty = (i: number) => this.inputs[i]!.link == null;
      while (this.grows && this.inputs.length > 2 && empty(this.inputs.length - 1) && empty(this.inputs.length - 2)) {
        this.inputs.pop();
      }
    }

    addInput(name: string, type: unknown) {
      this.inputs.push({ name, type: String(type), link: null });
    }
  }

  const graph = { links, getNodeById: (id: number) => nodes.get(id) };
  // what feeds each input of a node, by the id of the node it comes from
  const fed = (node: Node) => node.inputs.map((i) => (i.link == null ? null : links[i.link]!.origin_id));
  return { graph, fed, node: (...args: ConstructorParameters<typeof Node>) => new Node(...args) };
}

describe("pullOut", () => {
  it("joins what fed the node to everything it fed", () => {
    const { graph, fed, node } = makeGraph();
    const [source, filter, a, b] = [node(1, 0, 1), node(2, 1, 1), node(3, 1, 1), node(4, 2, 1)];
    source.connect(0, filter, 0);
    filter.connect(0, a, 0);
    filter.connect(0, b, 1);

    pullOut(filter, graph, true);

    expect(fed(a)).toEqual([1]);
    expect(fed(b)).toEqual([null, 1]);
    expect(fed(filter)).toEqual([null]);
    expect(filter.outputs[0]!.links).toEqual([]);
  });

  it("keeps an input past a gap that the far node would have dropped", () => {
    const { graph, fed, node } = makeGraph();
    const [source, filter, joined] = [node(1, 0, 1), node(2, 1, 1), node(3, 4, 1, true)];
    source.connect(0, filter, 0);
    filter.connect(0, joined, 2);

    pullOut(filter, graph, true);

    expect(fed(joined)[2]).toBe(1);
  });

  it("leaves the far end unwired when nothing fed the node", () => {
    const { graph, fed, node } = makeGraph();
    const [filter, sink] = [node(2, 1, 1), node(3, 1, 0)];
    filter.connect(0, sink, 0);

    pullOut(filter, graph, true);

    expect(fed(sink)).toEqual([null]);
  });

  it("joins nothing where the node makes something new, only unplugging its input", () => {
    const { graph, fed, node } = makeGraph();
    const [source, fft, sink] = [node(1, 0, 1), node(2, 1, 2), node(3, 1, 0)];
    source.connect(0, fft, 0);
    fft.connect(0, sink, 0);

    pullOut(fft, graph, false);

    expect(fed(sink)).toEqual([2]);
    expect(fed(fft)).toEqual([null]);
  });
});

describe("dropping a node on a wire", () => {
  const wired = () => {
    const made = makeGraph();
    const source = made.node(1, 0, 1);
    const sink = made.node(3, 1, 0);
    source.connect(0, sink, 0);
    return { ...made, source, sink };
  };
  const box = { x: 40, y: -10, width: 20, height: 20 };
  const along = () => [
    [0, 0],
    [50, 0],
    [100, 0],
  ];

  it("finds the wire the node lies on, and not one it misses", () => {
    const { graph, node } = wired();
    const filter = node(2, 1, 1);
    expect(wireUnder(filter, box, graph, along)?.target_id).toBe(3);
    expect(wireUnder(filter, { ...box, y: 50 }, graph, along)).toBeNull();
  });

  it("passes over a wire that would close a loop through another input", () => {
    const { graph, node, source, sink } = wired();
    const after = node(4, 1, 1);
    const join = node(2, 2, 1);
    // `sink` feeds `after`, which feeds the node's second input
    sink.outputs.push({ links: [] });
    sink.connect(0, after, 0);
    after.connect(0, join, 1);

    const onlyFirst = (wire: Wire) => (wire.origin_id === source.id ? along() : []);

    expect(wireUnder(join, box, graph, onlyFirst)).toBeNull();
  });

  it("counts a node as loose only with its first input and output free", () => {
    const { node, source } = wired();
    const filter = node(2, 1, 1);
    expect(isLoose(filter)).toBe(true);
    source.connect(0, filter, 0);
    expect(isLoose(filter)).toBe(false);
    expect(isLoose(node(5, 0, 1))).toBe(false);
  });

  it("puts the node into the wire", () => {
    const { fed, node, source, sink } = wired();
    const filter = node(2, 1, 1);
    wireNewNode(filter, { node: source, slot: 0 }, { node: sink, slot: 0 });
    expect(fed(filter)).toEqual([1]);
    expect(fed(sink)).toEqual([2]);
  });

  it("keeps the wire when the node has nothing to give it", () => {
    const { fed, node, source, sink } = wired();
    const inspector = node(2, 2, 0);
    wireNewNode(inspector, { node: source, slot: 0 }, { node: sink, slot: 0 });
    expect(fed(sink)).toEqual([1]);
  });
});

describe("toggleBypass", () => {
  const node = (type: string, bypass?: boolean): WireNode => ({
    type,
    flags: bypass ? { bypass } : {},
    connect: () => null,
  });
  const can = (n: WireNode) => n.type !== "Signal/signal_in";

  it("bypasses every node that can be while any still works, then restores them", () => {
    const nodes = [node("a", true), node("b"), node("Signal/signal_in")];
    toggleBypass(nodes, can);
    expect(nodes.map((n) => !!n.flags?.bypass)).toEqual([true, true, false]);
    toggleBypass(nodes, can);
    expect(nodes.map((n) => !!n.flags?.bypass)).toEqual([false, false, false]);
  });

  it("says when none of the nodes can be", () => {
    expect(toggleBypass([node("Signal/signal_in")], can)).toBe(false);
  });
});
