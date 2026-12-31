// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// changing how the canvas is wired: a node put into a wire, pulled out of one, or bypassed

export interface WireSlot {
  name?: string;
  type?: unknown;
  link?: number | null;
  links?: number[] | null;
}

export interface WireNode {
  id?: number;
  type?: string;
  flags?: Record<string, unknown>;
  inputs?: WireSlot[];
  outputs?: WireSlot[];
  // gives nothing when either end has no such slot
  connect(slot: number, target: WireNode, targetSlot: number): unknown;
  disconnectInput?(slot: number): unknown;
  addInput?(name: string, type: unknown): unknown;
}

export interface Wire {
  id: number;
  origin_id: number;
  origin_slot: number;
  target_id: number;
  target_slot: number;
}

export interface WireGraph {
  links: Record<number, Wire | undefined>;
  getNodeById(id: number): WireNode | null | undefined;
}

export interface WireEnd {
  node: WireNode;
  slot: number;
}

// connect() that survives an input already taken: unplugging it first may drop the empty slots of a node
// whose inputs grow, the wanted one among them, so they are put back
function feed(from: WireEnd, to: WireNode, slot: number): unknown {
  // a node with no such output takes nothing away
  if (from.node.outputs?.[from.slot] && to.inputs?.[slot]?.link != null && to.disconnectInput) {
    const before = to.inputs.map(({ name, type }) => ({ name, type }));
    to.disconnectInput(slot);
    for (let i = to.inputs.length; i <= slot; i++) to.addInput?.(before[i]!.name ?? "", before[i]!.type);
  }
  return from.node.connect(from.slot, to, slot);
}

// an Inspector's first input is what its signals are plotted against, not one of them
const signalInput = (node: WireNode): number => (node.type === "Display/inspector" ? 1 : 0);

// `from` is the output to feed the node, `to` the input it feeds. both are given for a node added on a wire
export function wireNewNode(node: WireNode, from: WireEnd | null, to: WireEnd | null) {
  const fed = from ? feed(from, node, signalInput(node)) : null;
  // into a wire's far end only when its source reaches the node, so a node with no input
  // (a Constant) or no output (an Inspector) never takes the wire away
  if (to && (!from || fed)) feed({ node, slot: 0 }, to.node, to.slot);
}

// takes a node out of its wires. where it only changed a signal (`passes`), what fed it now feeds
// everything it fed
export function pullOut(node: WireNode, graph: WireGraph, passes: boolean) {
  const at = (link: number | null | undefined) => (link == null ? undefined : graph.links[link]);
  const source = at(node.inputs?.[0]?.link);
  if (passes) {
    const origin = source && graph.getNodeById(source.origin_id);
    // listed before any is moved, since moving one takes it off the output
    const fed = (node.outputs?.[0]?.links ?? []).flatMap((id) => at(id) ?? []);
    for (const wire of fed) {
      const target = graph.getNodeById(wire.target_id);
      if (origin && target) feed({ node: origin, slot: source.origin_slot }, target, wire.target_slot);
      else target?.disconnectInput?.(wire.target_slot);
    }
  }
  if (source) node.disconnectInput?.(0);
}

// whether a dragged node has both ends free, so that dropping it on a wire puts it in
export function isLoose(node: WireNode): boolean {
  const input = node.inputs?.[signalInput(node)];
  return input !== undefined && input.link == null && !node.outputs?.[0]?.links?.length;
}

// whether `from` is `node` or has it upstream
function reaches(graph: WireGraph, from: number, node: number): boolean {
  const seen = new Set<number>();
  const waiting = [from];
  while (waiting.length) {
    const id = waiting.pop()!;
    if (id === node) return true;
    if (seen.has(id)) continue;
    seen.add(id);
    for (const slot of graph.getNodeById(id)?.inputs ?? []) {
      const wire = slot.link == null ? undefined : graph.links[slot.link];
      if (wire) waiting.push(wire.origin_id);
    }
  }
  return false;
}

export interface Box {
  x: number;
  y: number;
  width: number;
  height: number;
}

// the wire a loose node lies on, or null. `trace` gives points along a wire. of several, the one
// passing nearest the node's middle; one that would close a loop is passed over
export function wireUnder(
  node: WireNode,
  box: Box,
  graph: WireGraph,
  trace: (wire: Wire) => ArrayLike<number>[],
): Wire | null {
  if (node.id === undefined) return null;
  let best: Wire | null = null;
  let nearest = Infinity;
  for (const wire of Object.values(graph.links)) {
    if (!wire || wire.origin_id === node.id || wire.target_id === node.id) continue;
    for (const point of trace(wire)) {
      const x = point[0]!;
      const y = point[1]!;
      if (x < box.x || x > box.x + box.width || y < box.y || y > box.y + box.height) continue;
      const away = Math.hypot(x - box.x - box.width / 2, y - box.y - box.height / 2);
      if (away >= nearest) continue;
      // a second input wired from further down would loop back through this wire
      const loops = (node.inputs ?? []).some((slot) => {
        const own = slot.link == null ? undefined : graph.links[slot.link];
        return own && reaches(graph, own.origin_id, wire.target_id);
      });
      if (!loops) [best, nearest] = [wire, away];
    }
  }
  return best;
}

// bypasses the nodes that can be, or restores them when all of them already are. says whether any could be
export function toggleBypass(nodes: WireNode[], can: (node: WireNode) => boolean): boolean {
  const able = nodes.filter(can);
  const on = able.some((node) => !node.flags?.bypass);
  for (const node of able) {
    node.flags ??= {};
    if (on) node.flags.bypass = true;
    else delete node.flags.bypass;
  }
  return able.length > 0;
}
