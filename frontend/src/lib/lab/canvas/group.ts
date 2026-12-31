// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// grouping nodes of the Signal Lab into one node, and taking one apart again. both work on the graph as it is
// saved, so they can be tested without a canvas; the page loads the result back, as undo does.
//
// a group is a Template node that holds its own graph and has no saved name, which the executor, the units and
// the script writer already run. the held graph has a Template In for each signal that came into the nodes and a
// Template Out for each wire that left them.

export interface LabNodeJson {
  id: number;
  type: string;
  pos: [number, number];
  size?: [number, number];
  title?: string;
  flags?: Record<string, unknown>;
  mode?: number;
  // `label` is what the user renamed the slot to
  inputs?: { name: string; type?: string; link: number | null; label?: string }[];
  outputs?: { name: string; type?: string; links: number[] | null; label?: string }[];
  // LiteGraph's number for a box, round or card corner
  shape?: number;
  properties?: Record<string, unknown>;
  widgets_values?: unknown[];
  [key: string]: unknown;
}

// [id, origin node, origin slot, target node, target slot, type]
export type LabLinkJson = [number, number, number, number, number, string];

export interface LabGraphJson {
  nodes: LabNodeJson[];
  links: LabLinkJson[];
  last_node_id?: number;
  last_link_id?: number;
  [key: string]: unknown;
}

export const GROUP_TITLE = "Group";

// what stays outside a group: a Signal Out makes a lab's output, which a held graph could not give, and an Inspector shows the lab's signals
const STAYS_OUT = ["signal_out", "inspector", "template_in", "template_out"];

const kindOf = (node: LabNodeJson): string => node.type.split("/").pop() ?? "";

const text = (value: unknown): string => (typeof value === "string" ? value : "");

const clone = <T>(value: T): T => JSON.parse(JSON.stringify(value)) as T;

// a label no other port has, since a template's ports are told apart by it
function unique(label: string, taken: Set<string>): string {
  let found = label;
  for (let n = 2; taken.has(found); n++) found = `${label}_${n}`;
  taken.add(found);
  return found;
}

// whether a node is a group: a Template node that holds a graph and has no saved name
export function isGroup(node: LabNodeJson): boolean {
  return kindOf(node) === "template_ref" && !text(node.properties?.["name"]) && !!node.properties?.["graph"];
}

// the nodes of `ids` that can be grouped
export function groupable(graph: LabGraphJson, ids: number[]): LabNodeJson[] {
  const wanted = new Set(ids);
  return graph.nodes.filter((node) => wanted.has(node.id) && !STAYS_OUT.includes(kindOf(node)));
}

function portNode(kind: "template_in" | "template_out", id: number, label: string, pos: [number, number]): LabNodeJson {
  const input = kind === "template_in";
  return {
    id,
    type: `Template/${kind}`,
    title: input ? "Template In" : "Template Out",
    pos,
    size: [180, 55],
    flags: {},
    mode: 0,
    properties: { label },
    inputs: input ? [] : [{ name: "signal", type: "series", link: null }],
    outputs: input ? [{ name: "signal", type: "series", links: [] }] : [],
    widgets_values: [label],
  };
}

// the size a Template node has with these ports, as the page works it out
function groupSize(labels: string[], ports: number): [number, number] {
  return [Math.max(200, ...labels.map((l) => l.length * 7 + 80)), Math.max(102, 80 + Math.max(ports, 1) * 20)];
}

const nextId = (ids: number[], last: number | undefined): number => Math.max(0, last ?? 0, ...ids) + 1;

// `ids` as one node, or null when none of them can be grouped
export function groupNodes(graph: LabGraphJson, ids: number[]): LabGraphJson | null {
  const chosen = groupable(graph, ids);
  if (!chosen.length) return null;
  const inside = new Set(chosen.map((n) => n.id));
  const byId = new Map(graph.nodes.map((n) => [n.id, n]));

  // the wires that cross the edge, in the order the graph lists them
  const entering = graph.links.filter(([, from, , to]) => !inside.has(from) && inside.has(to));
  const leaving = graph.links.filter(([, from, , to]) => inside.has(from) && !inside.has(to));
  const within = graph.links.filter(([, from, , to]) => inside.has(from) && inside.has(to));
  const withinIds = new Set(within.map((l) => l[0]));

  // one Template In for each signal that comes in, however many nodes it feeds
  const sources: { key: string; from: number; slot: number; label: string }[] = [];
  const taken = new Set<string>();
  for (const [, from, slot] of entering) {
    const key = `${from}:${slot}`;
    if (sources.some((s) => s.key === key)) continue;
    const origin = byId.get(from);
    const named = origin && kindOf(origin) === "signal_in" ? text(origin.properties?.["column"]) : "";
    const label = named || origin?.outputs?.[slot]?.name || `in_${sources.length}`;
    sources.push({ key, from, slot, label: unique(label, taken) });
  }
  const outTaken = new Set<string>();
  const sinks = leaving.map(([, , , to, slot]) => {
    const target = byId.get(to);
    const named = target && kindOf(target) === "signal_out" ? text(target.properties?.["label"]) : "";
    return unique(named || target?.inputs?.[slot]?.name || "out", outTaken);
  });

  const left = Math.min(...chosen.map((n) => n.pos[0]));
  const top = Math.min(...chosen.map((n) => n.pos[1]));
  const right = Math.max(...chosen.map((n) => n.pos[0] + (n.size?.[0] ?? 200)));

  // the held graph: its own copy of the nodes, with ports where wires crossed
  let innerNode = nextId([...inside], graph.last_node_id);
  let innerLink = nextId(
    graph.links.map((l) => l[0]),
    graph.last_link_id,
  );
  const copies = chosen.map((n) => {
    const copy = clone(n);
    for (const slot of copy.inputs ?? []) {
      if (slot.link !== null && !withinIds.has(slot.link)) slot.link = null;
    }
    for (const slot of copy.outputs ?? []) slot.links = (slot.links ?? []).filter((id) => withinIds.has(id));
    return copy;
  });
  const copyOf = new Map(copies.map((n) => [n.id, n]));
  const ins = sources.map((s, i) => portNode("template_in", innerNode++, s.label, [left - 240, top + i * 80]));
  const outs = sinks.map((label, i) => portNode("template_out", innerNode++, label, [right + 40, top + i * 80]));
  const innerLinks: LabLinkJson[] = clone(within);

  for (const [, from, slot, to, toSlot] of entering) {
    const port = ins[sources.findIndex((s) => s.key === `${from}:${slot}`)];
    const target = copyOf.get(to)?.inputs?.[toSlot];
    if (!port || !target) continue;
    const id = innerLink++;
    innerLinks.push([id, port.id, 0, to, toSlot, "series"]);
    target.link = id;
    port.outputs?.[0]?.links?.push(id);
  }
  leaving.forEach(([, from, slot], i) => {
    const port = outs[i]?.inputs?.[0];
    const origin = copyOf.get(from)?.outputs?.[slot];
    if (!port || !origin) return;
    const id = innerLink++;
    innerLinks.push([id, from, slot, outs[i]?.id ?? 0, 0, "series"]);
    origin.links = [...(origin.links ?? []), id];
    port.link = id;
  });

  const held: LabGraphJson = {
    nodes: [...ins, ...copies, ...outs],
    links: innerLinks,
    groups: [],
    config: {},
    version: 0.4,
    last_node_id: innerNode,
    last_link_id: innerLink,
  };

  // the group, and the outer wires that now go to and from it
  const groupId = nextId(
    graph.nodes.map((n) => n.id),
    graph.last_node_id,
  );
  let linkId = nextId(
    graph.links.map((l) => l[0]),
    graph.last_link_id,
  );
  const group: LabNodeJson = {
    id: groupId,
    type: "Template/template_ref",
    title: GROUP_TITLE,
    pos: [left, top],
    size: groupSize([...sources.map((s) => s.label), ...sinks], Math.max(sources.length, sinks.length)),
    flags: {},
    mode: 0,
    inputs: sources.map((s) => ({ name: s.label, type: "series", link: null as number | null })),
    outputs: sinks.map((label) => ({ name: label, type: "series", links: [] as number[] })),
    properties: { name: "", graph: held },
    widgets_values: [null],
  };

  const gone = new Set([...entering, ...leaving, ...within].map((l) => l[0]));
  const links: LabLinkJson[] = graph.links.filter((l) => !gone.has(l[0]));
  const nodes = graph.nodes.filter((n) => !inside.has(n.id)).map((n) => clone(n));
  const outer = new Map(nodes.map((n) => [n.id, n]));
  // wires that went to the nodes are gone from the nodes they came from
  for (const node of nodes) {
    for (const slot of node.outputs ?? []) slot.links = (slot.links ?? []).filter((id) => !gone.has(id));
    for (const slot of node.inputs ?? []) if (slot.link !== null && gone.has(slot.link)) slot.link = null;
  }
  sources.forEach((s, i) => {
    const id = linkId++;
    links.push([id, s.from, s.slot, groupId, i, "series"]);
    const slot = outer.get(s.from)?.outputs?.[s.slot];
    if (slot) slot.links = [...(slot.links ?? []), id];
    const port = group.inputs?.[i];
    if (port) port.link = id;
  });
  leaving.forEach(([, , , to, toSlot], i) => {
    const id = linkId++;
    links.push([id, groupId, i, to, toSlot, "series"]);
    group.outputs?.[i]?.links?.push(id);
    const slot = outer.get(to)?.inputs?.[toSlot];
    if (slot) slot.link = id;
  });

  return { ...graph, nodes: [...nodes, group], links, last_node_id: groupId, last_link_id: linkId };
}

// a group taken apart: its nodes back in the lab, wired to what the group was wired to
export function ungroupNode(graph: LabGraphJson, groupId: number): LabGraphJson | null {
  const group = graph.nodes.find((n) => n.id === groupId);
  const held = group?.properties?.["graph"] as LabGraphJson | undefined;
  if (!group || !held || !isGroup(group)) return null;

  const ports = (kind: string): LabNodeJson[] => held.nodes.filter((n) => kindOf(n) === kind);
  const body = held.nodes.filter((n) => !["template_in", "template_out"].includes(kindOf(n)));
  const heldNode = new Map(held.nodes.map((n) => [n.id, n]));
  const heldLink = new Map(held.links.map((l) => [l[0], l]));
  const outerLink = new Map(graph.links.map((l) => [l[0], l]));

  let nodeId = nextId(
    graph.nodes.map((n) => n.id),
    graph.last_node_id,
  );
  let linkId = nextId(
    graph.links.map((l) => l[0]),
    graph.last_link_id,
  );
  // the nodes come back where they were, moved with the group
  const shift: [number, number] = body.length
    ? [group.pos[0] - Math.min(...body.map((n) => n.pos[0])), group.pos[1] - Math.min(...body.map((n) => n.pos[1]))]
    : [0, 0];

  // new ids, and no wires yet
  const fresh = new Map<number, LabNodeJson>();
  for (const node of body) {
    const copy = clone(node);
    copy.id = nodeId++;
    copy.pos = [node.pos[0] + shift[0], node.pos[1] + shift[1]];
    for (const slot of copy.inputs ?? []) slot.link = null;
    for (const slot of copy.outputs ?? []) slot.links = [];
    fresh.set(node.id, copy);
  }

  // the wires of the group are gone from the nodes on its other end
  const dead = new Set(graph.links.filter(([, from, , to]) => from === groupId || to === groupId).map((l) => l[0]));
  const links: LabLinkJson[] = graph.links.filter((l) => !dead.has(l[0]));
  const nodes = graph.nodes.filter((n) => n.id !== groupId).map((n) => clone(n));
  for (const node of nodes) {
    for (const slot of node.outputs ?? []) slot.links = (slot.links ?? []).filter((id) => !dead.has(id));
    for (const slot of node.inputs ?? []) if (slot.link !== null && dead.has(slot.link)) slot.link = null;
  }
  const everyNode = new Map([...nodes, ...fresh.values()].map((n) => [n.id, n]));
  const join = (from: number, slot: number, to: number, toSlot: number): void => {
    const out = everyNode.get(from)?.outputs?.[slot];
    const into = everyNode.get(to)?.inputs?.[toSlot];
    if (!out || !into) return;
    const id = linkId++;
    links.push([id, from, slot, to, toSlot, "series"]);
    out.links = [...(out.links ?? []), id];
    into.link = id;
  };

  // what a Template In stands for outside: the signal wired to the group's input in its place
  const inPorts = ports("template_in");
  const startOf = (from: number, slot: number): [number, number] | undefined => {
    const origin = heldNode.get(from);
    if (!origin) return undefined;
    if (kindOf(origin) === "template_in") {
      const link = group.inputs?.[inPorts.indexOf(origin)]?.link;
      const wire = link == null ? undefined : graph.links.find((l) => l[0] === link);
      return wire ? [wire[1], wire[2]] : undefined;
    }
    const copy = fresh.get(from);
    return copy ? [copy.id, slot] : undefined;
  };

  // the wires inside the group that go to a node that was kept
  for (const [, from, slot, to, toSlot] of held.links) {
    const target = fresh.get(to);
    const start = target ? startOf(from, slot) : undefined;
    if (target && start) join(start[0], start[1], target.id, toSlot);
  }

  // the wires out of the group start where the Template Out's own input did
  const outPorts = ports("template_out");
  (group.outputs ?? []).forEach((slot, i) => {
    const feed = outPorts[i]?.inputs?.[0]?.link;
    const wire = feed == null ? undefined : heldLink.get(feed);
    const start = wire ? startOf(wire[1], wire[2]) : undefined;
    if (!start) return;
    for (const id of slot.links ?? []) {
      const going = outerLink.get(id);
      if (going) join(start[0], start[1], going[3], going[4]);
    }
  });

  return { ...graph, nodes: [...nodes, ...fresh.values()], links, last_node_id: nodeId, last_link_id: linkId };
}
