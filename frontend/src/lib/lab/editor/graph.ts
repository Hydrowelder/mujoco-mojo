// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// the Signal Lab's graph. it is held in the JSON it is saved as (LiteGraph's), and changed in place, so that
// whatever a lab holds that the editor knows nothing about is saved back as it came

import type { LabGraphJson, LabLinkJson, LabNodeJson } from "../canvas/group";
import type { WireGraph, WireNode } from "../canvas/wiring";
import { kindOf, type Catalog, type NodeSpec } from "./catalog";
import { frameFont } from "./geometry";

export type { LabGraphJson, LabLinkJson, LabNodeJson };

export type LabInputJson = NonNullable<LabNodeJson["inputs"]>[number];
export type LabOutputJson = NonNullable<LabNodeJson["outputs"]>[number];

export interface LabFrameJson {
  title: string;
  // x, y, width and height
  bounding: [number, number, number, number];
  // a node tone, or the color an older lab gave it
  color?: string;
  font_size?: number;
  // `pinned` keeps it where it is, at the size it is
  flags?: Record<string, unknown>;
  [key: string]: unknown;
}

export const pinnedFrame = (frame: LabFrameJson): boolean => !!frame.flags?.["pinned"];

export interface Slot {
  node: number;
  slot: number;
}

const SIGNAL = "series";

export function emptyGraph(): LabGraphJson {
  return { last_node_id: 0, last_link_id: 0, nodes: [], links: [], groups: [], config: {}, extra: {}, version: 0.4 };
}

export const framesOf = (graph: LabGraphJson): LabFrameJson[] => (graph["groups"] ??= []) as LabFrameJson[];

export const findNode = (graph: LabGraphJson, id: number): LabNodeJson | undefined =>
  graph.nodes.find((n) => n.id === id);

export const findLink = (graph: LabGraphJson, id: number | null | undefined): LabLinkJson | undefined =>
  id == null ? undefined : graph.links.find((l) => l[0] === id);

// LiteGraph may write a pair as {"0": x, "1": y}
function pair(value: unknown, fallback: [number, number]): [number, number] {
  if (value === null || typeof value !== "object") return fallback;
  const found = Object.values(value).map(Number);
  return found.length >= 2 ? [found[0]!, found[1]!] : fallback;
}

// the settings a new node holds, which are also what an older lab's node lacks
export function defaultProperties(spec: NodeSpec): Record<string, unknown> {
  const properties: Record<string, unknown> = {};
  for (const setting of spec.settings) properties[setting.name] = setting.default;
  return properties;
}

// a saved lab as the editor holds it. the colors are those of the theme it was saved under, so they go
export function loadGraph(json: unknown, catalog: Catalog): LabGraphJson {
  const graph = { ...emptyGraph(), ...(json ? (JSON.parse(JSON.stringify(json)) as LabGraphJson) : {}) };
  graph.nodes ??= [];
  graph.links ??= [];
  for (const node of graph.nodes) {
    const spec = catalog.get(node.type);
    node.pos = pair(node.pos, [0, 0]);
    node.size = pair(node.size, [spec?.width ?? 200, 55]);
    node.flags ??= {};
    node.properties = { ...(spec ? defaultProperties(spec) : {}), ...node.properties };
    delete node["color"];
    delete node["bgcolor"];
    delete node["boxcolor"];
    // the settings are the properties, so a second copy of them would only go out of date
    delete node.widgets_values;
  }
  // a link to a node or slot that is not there would be read wrong by everything that follows
  const ids = new Map(graph.nodes.map((n) => [n.id, n]));
  graph.links = graph.links.filter(
    (l) => ids.get(l[1])?.outputs?.[l[2]] !== undefined && ids.get(l[3])?.inputs?.[l[4]] !== undefined,
  );
  return graph;
}

export function createNode(spec: NodeSpec, pos: [number, number]): LabNodeJson {
  const node: LabNodeJson = {
    id: 0,
    type: spec.type,
    pos: [pos[0], pos[1]],
    size: [spec.width, 55],
    flags: {},
    mode: 0,
    properties: defaultProperties(spec),
  };
  if (spec.inputs.length) node.inputs = spec.inputs.map((name) => ({ name, type: SIGNAL, link: null }));
  if (spec.outputs.length) node.outputs = spec.outputs.map((name) => ({ name, type: SIGNAL, links: null }));
  return node;
}

// puts a node in the graph under a new id
export function addNode(graph: LabGraphJson, node: LabNodeJson): LabNodeJson {
  node.id = Math.max(0, graph.last_node_id ?? 0, ...graph.nodes.map((n) => n.id)) + 1;
  graph.last_node_id = node.id;
  graph.nodes.push(node);
  return node;
}

// takes a link out of the graph and off both its ends
function dropLink(graph: LabGraphJson, id: number): LabLinkJson | undefined {
  const at = graph.links.findIndex((l) => l[0] === id);
  if (at < 0) return undefined;
  const [link] = graph.links.splice(at, 1) as [LabLinkJson];
  const output = findNode(graph, link[1])?.outputs?.[link[2]];
  if (output?.links) output.links = output.links.filter((l) => l !== id);
  const input = findNode(graph, link[3])?.inputs?.[link[4]];
  if (input) input.link = null;
  return link;
}

// whether a node's inputs grow as they are wired. a template's ports are those of its template
const grows = (spec: NodeSpec | undefined): spec is NodeSpec => !!spec?.repeats && kindOf(spec.type) !== "template_ref";

// drops the empty inputs at the end but one. the inputs a node starts with and a renamed one are kept
function trimInputs(node: LabNodeJson, spec: NodeSpec): void {
  const inputs = node.inputs ?? [];
  const last = () => inputs[inputs.length - 1]!;
  while (inputs.length > spec.inputs.length && !last().label && last().link == null && inputs[inputs.length - 2]!.link == null) {
    inputs.pop();
  }
}

export function disconnectInput(graph: LabGraphJson, catalog: Catalog, nodeId: number, slot: number): boolean {
  const node = findNode(graph, nodeId);
  const id = node?.inputs?.[slot]?.link;
  if (!node || id == null) return false;
  dropLink(graph, id);
  const spec = catalog.get(node.type);
  if (grows(spec)) trimInputs(node, spec);
  return true;
}

export function disconnectOutput(graph: LabGraphJson, catalog: Catalog, nodeId: number, slot: number): void {
  for (const id of [...(findNode(graph, nodeId)?.outputs?.[slot]?.links ?? [])]) {
    const link = findLink(graph, id);
    if (link) disconnectInput(graph, catalog, link[3], link[4]);
  }
}

// writes a wire into the graph and both its ends, leaving the node's inputs as many as they are
export function addLink(graph: LabGraphJson, from: Slot, to: Slot): LabLinkJson | null {
  if (from.node === to.node) return null;
  const output = findNode(graph, from.node)?.outputs?.[from.slot];
  const input = findNode(graph, to.node)?.inputs?.[to.slot];
  if (!output || !input) return null;
  if (input.link != null) dropLink(graph, input.link);

  const id = Math.max(0, graph.last_link_id ?? 0, ...graph.links.map((l) => l[0])) + 1;
  graph.last_link_id = id;
  const link: LabLinkJson = [id, from.node, from.slot, to.node, to.slot, output.type ?? SIGNAL];
  graph.links.push(link);
  output.links = [...(output.links ?? []), id];
  input.link = id;
  return link;
}

// wires an output to an input, taking the place of what fed it. gives the new link, or null when either end is missing
export function connect(graph: LabGraphJson, catalog: Catalog, from: Slot, to: Slot): LabLinkJson | null {
  const link = addLink(graph, from, to);
  const target = findNode(graph, to.node);
  if (!link || !target?.inputs) return link;

  const spec = catalog.get(target.type);
  if (grows(spec)) {
    const count = target.inputs.length;
    if (to.slot === count - 1) {
      target.inputs.push({ name: spec.names[count] ?? `${spec.prefix}${count}`, type: SIGNAL, link: null });
    }
    trimInputs(target, spec);
  }
  return link;
}

export function removeNodes(graph: LabGraphJson, catalog: Catalog, ids: ReadonlySet<number>): void {
  for (const link of [...graph.links]) {
    if (ids.has(link[3])) dropLink(graph, link[0]);
    else if (ids.has(link[1])) disconnectInput(graph, catalog, link[3], link[4]);
  }
  graph.nodes = graph.nodes.filter((n) => !ids.has(n.id));
}

// gives a node other ports, as a template's change. its wires go, unless the ports are the ones it has
export function setPorts(
  graph: LabGraphJson,
  catalog: Catalog,
  node: LabNodeJson,
  inputs: string[],
  outputs: string[],
): boolean {
  const same = (slots: { name: string }[] | undefined, names: string[]) =>
    (slots ?? []).length === names.length && names.every((name, i) => slots![i]!.name === name);
  if (same(node.inputs, inputs) && same(node.outputs, outputs)) return false;
  for (let i = 0; i < (node.inputs ?? []).length; i++) disconnectInput(graph, catalog, node.id, i);
  for (let i = 0; i < (node.outputs ?? []).length; i++) disconnectOutput(graph, catalog, node.id, i);
  node.inputs = inputs.map((name) => ({ name, type: SIGNAL, link: null }));
  node.outputs = outputs.map((name) => ({ name, type: SIGNAL, links: null }));
  return true;
}

// the nodes of `ids` and the wires between them, to be pasted
export interface Clip {
  nodes: LabNodeJson[];
  links: LabLinkJson[];
  // the wires into the copied nodes from ones that were not, each with what its source was
  feeds?: { link: LabLinkJson; source: string }[];
}

// what a node is and how it is set, to know a wire's source again. ids alone repeat from one lab to the next
const identity = (node: LabNodeJson): string => JSON.stringify([node.type, node.properties]);

export function copyNodes(graph: LabGraphJson, ids: ReadonlySet<number>): Clip {
  return JSON.parse(
    JSON.stringify({
      nodes: graph.nodes.filter((n) => ids.has(n.id)),
      links: graph.links.filter((l) => ids.has(l[1]) && ids.has(l[3])),
      feeds: graph.links
        .filter((l) => !ids.has(l[1]) && ids.has(l[3]))
        .map((link) => ({ link, source: identity(findNode(graph, link[1])!) })),
    }),
  ) as Clip;
}

// adds copies of the clip's nodes with its top left corner at `at`, or `at` = null to leave them where they were.
// `fed` also wires the copies to what the originals read from, where that is still there
export function pasteNodes(
  graph: LabGraphJson,
  clip: Clip,
  at: [number, number] | null,
  fed = false,
): LabNodeJson[] {
  if (!clip.nodes.length) return [];
  const left = Math.min(...clip.nodes.map((n) => n.pos[0]));
  const top = Math.min(...clip.nodes.map((n) => n.pos[1]));
  const ids = new Map<number, number>();
  const added = clip.nodes.map((original) => {
    const node = JSON.parse(JSON.stringify(original)) as LabNodeJson;
    node.inputs?.forEach((slot) => (slot.link = null));
    node.outputs?.forEach((slot) => (slot.links = null));
    if (at) node.pos = [node.pos[0] - left + at[0], node.pos[1] - top + at[1]];
    addNode(graph, node);
    ids.set(original.id, node.id);
    return node;
  });
  for (const [, from, fromSlot, to, toSlot] of clip.links) {
    const source = ids.get(from);
    const target = ids.get(to);
    if (source !== undefined && target !== undefined) {
      addLink(graph, { node: source, slot: fromSlot }, { node: target, slot: toSlot });
    }
  }
  for (const { link: [, from, fromSlot, to, toSlot], source } of (fed && clip.feeds) || []) {
    const node = findNode(graph, from);
    const target = ids.get(to);
    if (node && identity(node) === source && target !== undefined) {
      addLink(graph, { node: from, slot: fromSlot }, { node: target, slot: toSlot });
    }
  }
  return added;
}

// the graph as lib/lab/canvas/wiring.ts works on one, so its rules for splicing and pulling out apply here too
export function wireView(graph: LabGraphJson, catalog: Catalog) {
  const nodes = new Map<number, WireNode>();
  const nodeOf = (id: number): WireNode | undefined => {
    const node = findNode(graph, id);
    if (!node) return undefined;
    let found = nodes.get(id);
    if (!found) {
      found = {
        id,
        type: node.type,
        get flags() {
          return (node.flags ??= {});
        },
        get inputs() {
          return node.inputs;
        },
        get outputs() {
          return node.outputs;
        },
        connect: (slot, target, targetSlot) =>
          connect(graph, catalog, { node: id, slot }, { node: target.id!, slot: targetSlot }),
        disconnectInput: (slot) => disconnectInput(graph, catalog, id, slot),
        addInput: (name, type) => (node.inputs ??= []).push({ name, type: String(type), link: null }),
      };
      nodes.set(id, found);
    }
    return found;
  };
  const view: WireGraph = {
    get links() {
      return Object.fromEntries(
        graph.links.map(([id, from, fromSlot, to, toSlot]) => [
          id,
          { id, origin_id: from, origin_slot: fromSlot, target_id: to, target_slot: toSlot },
        ]),
      );
    },
    getNodeById: nodeOf,
  };
  return { graph: view, node: nodeOf };
}

const sorted = (value: object): [string, unknown][] => Object.entries(value).sort(([a], [b]) => a.localeCompare(b));

// only a plot's height is the user's to say. every other node is as tall as what it holds
const KEEPS_HEIGHT = ["inspector"];

// a graph as one string that only differs where a person would see a difference, whichever editor wrote it. used
// to tell unsaved changes and undo steps
export function canonical(graph: LabGraphJson): string {
  return JSON.stringify({
    nodes: [...graph.nodes]
      .sort((a, b) => a.id - b.id)
      .map((n) => {
        const [x, y] = pair(n.pos, [0, 0]);
        const [width, height] = pair(n.size, [0, 0]);
        return [
          n.id,
          n.type,
          n.title ?? "",
          [Math.round(x), Math.round(y)],
          [Math.round(width), KEEPS_HEIGHT.includes(kindOf(n.type)) ? Math.round(height) : 0],
          sorted(n.properties ?? {}),
          sorted(n.flags ?? {}).filter(([, value]) => value),
          n.shape ?? 0,
          (n.inputs ?? []).map((i) => [i.name, i.link ?? null, i.label ?? ""]),
          (n.outputs ?? []).map((o) => [o.name, [...(o.links ?? [])].sort((a, b) => a - b), o.label ?? ""]),
        ];
      }),
    links: [...graph.links].sort((a, b) => a[0] - b[0]),
    groups: framesOf({ ...graph }).map((f) => [f.title, f.bounding.map(Math.round), f.color ?? "", frameFont(f), pinnedFrame(f)]),
  });
}
