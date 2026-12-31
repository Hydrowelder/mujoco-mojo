// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// the selected nodes as a lab of their own, with a template port wherever a wire crossed the edge of the selection

import { kindOf, textOf, type Catalog } from "./catalog";
import { addLink, addNode, createNode, emptyGraph, findNode, pasteNodes, type LabGraphJson, type LabNodeJson } from "./graph";
import { nodeBox } from "./geometry";

const PORT_GAP = 80;

export function extractNodes(graph: LabGraphJson, catalog: Catalog, ids: ReadonlySet<number>): LabGraphJson | null {
  const chosen = graph.nodes.filter((n) => ids.has(n.id));
  const portIn = catalog.get("Template/template_in");
  const portOut = catalog.get("Template/template_out");
  if (!chosen.length || !portIn || !portOut) return null;

  const made = emptyGraph();
  const inner = graph.links.filter((l) => ids.has(l[1]) && ids.has(l[3]));
  const copies = pasteNodes(made, { nodes: chosen, links: inner }, null);
  const copyOf = new Map(chosen.map((n, i) => [n.id, copies[i]!.id]));

  const left = Math.min(...chosen.map((n) => n.pos[0]));
  const right = Math.max(...chosen.map((n) => nodeBox(n).x + nodeBox(n).width));
  const top = Math.min(...chosen.map((n) => n.pos[1]));

  // a port is named for the signal the lab read or saved there, else for the slot
  const named = (node: LabNodeJson, kind: string, property: string): string =>
    kindOf(node.type) === kind ? textOf(node.properties?.[property]) : "";

  // one Template In for each signal that comes in, however many nodes it feeds
  const ins = new Map<string, number>();
  for (const [, from, fromSlot, to, toSlot] of graph.links) {
    if (ids.has(from) || !ids.has(to)) continue;
    const key = `${from}:${fromSlot}`;
    let port = ins.get(key);
    if (port === undefined) {
      const source = findNode(graph, from)!;
      const node = addNode(made, createNode(portIn, [left - 240, top + ins.size * PORT_GAP]));
      node.properties!["label"] =
        named(source, "signal_in", "column") || source.outputs?.[fromSlot]?.name || `in_${ins.size}`;
      ins.set(key, (port = node.id));
    }
    addLink(made, { node: port, slot: 0 }, { node: copyOf.get(to)!, slot: toSlot });
  }

  let outs = 0;
  for (const [, from, fromSlot, to, toSlot] of graph.links) {
    if (!ids.has(from) || ids.has(to)) continue;
    const target = findNode(graph, to)!;
    const node = addNode(made, createNode(portOut, [right + 40, top + outs * PORT_GAP]));
    node.properties!["label"] =
      named(target, "signal_out", "label") || target.inputs?.[toSlot]?.name || `out_${outs}`;
    addLink(made, { node: copyOf.get(from)!, slot: fromSlot }, { node: node.id, slot: 0 });
    outs++;
  }
  return made;
}
