// Format: lays the nodes out left to right by what feeds what

import { kindOf, textOf } from "./catalog";
import { boundsOf, inside, nodeBox, TITLE } from "./geometry";
import { framesOf, type LabGraphJson, type LabNodeJson } from "./graph";

const COLUMN_GAP = 60;
const ROW_GAP = 36;
const START = 60;
const SWEEPS = 4;
const FRAME_PAD = 20;

const isNote = (node: LabNodeJson): boolean => kindOf(node.type) === "note";

// the nodes in columns, each column a node further from the sources than the one before it
function layers(nodes: LabNodeJson[], succs: Map<number, number[]>, preds: Map<number, number[]>): LabNodeJson[][] {
  const depth = new Map(nodes.map((n) => [n.id, 0]));
  const waits = new Map(nodes.map((n) => [n.id, preds.get(n.id)!.length]));
  const ready = nodes.filter((n) => waits.get(n.id) === 0).map((n) => n.id);
  while (ready.length) {
    const id = ready.shift()!;
    for (const next of succs.get(id)!) {
      depth.set(next, Math.max(depth.get(next)!, depth.get(id)! + 1));
      waits.set(next, waits.get(next)! - 1);
      if (waits.get(next) === 0) ready.push(next);
    }
  }
  const columns = new Map<number, LabNodeJson[]>();
  for (const node of nodes) {
    const at = depth.get(node.id)!;
    columns.set(at, [...(columns.get(at) ?? []), node]);
  }
  return [...columns.keys()].sort((a, b) => a - b).map((at) => columns.get(at)!);
}

// orders each column by where its neighbors are, sweeping both ways, so that fewer wires cross
function uncross(columns: LabNodeJson[][], succs: Map<number, number[]>, preds: Map<number, number[]>): void {
  // the sources keep the order the user gave them
  columns[0]!.sort((a, b) => a.pos[1] - b.pos[1]);
  const rank = new Map<number, number>();
  for (const column of columns) column.forEach((n, i) => rank.set(n.id, i));
  const order = (column: LabNodeJson[], beside: Map<number, number[]>) => {
    for (const node of column) {
      const near = beside.get(node.id)!;
      if (near.length) rank.set(node.id, near.reduce((sum, id) => sum + rank.get(id)!, 0) / near.length);
    }
    column.sort((a, b) => rank.get(a.id)! - rank.get(b.id)!);
    column.forEach((n, i) => rank.set(n.id, i));
  };
  for (let sweep = 0; sweep < SWEEPS; sweep++) {
    for (let i = 1; i < columns.length; i++) order(columns[i]!, preds);
    for (let i = columns.length - 2; i >= 0; i--) order(columns[i]!, succs);
  }
}

// arranges the nodes in place. a note stays where it was put, beside what it is about, as does a pinned node
export function arrange(graph: LabGraphJson): void {
  const nodes = graph.nodes.filter((n) => !isNote(n) && !n.flags?.["pinned"]);
  if (!nodes.length) return;
  const succs = new Map<number, number[]>(nodes.map((n) => [n.id, []]));
  const preds = new Map<number, number[]>(nodes.map((n) => [n.id, []]));
  for (const [, from, , to] of graph.links) {
    if (!succs.has(from) || !succs.has(to)) continue;
    succs.get(from)!.push(to);
    preds.get(to)!.push(from);
  }
  // what each frame held, to be drawn around it again
  const held = framesOf(graph).map((frame) => {
    const [x, y, width, height] = frame.bounding;
    return nodes.filter((n) => {
      const box = nodeBox(n);
      return inside([box.x + box.width / 2, box.y + box.height / 2], { x, y, width, height });
    });
  });

  const columns = layers(nodes, succs, preds);
  uncross(columns, succs, preds);
  let x = START;
  for (const column of columns) {
    let y = START;
    for (const node of column) {
      node.pos = [x, y];
      y += nodeBox(node).height - TITLE + ROW_GAP;
    }
    x += Math.max(...column.map((n) => nodeBox(n).width)) + COLUMN_GAP;
  }

  framesOf(graph).forEach((frame, i) => {
    const bounds = boundsOf(held[i]!.map(nodeBox));
    if (!bounds) return;
    frame.bounding = [
      bounds.x - FRAME_PAD,
      bounds.y - FRAME_PAD - TITLE,
      bounds.width + FRAME_PAD * 2,
      bounds.height + FRAME_PAD * 2 + TITLE,
    ];
  });
}

// arranging leaves a note where it is, so in a lab made for the user the notes are set in a row above the nodes
export function notesAbove(graph: LabGraphJson): void {
  const notes = graph.nodes.filter(isNote);
  const others = graph.nodes.filter((n) => !isNote(n));
  if (!notes.length || !others.length) return;
  // a note grows to fit its text once it is drawn, so its room is worked out from the text
  const rows = (n: LabNodeJson) =>
    textOf(n.properties?.["text"])
      .split("\n")
      .reduce((sum, line) => sum + Math.max(1, Math.ceil((line.length * 6.5) / ((n.size?.[0] ?? 260) - 32))), 0);
  const heights = notes.map((n) => Math.max(n.size?.[1] ?? 0, 60 + 14 * rows(n)));
  let x = Math.min(...others.map((n) => n.pos[0]));
  const y = Math.min(...others.map((n) => n.pos[1])) - Math.max(...heights) - COLUMN_GAP;
  for (const note of notes) {
    note.pos = [x, y];
    x += (note.size?.[0] ?? 260) + 40;
  }
}
