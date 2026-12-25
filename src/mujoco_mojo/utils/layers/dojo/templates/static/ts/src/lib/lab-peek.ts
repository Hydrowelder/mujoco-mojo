// the plot shown while a wire's middle dot is hovered on the Signal Lab's canvas. the server has
// nothing of its own for it: a copy of the graph with an Inspector on that wire is asked about

import { drawSpinner } from "./canvas-spinner";
import { drawInspector, tickText, type PlotPalette } from "./inspector-plot";
import {
  fetchInspections,
  INSPECTOR_TYPE,
  NODE_POINTS,
  type InspectorData,
  type InspectorLook,
} from "./lab-inspect";

// how long the dot is hovered before anything is asked for
export const PEEK_DELAY_MS = 300;
const WIDTH = 280;
const HEIGHT = 180;
const FOOTER = 18;
const GAP = 12;
// how far the pointer may be from the dot and still be on it, in canvas units
const REACH = 6;

const LOOK: InspectorLook = {
  title: "",
  show_legend: false,
  style: "lines",
  x_min: null,
  x_max: null,
  y_min: null,
  y_max: null,
  log_x: false,
  log_y: false,
};

// a wire by the output it leaves
export interface Wire {
  origin: number;
  slot: number;
}

interface Node {
  id: number;
  type: string;
  [key: string]: unknown;
}

type Link = [number, number, number, number, number, ...unknown[]];

interface Graph {
  nodes?: Node[];
  links?: Link[];
}

// what has to run to know what is on a wire, with an Inspector added to it
export function peekGraph(graph: object, wire: Wire): { graph: object; node: number } {
  const { nodes = [], links = [] } = graph as Graph;
  const feeds = new Set([wire.origin]);
  const waiting = [wire.origin];
  while (waiting.length) {
    const target = waiting.pop();
    for (const link of links) {
      if (link[3] !== target || feeds.has(link[1])) continue;
      feeds.add(link[1]);
      waiting.push(link[1]);
    }
  }
  const node = Math.max(0, ...nodes.map((n) => n.id)) + 1;
  const link = Math.max(0, ...links.map((l) => l[0])) + 1;
  const inspector = {
    id: node,
    type: INSPECTOR_TYPE,
    inputs: [
      { name: "x", type: "series", link: null },
      { name: "signal", type: "series", link },
    ],
    outputs: [],
    properties: {},
  };
  return {
    node,
    graph: {
      ...graph,
      nodes: [...nodes.filter((n) => feeds.has(n.id)), inspector],
      links: [
        ...links.filter((l) => feeds.has(l[1]) && feeds.has(l[3])),
        [link, wire.origin, wire.slot, node, 1, "series"],
      ],
    },
  };
}

export interface Peek {
  data: InspectorData | undefined;
  loading: boolean;
}

// what to show for the hovered wire, kept until the graph or the trial changes
export function wirePeek(serialize: () => object | null | undefined) {
  let hovered = "";
  let since = 0;
  let scope = "";
  // counts the clears, so an answer to an earlier question is dropped
  let round = 0;
  const found = new Map<string, InspectorData | undefined>();
  const asking = new Set<string>();

  function clear() {
    round++;
    found.clear();
    asking.clear();
  }

  async function ask(wire: Wire, key: string, trialId: string) {
    const graph = serialize();
    if (!graph) return;
    const asked = round;
    asking.add(key);
    const question = peekGraph(graph, wire);
    const answers = await fetchInspections(question.graph, trialId, NODE_POINTS);
    if (asked !== round) return;
    asking.delete(key);
    found.set(
      key,
      answers?.find((d) => d.node === question.node),
    );
  }

  return {
    clear,
    // called each frame: null until a wire has been hovered long enough
    at(wire: Wire | null, now: number, trialId: string): Peek | null {
      if (trialId !== scope) {
        scope = trialId;
        clear();
      }
      const key = wire ? `${wire.origin}:${wire.slot}` : "";
      if (key !== hovered) {
        hovered = key;
        since = now;
      }
      if (!wire || now - since < PEEK_DELAY_MS) return null;
      if (!found.has(key) && !asking.has(key)) void ask(wire, key, trialId);
      return { data: found.get(key), loading: asking.has(key) };
    },
  };
}

// the parts of LiteGraph's canvas the hover is read from
export interface PeekCanvas {
  over_link_center: { origin_id: number; origin_slot: number; _pos: ArrayLike<number> } | null;
  graph_mouse: ArrayLike<number>;
}

// and what placing the panel takes
export interface LabCanvas extends PeekCanvas {
  canvas: { width: number; height: number };
  // set to have the next frame painted
  dirty_canvas: boolean;
  convertOffsetToCanvas(pos: ArrayLike<number>): ArrayLike<number>;
}

// the wire whose dot the pointer is on. LiteGraph keeps the last one after the pointer moves onto a node
export function hoveredWire(canvas: PeekCanvas): Wire | null {
  const link = canvas.over_link_center;
  if (!link) return null;
  const off = (axis: number) => Math.abs(canvas.graph_mouse[axis]! - link._pos[axis]!);
  if (off(0) > REACH || off(1) > REACH) return null;
  return { origin: link.origin_id, slot: link.origin_slot };
}

// the lowest and highest value of what was found, with its unit, or nothing
export function peekSummary(data: InspectorData | undefined): string {
  let low = Infinity;
  let high = -Infinity;
  for (const trace of data?.traces ?? []) {
    for (const value of trace.y) {
      if (value === null) continue;
      low = Math.min(low, value);
      high = Math.max(high, value);
    }
  }
  if (low > high) return "";
  const unit = data?.traces[0]?.unit;
  return `min ${tickText(low)}   max ${tickText(high)}${unit ? `   [${unit}]` : ""}`;
}

export interface PeekPalette extends PlotPalette {
  border: string;
  ring: string;
  arc: string;
}

// draws the panel beside `dot`, in screen pixels, on whichever side of it there is room
export function drawPeek(
  ctx: CanvasRenderingContext2D,
  dot: ArrayLike<number>,
  room: { width: number; height: number },
  peek: Peek,
  palette: PeekPalette,
  now: number,
) {
  const place = (at: number, size: number, limit: number) =>
    Math.max(0, at + GAP + size > limit ? at - GAP - size : at + GAP);
  const x = place(dot[0]!, WIDTH, room.width);
  const y = place(dot[1]!, HEIGHT, room.height);
  const plot = { x, y, width: WIDTH, height: HEIGHT - FOOTER };

  ctx.save();
  ctx.fillStyle = palette.well;
  ctx.fillRect(x, y, WIDTH, HEIGHT);
  ctx.strokeStyle = palette.border;
  ctx.lineWidth = 1;
  ctx.strokeRect(x + 0.5, y + 0.5, WIDTH - 1, HEIGHT - 1);
  drawInspector(ctx, plot, peek.data, LOOK, palette, peek.loading ? "" : "It could not be read");
  if (peek.loading) drawSpinner(ctx, plot, palette.ring, palette.arc, now);
  ctx.font = "11px monospace";
  ctx.fillStyle = palette.muted;
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillText(peekSummary(peek.data), x + WIDTH / 2, y + HEIGHT - FOOTER / 2, WIDTH - 8);
  ctx.restore();
}
