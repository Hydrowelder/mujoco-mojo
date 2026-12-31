// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// the open lab on screen: the graph, the pan and zoom, what is selected and the undo history, and every change that
// can be made to them. view.ts draws it, interact.ts turns the pointer and keys into these calls, and what needs the
// rest of the page is asked of `host`

import type { InspectorData, InspectorLook } from "../nodes/inspect";
import { groupNodes, isGroup, ungroupNode } from "../canvas/group";
import { parseBox } from "../nodes/trim";
import { isLoose, pullOut, toggleBypass, wireNewNode, wireUnder, type Wire, type WireEnd } from "../canvas/wiring";
import { sourceLab } from "../schemas";
import { kindOf, textOf, type Catalog, type SettingSpec } from "./catalog";
import { extractNodes } from "./extract";
import {
  boundsOf,
  FRAME_FONT,
  frameHead,
  inside,
  layoutNode,
  nodeBox,
  portPosition,
  TITLE,
  wirePoint,
  type Box,
  type NodeLayout,
  type Point,
} from "./geometry";
import * as model from "./graph";
import type { LabFrameJson, LabGraphJson, LabNodeJson, Slot } from "./graph";
import { labHistories } from "./history";
import { arrange, notesAbove } from "./layout";
import { labMenu } from "./menu";
import { conditionLabels, cycleOf, emptyContext, graphStatus, type GraphStatus, type LabContext } from "./status";
import { createView, type Scene } from "./view";
import { centerOn, fit, homeView, snap, toScreen, zoomAt, type View } from "./viewport";

const CLIPBOARD_KEY = "mojo-lab-clipboard";
const SNAP_KEY = "mojo-lab-snap";
const TYPING_PAUSE_MS = 400;
// how far a pasted copy sits from what it was copied from
const PASTE_STEP = 20;
const FRAME_PAD = 20;
// the zooms at which going to a node leaves the zoom as it is
const READABLE_MIN = 0.6;
const READABLE_MAX = 1.5;
const WAITING = "Wire a signal in to see it here";

export interface EditorHost {
  // the graph the open tab counts as saved, or null when it never had one
  baseline(): string | null;
  setBaseline(state: string): void;
  dirtyChanged(dirty: boolean): void;
  // a new step was added to undo
  stepped(): void;
  drawPlot(
    context: CanvasRenderingContext2D,
    box: Box,
    data: InspectorData | undefined,
    look: InspectorLook,
    waiting: string,
    loading: boolean,
  ): void;
  toast(message: string, kind: "info" | "error"): void;
  fetchLab(name: string): Promise<LabGraphJson>;
}

export interface Place {
  pos: Point;
  from?: Slot;
  to?: Slot;
}

export type Side = "left" | "right" | "top" | "bottom";

const send = (name: string, detail?: object) => document.dispatchEvent(new CustomEvent(`mojo:${name}`, { detail }));

const copy = <T>(value: T): T => JSON.parse(JSON.stringify(value)) as T;

export function createEditor(root: HTMLElement, catalog: Catalog, host: EditorHost) {
  let graph = model.emptyGraph();
  let transform: View = homeView();
  let context = emptyContext();
  let status: GraphStatus = { nodes: new Map(), cyclicLinks: new Set() };
  let layouts = new Map<number, NodeLayout>();
  const selection = new Set<number>();
  let frame: number | null = null;
  let problems = new Set<number>();
  let inspections = new Map<number, InspectorData>();
  let inspecting = false;
  let spinning = 0;
  let shownTab: string | null = null;
  let typing: ReturnType<typeof setTimeout> | null = null;
  // while a node is being dragged, its pull out of its wires is one step with where it is let go
  let holding = false;
  // on unless the user turned it off
  let snapping = localStorage.getItem(SNAP_KEY) !== "false";
  // a position or size, on the grid while snapping is on
  const snapped = (value: number): number => (snapping ? snap(value) : value);
  const menu = labMenu();

  const view = createView(root, {
    set: (node, name, value) => setProperty(node, name, value),
    action: (node, action) => act(node, action),
    pick: (node, setting) => pick(node, setting),
    choose: (anchor, choices, current, set) =>
      menu.open(
        anchor,
        choices.map(({ value, label, hint }) => ({ label, hint, active: value === current, run: () => set(value) })),
      ),
    resized: () => render(),
    travel: (point) => setTransform(centerOn(transform, point, roomWidth(), roomHeight())),
    zoom(factor, at) {
      // the spot under the pointer stays put, and what is on screen closes in on it or spreads out from it
      setTransform(zoomAt(transform, toScreen(transform, at), factor));
      view.drawPlots();
    },
    drawPlot(id, ctx, box) {
      const node = model.findNode(graph, id);
      if (!node) return;
      const wired = !!node.inputs?.some((input) => input.name !== "x" && input.link != null);
      host.drawPlot(
        ctx,
        box,
        inspections.get(id),
        node.properties as unknown as InspectorLook,
        wired ? "" : WAITING,
        wired && inspecting,
      );
    },
  });

  // works out what each node shows and how big that makes it, which is saved with the lab
  function measure(target: LabGraphJson, known: GraphStatus, bodies: boolean): Map<number, NodeLayout> {
    const made = new Map<number, NodeLayout>();
    for (const node of target.nodes) {
      const spec = catalog.get(node.type);
      if (!spec) {
        made.set(node.id, { width: node.size?.[0] ?? 200, height: node.size?.[1] ?? 55, settings: [], description: [] });
        continue;
      }
      const body = bodies ? view.bodyHeight(node.id) : undefined;
      const layout = layoutNode(node, spec, { ...known.nodes.get(node.id), ...(body ? { body } : {}) });
      node.size = [layout.width, layout.height];
      made.set(node.id, layout);
    }
    return made;
  }

  const scene = (): Scene => ({ graph, catalog, status, layouts, view: transform, selection, frame, problems });

  function render(): void {
    status = graphStatus(graph, catalog, context);
    layouts = measure(graph, status, true);
    view.render(scene());
  }

  // ── history and the unsaved mark ───────────────────────────────────────────

  // a graph as it compares: sized as the editor would size it, so only what a person would see is left
  const compared = new Map<string, string>();
  function normalize(state: string): string {
    let found = compared.get(state);
    if (found === undefined) {
      const loaded = model.loadGraph(JSON.parse(state), catalog);
      measure(loaded, graphStatus(loaded, catalog, emptyContext()), false);
      found = model.canonical(loaded);
      if (compared.size > 200) compared.clear();
      compared.set(state, found);
    }
    return found;
  }

  const histories = labHistories((a, b) => normalize(a) === normalize(b));

  function snapshot(): string {
    const data = { ...graph, extra: { ...(graph["extra"] as object | undefined) } };
    delete (data.extra as { viewport?: View }).viewport;
    return JSON.stringify(data);
  }

  function hasUnsavedChanges(): boolean {
    const baseline = host.baseline();
    if (baseline === null) return graph.nodes.length > 0;
    return !baseline || normalize(snapshot()) !== normalize(baseline);
  }

  function notify(): void {
    host.dirtyChanged(hasUnsavedChanges());
    send("lab-changed");
  }

  function record(): void {
    if (histories.record(snapshot())) host.stepped();
    notify();
  }

  function flush(): void {
    if (!typing) return;
    clearTimeout(typing);
    typing = null;
    record();
  }

  // draws a change and keeps it as a step
  function commit(): void {
    render();
    record();
  }

  // the same for a change that comes a keystroke at a time
  function commitSoon(): void {
    render();
    if (typing) clearTimeout(typing);
    typing = setTimeout(() => {
      typing = null;
      record();
    }, TYPING_PAUSE_MS);
  }

  function step(state: string | null): void {
    if (state === null) return;
    graph = model.loadGraph(JSON.parse(state), catalog);
    frame = null;
    for (const id of [...selection]) if (!model.findNode(graph, id)) selection.delete(id);
    render();
    notify();
  }

  // the canvas as it is before a gesture, for giving the gesture up
  const mark = () => ({ state: snapshot(), selected: [...selection] });

  function revert(to: ReturnType<typeof mark>): void {
    holding = false;
    selection.clear();
    for (const id of to.selected) selection.add(id);
    graph = model.loadGraph(JSON.parse(to.state), catalog);
    render();
  }

  // ── selection ──────────────────────────────────────────────────────────────

  function select(ids: Iterable<number>, add = false): void {
    if (!add) selection.clear();
    for (const id of ids) selection.add(id);
    frame = null;
    view.render(scene());
  }

  const chosen = (): LabNodeJson[] => graph.nodes.filter((n) => selection.has(n.id));

  // a node is drawn over the ones before it, so the last is in front. the order is saved, but moving a node
  // forward is not a change to keep on its own
  function raise(id: number): void {
    const index = graph.nodes.findIndex((n) => n.id === id);
    if (index < 0 || index === graph.nodes.length - 1) return;
    graph.nodes.push(...graph.nodes.splice(index, 1));
    view.render(scene());
  }

  // back to the size a new node of its kind would be, which is just big enough for what it holds
  function resetSize(ids: Iterable<number> = selection): void {
    for (const id of ids) {
      const node = model.findNode(graph, id);
      if (!node) continue;
      node.size = [0, 0];
      delete node.flags?.["width"];
      delete node.flags?.["height"];
    }
    commit();
  }

  // ── wiring ─────────────────────────────────────────────────────────────────

  const canBypass = (node: { type?: string }): boolean => !!catalog.get(node.type ?? "")?.bypass;

  // points along a wire, for telling whether a node lies on it
  function trace(wire: Wire): Point[] {
    const from = model.findNode(graph, wire.origin_id);
    const to = model.findNode(graph, wire.target_id);
    if (!from || !to) return [];
    const a = portPosition(from, "output", wire.origin_slot);
    const b = portPosition(to, "input", wire.target_slot);
    return Array.from({ length: 41 }, (_, i) => wirePoint(a, b, i / 40));
  }

  // the wire a node would go into if let go where it is
  function wireBelow(id: number): Wire | null {
    const node = model.findNode(graph, id);
    if (!node || selection.size > 1) return null;
    const wires = model.wireView(graph, catalog);
    const held = wires.node(id)!;
    return isLoose(held) ? wireUnder(held, nodeBox(node), wires.graph, trace) : null;
  }

  function splice(id: number): boolean {
    const wire = wireBelow(id);
    if (!wire) return false;
    const wires = model.wireView(graph, catalog);
    const end = (node: number, slot: number): WireEnd => ({ node: wires.node(node)!, slot });
    wireNewNode(wires.node(id)!, end(wire.origin_id, wire.origin_slot), end(wire.target_id, wire.target_slot));
    return true;
  }

  // takes nodes out of their wires, joining what fed them to what they fed where they only changed a signal
  function detach(ids: Iterable<number>): void {
    const wires = model.wireView(graph, catalog);
    for (const id of ids) {
      const node = wires.node(id);
      if (node) pullOut(node, wires.graph, canBypass(node));
    }
  }

  // ── nodes ──────────────────────────────────────────────────────────────────

  function addNodeOfType(type: string, settings: Record<string, unknown>, place: Place): LabNodeJson | null {
    const spec = catalog.get(type);
    if (!spec) return null;
    const node = model.addNode(graph, model.createNode(spec, place.pos));
    Object.assign(node.properties!, settings);
    // a node added on a wire sits centered where the wire was pressed
    if (place.from && place.to) node.pos = [place.pos[0] - spec.width / 2, place.pos[1]];
    node.pos = [snapped(node.pos[0]), snapped(node.pos[1])];
    const wires = model.wireView(graph, catalog);
    const end = (at: Slot | undefined): WireEnd | null => {
      const other = at && wires.node(at.node);
      return other ? { node: other, slot: at.slot } : null;
    };
    wireNewNode(wires.node(node.id)!, end(place.from), end(place.to));
    selection.clear();
    selection.add(node.id);
    commit();
    root.focus();
    return node;
  }

  function setProperty(id: number, name: string, value: unknown): void {
    const node = model.findNode(graph, id);
    if (!node) return;
    node.properties ??= {};
    let next = value;
    if (kindOf(node.type) === "trim" && name === "equals" && typeof value === "string") {
      const previous = node.properties["equals"];
      next = parseBox(value, typeof previous === "number" ? previous : null, conditionLabels(graph, node, context));
    }
    node.properties[name] = next;
    // a node only as wide as its old words is measured again, so it can shrink back
    const spec = catalog.get(node.type);
    const widget = spec?.settings.find((s) => s.name === name)?.widget;
    if (spec && widget && !["number", "toggle", "choice", "hidden"].includes(widget)) node.size = [spec.width, node.size![1]];
    commit();
    if (widget === "template") void loadTemplate(id);
  }

  // puts a saved template's graph in the node that runs it, with the template's ports
  async function loadTemplate(id: number): Promise<void> {
    const name = textOf(model.findNode(graph, id)?.properties?.["name"]);
    if (!name) return;
    let held: LabGraphJson;
    try {
      held = await host.fetchLab(name);
    } catch (error) {
      host.toast(String(error), "error");
      return;
    }
    // the graph may have been replaced while it was fetched
    const node = model.findNode(graph, id);
    if (!node || node.properties?.["name"] !== name) return;
    const ports = (kind: string, fallback: string) =>
      held.nodes.filter((n) => kindOf(n.type) === kind).map((n) => textOf(n.properties?.["label"]) || fallback);
    node.properties["graph"] = held;
    model.setPorts(graph, catalog, node, ports("template_in", "in"), ports("template_out", "out"));
    commit();
  }

  function pick(id: number, setting: SettingSpec): void {
    const events: Partial<Record<SettingSpec["widget"], string>> = {
      signal: "lab-pick-column",
      variable: "lab-pick-variable",
      quaternion: "lab-pick-quat",
      origin: "lab-pick-origin",
      template: "lab-pick-template",
    };
    const event = events[setting.widget];
    if (event) send(event, { nodeId: id });
  }

  function act(id: number, action: string): void {
    const node = model.findNode(graph, id);
    if (!node) return;
    const properties = node.properties ?? {};
    if (action === "plot") send("lab-plot", { label: textOf(properties["label"]) || `out_${id}` });
    else if (action === "expand") send("lab-inspect-expand", { nodeId: id });
    else if (action === "edit_note") send("lab-note", { id });
    else if (action === "ungroup") ungroup(id);
    else if (action === "open_lab") {
      const name =
        kindOf(node.type) === "template_ref"
          ? textOf(properties["name"])
          : sourceLab(textOf(properties["column"]))?.lab;
      if (name) send("lab-open", { name });
    }
  }

  function removeSelection(): void {
    if (selection.size) {
      detach(selection);
      model.removeNodes(graph, catalog, selection);
      selection.clear();
    } else if (frame !== null) {
      model.framesOf(graph).splice(frame, 1);
      frame = null;
    } else return;
    commit();
  }

  function copySelection(): void {
    if (selection.size) localStorage.setItem(CLIPBOARD_KEY, JSON.stringify(model.copyNodes(graph, selection)));
  }

  function paste(at: Point | null, fed = false): void {
    const held = localStorage.getItem(CLIPBOARD_KEY);
    if (!held) return;
    const clip = JSON.parse(held) as model.Clip;
    // with no pointer to go by, the copy sits just off what it was copied from
    if (!at) for (const node of clip.nodes) node.pos = [node.pos[0] + PASTE_STEP, node.pos[1] + PASTE_STEP];
    const added = model.pasteNodes(graph, clip, at, fed);
    selection.clear();
    for (const node of added) selection.add(node.id);
    if (added.length) commit();
  }

  // copies of the selection where the originals are, selected to be dragged off. the drag records the step
  function duplicate(): void {
    const added = model.pasteNodes(graph, model.copyNodes(graph, selection), null);
    // not `select`, which draws at once, before the copies have been laid out
    selection.clear();
    for (const node of added) selection.add(node.id);
    render();
  }

  function clone(): void {
    duplicate();
    moveNodes(selection, PASTE_STEP, PASTE_STEP);
    commit();
  }

  function setFlag(flag: "collapsed" | "pinned", ids: Iterable<number> = selection): void {
    const nodes = graph.nodes.filter((n) => new Set(ids).has(n.id));
    const on = nodes.some((n) => !n.flags?.[flag]);
    for (const node of nodes) {
      node.flags ??= {};
      if (on) node.flags[flag] = true;
      else delete node.flags[flag];
    }
    if (nodes.length) commit();
  }

  function bypass(): void {
    const wires = model.wireView(graph, catalog);
    if (toggleBypass(chosen().map((n) => wires.node(n.id)!), canBypass)) commit();
  }

  // colors nodes without keeping it as a step, while the color is still being chosen
  function paint(ids: ReadonlySet<number>, color: string | null): void {
    for (const node of graph.nodes) {
      if (!ids.has(node.id)) continue;
      node.flags ??= {};
      if (color) node.flags["color"] = color;
      else delete node.flags["color"];
    }
    render();
  }

  function paintFrame(index: number, color: string | null): void {
    const held = model.framesOf(graph)[index];
    if (!held) return;
    if (color) held.color = color;
    else delete held.color;
    view.render(scene());
  }

  function setShape(shape: number): void {
    for (const node of chosen()) node.shape = shape;
    commit();
  }

  function setTitle(id: number, title: string): void {
    const node = model.findNode(graph, id);
    if (!node) return;
    if (title && title !== catalog.get(node.type)?.title) node.title = title;
    else delete node.title;
    commit();
  }

  function renameSlot(id: number, side: "input" | "output", slot: number, label: string): void {
    const node = model.findNode(graph, id);
    const held = (side === "input" ? node?.inputs : node?.outputs)?.[slot];
    if (!held) return;
    if (label && label !== held.name) held.label = label;
    else delete held.label;
    commit();
  }

  function align(side: Side): void {
    const boxes = chosen().map((node) => ({ node, box: nodeBox(node) }));
    const bounds = boundsOf(boxes.map((b) => b.box));
    if (!bounds || boxes.length < 2) return;
    for (const { node, box } of boxes) {
      if (side === "left") node.pos = [bounds.x, node.pos[1]];
      if (side === "right") node.pos = [bounds.x + bounds.width - box.width, node.pos[1]];
      if (side === "top") node.pos = [node.pos[0], bounds.y + TITLE];
      if (side === "bottom") node.pos = [node.pos[0], bounds.y + bounds.height - box.height + TITLE];
    }
    commit();
  }

  // ── groups and extracting ──────────────────────────────────────────────────

  function group(): void {
    const grouped = selection.size ? groupNodes(copy(graph), [...selection]) : null;
    if (!grouped) {
      host.toast("Select nodes to group. Signal Outs and Inspectors stay out of a group.", "info");
      return;
    }
    graph = model.loadGraph(grouped, catalog);
    selection.clear();
    selection.add(graph.last_node_id!);
    commit();
  }

  function ungroup(id?: number): void {
    const found = id ?? chosen().find(isGroup)?.id;
    const apart = found === undefined ? null : ungroupNode(copy(graph), found);
    if (!apart) {
      host.toast("Select a group to ungroup.", "info");
      return;
    }
    const before = new Set(graph.nodes.map((n) => n.id));
    graph = model.loadGraph(apart, catalog);
    selection.clear();
    for (const node of graph.nodes) if (!before.has(node.id)) selection.add(node.id);
    commit();
  }

  // ── frames ─────────────────────────────────────────────────────────────────

  // the nodes whose middle a frame is drawn around
  function framed(held: LabFrameJson): number[] {
    const [x, y, width, height] = held.bounding;
    return graph.nodes
      .filter((node) => {
        const box = nodeBox(node);
        return inside([box.x + box.width / 2, box.y + box.height / 2], { x, y, width, height });
      })
      .map((node) => node.id);
  }

  function addFrame(at: Point): void {
    const bounds = boundsOf(chosen().map(nodeBox));
    model.framesOf(graph).push({
      title: "Frame",
      bounding: bounds
        ? [
            bounds.x - FRAME_PAD,
            bounds.y - FRAME_PAD - frameHead(FRAME_FONT),
            bounds.width + FRAME_PAD * 2,
            bounds.height + FRAME_PAD * 2 + frameHead(FRAME_FONT),
          ]
        : [at[0], at[1], 300, 200],
      color: "util",
      font_size: FRAME_FONT,
    });
    commit();
  }

  // drawn only, so that a size can be tried before it is kept
  function sizeFrameTitle(index: number, font: number): void {
    const held = model.framesOf(graph)[index];
    if (!held) return;
    held.font_size = font;
    view.render(scene());
  }

  function setFrame(index: number, changes: { title?: string; color?: string }): void {
    const held = model.framesOf(graph)[index];
    if (!held) return;
    Object.assign(held, changes);
    commit();
  }

  function pinFrame(index: number): void {
    const held = model.framesOf(graph)[index];
    if (!held) return;
    held.flags ??= {};
    if (model.pinnedFrame(held)) delete held.flags["pinned"];
    else held.flags["pinned"] = true;
    commit();
  }

  function removeFrame(index: number): void {
    model.framesOf(graph).splice(index, 1);
    frame = null;
    commit();
  }

  // ── gestures: moving, resizing and the rest, recorded once when they end ───

  // a number dragged along, held within its bounds
  function preview(id: number, name: string, value: number): void {
    const node = model.findNode(graph, id);
    const spec = node && catalog.get(node.type)?.settings.find((s) => s.name === name);
    if (!node || !spec) return;
    const whole = spec.precision === 0 ? Math.round(value) : value;
    node.properties![name] = Math.min(spec.max ?? Infinity, Math.max(spec.min ?? -Infinity, whole));
    render();
  }

  function moveNodes(ids: Iterable<number>, dx: number, dy: number): void {
    const moving = new Set(ids);
    for (const node of graph.nodes) {
      if (moving.has(node.id) && !node.flags?.["pinned"]) node.pos = [node.pos[0] + dx, node.pos[1] + dy];
    }
    view.render(scene());
  }

  function moveFrame(index: number, dx: number, dy: number, held: number[]): void {
    const moved = model.framesOf(graph)[index];
    // the nodes inside stay too, or a drag on a pinned frame would empty it
    if (!moved || model.pinnedFrame(moved)) return;
    const [x, y, width, height] = moved.bounding;
    moved.bounding = [x + dx, y + dy, width, height];
    moveNodes(held, dx, dy);
  }

  function resizeNode(id: number, width: number, height: number): void {
    const node = model.findNode(graph, id);
    const spec = node && catalog.get(node.type);
    if (!node || !spec) return;
    const wide = Math.max(spec.width, width);
    node.size = [wide, height];
    node.flags ??= {};
    // narrower than its words is the user's doing, and is kept
    if (wide < layoutNode({ ...node, flags: {}, size: [0, 0] }, spec).width) node.flags["width"] = wide;
    else delete node.flags["width"];
    // a plot and a note keep the height they are given. any other node is as tall as what it holds, so a taller
    // one is marked as the user's doing
    if (!spec.actions.includes("expand") && !spec.actions.includes("edit_note")) {
      const natural = layoutNode({ ...node, flags: {} }, spec, status.nodes.get(id)).height;
      if (height > natural) node.flags["height"] = height;
      else delete node.flags["height"];
    }
    render();
  }

  function resizeFrame(index: number, bounding: LabFrameJson["bounding"]): void {
    const held = model.framesOf(graph)[index];
    if (!held || model.pinnedFrame(held)) return;
    held.bounding = bounding;
    view.render(scene());
  }

  // ── the view ───────────────────────────────────────────────────────────────

  const roomWidth = () => root.clientWidth || 800;
  const roomHeight = () => root.clientHeight || 600;

  function setTransform(next: View): void {
    transform = next;
    view.setView(next);
  }

  function fitView(boxes: Box[] = graph.nodes.map(nodeBox), atMost?: number): void {
    setTransform(fit(boxes, roomWidth(), roomHeight(), atMost));
    view.drawPlots();
  }

  function reveal(id: number): void {
    const node = model.findNode(graph, id);
    if (!node) return;
    const box = nodeBox(node);
    // the zoom is kept unless the node could hardly be read at it
    const scale = transform.scale < READABLE_MIN || transform.scale > READABLE_MAX ? 1 : transform.scale;
    const middle: Point = [box.x + box.width / 2, box.y + box.height / 2];
    setTransform(centerOn({ ...transform, scale }, middle, roomWidth(), roomHeight()));
    view.drawPlots();
    select([id]);
  }

  // puts every node and frame on the grid while snapping is on, for what was laid out without it. what is
  // pinned stays where it is
  function alignToGrid(): void {
    for (const node of graph.nodes) {
      if (!node.flags?.["pinned"]) node.pos = [snapped(node.pos[0]), snapped(node.pos[1])];
    }
    for (const held of model.framesOf(graph).filter((f) => !model.pinnedFrame(f))) {
      const [x, y, width, height] = held.bounding;
      const [left, top] = [snapped(x), snapped(y)];
      held.bounding = [left, top, snapped(x + width) - left, snapped(y + height) - top];
    }
  }

  function arrangeNodes(): void {
    render();
    arrange(graph);
    alignToGrid();
    commit();
    fitView();
  }

  // lays out a lab made for the user, as part of the step that made it
  function arrangeNew(): void {
    render();
    arrange(graph);
    notesAbove(graph);
    alignToGrid();
    render();
    histories.replace(snapshot());
    fitView();
    notify();
  }

  // ── tabs ───────────────────────────────────────────────────────────────────

  function showTab(tab: string | null): void {
    histories.show(tab);
    shownTab = tab;
  }

  // puts a tab's graph on the canvas
  function load(saved: unknown, viewport: View | null | undefined): void {
    const source = (typeof saved === "string" && saved ? JSON.parse(saved) : saved) as LabGraphJson | null;
    graph = model.loadGraph(source || null, catalog);
    const extra = graph["extra"] as { viewport?: View } | undefined;
    const held = viewport ?? extra?.viewport;
    delete extra?.viewport;
    transform = held ? { scale: held.scale, offset: [held.offset[0], held.offset[1]] } : homeView();
    selection.clear();
    frame = null;
    render();
    // a tab with no saved graph yet counts what it was opened with as saved
    if (host.baseline() === null) host.setBaseline(snapshot());
    if (histories.settle(snapshot())) host.stepped();
    notify();
  }

  function spin(): void {
    cancelAnimationFrame(spinning);
    if (!inspecting) return;
    spinning = requestAnimationFrame(() => {
      view.drawPlots();
      spin();
    });
  }

  render();

  return {
    view,
    catalog,
    graph: () => graph,
    transform: () => transform,
    setTransform,
    context: () => context,
    setContext(next: Partial<LabContext>): void {
      context = { ...context, ...next };
      render();
    },
    isCyclicInput: (column: string): boolean => cycleOf(graph, context).columns.has(column),
    render,
    commit,
    mark,
    revert,
    snapped,
    snapping: () => snapping,
    setSnapping(on: boolean): void {
      snapping = on;
      localStorage.setItem(SNAP_KEY, String(on));
    },

    selection,
    selectedFrame: () => frame,
    select,
    selectFrame(index: number | null): void {
      selection.clear();
      frame = index;
      view.render(scene());
    },

    addNodeOfType,
    setProperty,
    // a change made to the graph from outside the canvas, kept as a step
    edit(change: (graph: LabGraphJson) => void): void {
      change(graph);
      commit();
    },
    loadTemplate,
    removeSelection,
    copySelection,
    paste,
    duplicate,
    clone,
    preview,
    // takes the wire off an input while it is carried elsewhere
    unplug(node: number, slot: number): void {
      if (model.disconnectInput(graph, catalog, node, slot)) render();
    },
    collapse: (ids?: Iterable<number>) => setFlag("collapsed", ids),
    pin: () => setFlag("pinned"),
    bypass,
    canBypass,
    menu,
    paint,
    paintFrame,
    sizeFrameTitle,
    raise,
    resetSize,
    setShape,
    setTitle,
    renameSlot,
    align,
    group,
    ungroup,
    extract: (ids: ReadonlySet<number>): LabGraphJson | null => extractNodes(graph, catalog, ids),

    // `off` is an input the wire leaves for this one, as part of the same change
    connect(from: Slot, to: Slot, off?: Slot): void {
      if (!model.connect(graph, catalog, from, to)) return;
      if (off) model.disconnectInput(graph, catalog, off.node, off.slot);
      commit();
    },
    disconnect(node: number, slot: number): void {
      if (model.disconnectInput(graph, catalog, node, slot)) commit();
    },
    wireBelow,
    // called when a dragged node is let go
    drop(id: number): void {
      holding = false;
      splice(id);
      commit();
    },
    pull(id: number): void {
      const node = model.findNode(graph, id);
      if (!node || !canBypass(node)) return;
      holding = true;
      detach([id]);
      render();
    },
    holding: () => holding,

    addFrame,
    setFrame,
    pinFrame,
    removeFrame,
    framed,

    moveNodes,
    moveFrame,
    resizeNode,
    resizeFrame,

    fitView,
    reveal,
    highlight: (id: number | null): void => view.markFound(id),
    arrange: arrangeNodes,
    arrangeNew,
    // nothing is recorded when everything is on the grid already, or snapping is off
    snapToGrid(): void {
      alignToGrid();
      commit();
    },

    showTab,
    shownTab: () => shownTab,
    load,
    serialize(): LabGraphJson {
      return copy({ ...graph, extra: { ...(graph["extra"] as object | undefined), viewport: transform } });
    },
    hasUnsavedChanges,
    rebaseline(): void {
      host.setBaseline(snapshot());
    },
    flush,
    undo(): void {
      flush();
      step(histories.undo());
    },
    redo(): void {
      step(histories.redo());
    },
    undoAt: () => histories.undoAt(),
    redoAt: () => histories.redoAt(),
    recordOutside(tab: string, before: object | null, fold: boolean): void {
      histories.outside(tab, before ? JSON.stringify(before) : null, fold);
      // what the canvas holds is older than the tab now
      if (shownTab === tab) shownTab = null;
    },
    mapHistories: (rename: (state: string) => string) => histories.map(rename),
    discardTab(tab: string): void {
      histories.discard(tab);
      if (shownTab === tab) shownTab = null;
    },

    markProblems(found: { node: number }[]): void {
      problems = new Set(found.map((p) => p.node));
      view.render(scene());
    },
    showInspections(found: InspectorData[]): void {
      inspections = new Map(found.map((data) => [data.node, data]));
      view.drawPlots();
    },
    setInspecting(loading: boolean): void {
      inspecting = loading;
      view.drawPlots();
      spin();
    },
    nodeTitle(id: number): string {
      const node = model.findNode(graph, id);
      if (!node) return "";
      const title = status.nodes.get(id)?.title ?? node.type;
      const what = textOf(node.properties?.["column"]) || textOf(node.properties?.["label"]);
      return what ? `${title} (${what})` : title;
    },
    // each node with what it is set to as one line, for finding one
    canvasNodes: () =>
      graph.nodes.map((node) => ({
        id: node.id,
        title: status.nodes.get(node.id)?.title ?? node.type,
        color: view.nodeElement(node.id)?.style.getPropertyValue("--lab-tone"),
        type: node.type,
        text: Object.values(node.properties ?? {}).map(textOf).filter(Boolean).join(" "),
      })),
    noteText(id: number): string | undefined {
      const node = model.findNode(graph, id);
      return node && kindOf(node.type) === "note" ? textOf(node.properties?.["text"]) : undefined;
    },
    setNoteText(id: number, text: string): void {
      const node = model.findNode(graph, id);
      if (!node || kindOf(node.type) !== "note") return;
      node.properties = { ...node.properties, text };
      commitSoon();
    },
    inspectorLook(id: number): Record<string, unknown> | null {
      const node = model.findNode(graph, id);
      return node && kindOf(node.type) === "inspector" ? { ...node.properties } : null;
    },
    setInspectorLook(id: number, look: object): void {
      const node = model.findNode(graph, id);
      if (!node) return;
      node.properties = { ...node.properties, ...look };
      commit();
    },

    destroy(): void {
      cancelAnimationFrame(spinning);
      if (typing) clearTimeout(typing);
      menu.close();
      view.destroy();
    },
  };
}

export type LabEditor = ReturnType<typeof createEditor>;
