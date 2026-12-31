// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// the graph as page elements: HTML nodes and SVG wires, in a layer that is panned and zoomed as one. it only
// draws. pointer and key handling is in interact.ts, and what changes the graph is in editor.ts

import { evalMathExpr } from "../../shared/math-expr";
import { renderNote } from "../nodes/note-text";
import { textOf, type Catalog, type NodeSpec, type SettingSpec } from "./catalog";
import { labMinimap, type MapItem } from "./minimap";
import {
  boxBetween,
  COLLAPSED,
  collapsed,
  nodeBox,
  frameFont,
  frameHead,
  LINE,
  PAD,
  PORT_INSET,
  portPosition,
  ROW,
  SLOT,
  TITLE,
  wirePath,
  wirePoint,
  type Box,
  type NodeLayout,
  type Point,
} from "./geometry";
import { framesOf, pinnedFrame, type LabGraphJson, type LabLinkJson, type LabNodeJson } from "./graph";
import type { GraphStatus, NodeStatus } from "./status";
import { gridLevels, toGraph, type View } from "./viewport";

const SVG = "http://www.w3.org/2000/svg";
// LiteGraph's numbers for a node's corners
const SHAPES: Record<number, string> = { 1: "box", 2: "round", 4: "card" };
const BUTTONS: Record<string, string> = {
  plot: "Plot on chart",
  expand: "Expand",
  edit_note: "Edit text…",
  open_lab: "Open lab",
  ungroup: "Ungroup",
};
const PICKS: Record<string, string> = {
  signal: "Browse…",
  variable: "Browse…",
  quaternion: "Browse…",
  origin: "Browse…",
  template: "Pick",
};
const PLOT_MARGIN = 8;

export interface Scene {
  graph: LabGraphJson;
  catalog: Catalog;
  status: GraphStatus;
  layouts: ReadonlyMap<number, NodeLayout>;
  view: View;
  selection: ReadonlySet<number>;
  // the selected frame, by its place in the graph's list
  frame: number | null;
  // the nodes the problem list is about
  problems: ReadonlySet<number>;
}

export interface Choice {
  value: string;
  label: string;
  hint: string;
}

// the wire being made: joined to a slot, about to open the Add Node picker, or neither
export type Aim = "snap" | "add" | "free";

export interface ViewHandlers {
  set(node: number, setting: string, value: unknown): void;
  action(node: number, action: string): void;
  pick(node: number, setting: SettingSpec): void;
  // drops the choices of a setting down from its box
  choose(anchor: HTMLElement, choices: Choice[], current: string, set: (value: string) => void): void;
  // a note's words took more or less room than before
  resized(): void;
  drawPlot(node: number, context: CanvasRenderingContext2D, box: Box): void;
  // the minimap centers the view on a point, or zooms about one
  travel(point: Point): void;
  zoom(factor: number, at: Point): void;
}

interface NodeView {
  el: HTMLDivElement;
  drawn: string;
  plot: HTMLCanvasElement | null;
  note: HTMLDivElement | null;
}

// the arrow of the Dojo's drop-downs (styles/inputs.css, .dropdown-chevron)
function chevron(): SVGElement {
  const svg = document.createElementNS(SVG, "svg");
  svg.setAttribute("class", "dropdown-chevron");
  svg.setAttribute("viewBox", "0 0 24 24");
  svg.setAttribute("fill", "none");
  svg.setAttribute("stroke", "currentColor");
  svg.setAttribute("stroke-width", "2");
  const arrow = document.createElementNS(SVG, "path");
  arrow.setAttribute("d", "M19 9l-7 7-7-7");
  arrow.setAttribute("stroke-linecap", "round");
  arrow.setAttribute("stroke-linejoin", "round");
  svg.append(arrow);
  return svg;
}

function element<K extends keyof HTMLElementTagNameMap>(
  tag: K,
  className: string,
  text?: string,
): HTMLElementTagNameMap[K] {
  const made = document.createElement(tag);
  made.className = className;
  if (text !== undefined) made.textContent = text;
  return made;
}

const place = (el: HTMLElement, x: number, y: number) => {
  el.style.left = `${x}px`;
  el.style.top = `${y}px`;
};

// a tone's color, or the color an older lab gave a node or frame
const toneColor = (color: string): string => (/^[a-z]+$/.test(color) ? `var(--color-node-${color})` : color);

// the text color that reads on a hex color, by how light it is to the eye. null for a tone
export function inkOn(color: string): string | null {
  const found = /^#([0-9a-f]{2})([0-9a-f]{2})([0-9a-f]{2})$/i.exec(color);
  if (!found) return null;
  const [red, green, blue] = found.slice(1).map((part) => Number.parseInt(part, 16));
  const light = 0.299 * red! + 0.587 * green! + 0.114 * blue!;
  return light > 140 ? "var(--color-on-accent)" : "white";
}

// what a number box holds, or `previous` when what was typed is not one
export function readNumber(typed: string, previous: unknown, setting: SettingSpec): unknown {
  const text = typed.trim();
  if (!text) return setting.default === null ? null : setting.default;
  const parsed = evalMathExpr(text);
  if (parsed === null || !Number.isFinite(parsed)) return previous;
  const rounded = setting.precision === 0 ? Math.round(parsed) : parsed;
  return Math.min(setting.max ?? Infinity, Math.max(setting.min ?? -Infinity, rounded));
}

export function createView(root: HTMLElement, handlers: ViewHandlers) {
  root.classList.add("lab-editor");
  const world = element("div", "lab-world");
  const frames = element("div", "lab-layer");
  // notes are words on the canvas, so the wires run over them
  const notes = element("div", "lab-layer");
  const wires = document.createElementNS(SVG, "svg");
  wires.classList.add("lab-wires");
  const nodes = element("div", "lab-layer");
  // the selected nodes' wires, inside the nodes' layer so that they can lie over other nodes
  const lifted = document.createElementNS(SVG, "svg");
  lifted.classList.add("lab-wires");
  nodes.append(lifted);
  const overlay = document.createElementNS(SVG, "svg");
  overlay.classList.add("lab-wires", "lab-drag-wire");
  world.append(frames, notes, wires, nodes, overlay);
  const hint = element("div", "lab-hint", "Double-click to add a node");
  const select = element("div", "lab-select");
  select.hidden = true;
  const map = labMinimap({ travel: (point) => handlers.travel(point), zoom: (factor, at) => handlers.zoom(factor, at) });
  root.append(world, hint, select, map.el);

  const drawn = new Map<number, NodeView>();
  const bodies = new Map<number, number>();
  const noteSizes = new ResizeObserver((entries) => {
    for (const entry of entries) {
      const body = entry.target as HTMLElement;
      const id = Number(body.dataset["note"]);
      const height = body.offsetHeight;
      if (height && bodies.get(id) !== height) {
        bodies.set(id, height);
        handlers.resized();
      }
    }
  });
  let last: Scene | null = null;
  // a wire lifted off its input, which is not drawn while the one being made stands in for it
  let held: LabLinkJson | null = null;
  // the node pointed out by Find
  let found: number | null = null;

  // the minimap's nodes and frames, in the colors they show in
  function drawMap(view: View): void {
    if (!last) return;
    const tone = (el: Element | undefined) => (el as HTMLElement | undefined)?.style.getPropertyValue("--lab-tone") ?? "";
    const items: MapItem[] = framesOf(last.graph).map((frame, index) => ({
      box: { x: frame.bounding[0], y: frame.bounding[1], width: frame.bounding[2], height: frame.bounding[3] },
      color: tone(frames.children[index]),
      kind: "frame",
      selected: last!.frame === index,
    }));
    for (const node of last.graph.nodes) {
      items.push({
        box: nodeBox(node),
        color: tone(drawn.get(node.id)?.el),
        kind: "node",
        selected: last.selection.has(node.id),
        warning: last.problems.has(node.id) || last.status.nodes.get(node.id)?.tone === "warn",
        found: node.id === found,
      });
    }
    const corner: Point = [root.clientWidth || 800, root.clientHeight || 600];
    map.draw(items, boxBetween(toGraph(view, [0, 0]), toGraph(view, corner)), view.scale);
  }

  function pan(view: View): void {
    const [x, y] = view.offset;
    world.style.transform = `scale(${view.scale}) translate(${x}px, ${y}px)`;
    gridLevels(view.scale).forEach(({ spacing, strength }, level) => {
      root.style.setProperty(`--lab-grid-${level}`, `${spacing}px`);
      root.style.setProperty(`--lab-grid-strength-${level}`, `${Math.round(strength * 100)}%`);
    });
    root.style.setProperty("--lab-grid-x", `${x * view.scale}px`);
    root.style.setProperty("--lab-grid-y", `${y * view.scale}px`);
  }

  // one setting of a node: its name and what edits it
  function widget(node: LabNodeJson, spec: SettingSpec, status: NodeStatus): HTMLElement {
    const row = element("div", "lab-row");
    const value = node.properties?.[spec.name];
    const label = element("span", "lab-label", spec.name);
    label.title = spec.description;
    const named = (control: HTMLElement) => {
      control.dataset["tour"] = spec.name;
      control.dataset["setting"] = spec.name;
      if (spec.description) control.dataset["about"] = spec.description;
      return control;
    };
    const set = (next: unknown) => handlers.set(node.id, spec.name, next);
    row.append(label);

    const combo = status.equals?.type === "combo" && spec.name === "equals" ? status.equals : null;
    if (spec.widget === "toggle") {
      // the Dojo's own switch (styles/buttons.css, .toggle)
      const button = named(element("button", `toggle lab-toggle${value ? " toggle-on" : ""}`)) as HTMLButtonElement;
      button.type = "button";
      button.setAttribute("role", "switch");
      button.setAttribute("aria-checked", String(!!value));
      button.append(element("span", `toggle-thumb${value ? " toggle-thumb-on" : ""}`));
      button.addEventListener("click", () => set(!value));
      row.append(button);
    } else if (spec.widget === "choice" || combo) {
      const current = combo ? combo.value : textOf(value);
      const choices = combo ? [...combo.values!] : [...spec.choices];
      // a lab may hold a value that is no longer offered
      if (!choices.includes(current)) choices.push(current);
      const list = named(element("button", "dropdown-trigger-sm lab-choice")) as HTMLButtonElement;
      list.type = "button";
      list.title = spec.choice_docs[current] ?? "";
      list.append(element("span", "lab-choice-text", current || "(none)"), chevron());
      const offered = choices.map((c) => ({ value: c, label: c || "(none)", hint: spec.choice_docs[c] ?? "" }));
      list.addEventListener("click", () => handlers.choose(list, offered, current, set));
      row.append(list);
    } else {
      const numeric = spec.widget === "number";
      const box = named(element("input", numeric ? "input-number" : "input-text lab-text")) as HTMLInputElement;
      box.type = "text";
      box.spellcheck = false;
      box.autocomplete = "off";
      box.value = textOf(value);
      // a node can be narrower than its words, so the pointer shows them whole
      if (!numeric) box.title = box.value;
      // Enter keeps what was typed, and Escape puts back what was there
      box.addEventListener("keydown", (event) => {
        if (event.key === "Enter") box.blur();
        if (event.key === "Escape") {
          box.value = textOf(node.properties?.[spec.name]);
          box.blur();
        }
      });
      let field: HTMLElement = box;
      if (numeric) {
        box.inputMode = "decimal";
        label.classList.add("lab-scrub");
        label.dataset["scrub"] = spec.name;
        // the arrow keys step it (lib/shell/number-step.ts)
        box.dataset["step"] = String(spec.step ?? 1);
        if (spec.min != null) box.dataset["min"] = String(spec.min);
        if (spec.max != null) box.dataset["max"] = String(spec.max);
        field = element("span", "input-number-wrap lab-number");
        field.append(box);
      }
      box.addEventListener("change", () => {
        const next = numeric ? readNumber(box.value, value, spec) : box.value;
        box.value = textOf(next);
        if (!numeric) box.title = box.value;
        set(next);
      });
      row.append(field);
      const pick = PICKS[spec.widget];
      if (pick) {
        const button = element("button", "btn-secondary-sm lab-pick", pick);
        button.type = "button";
        // named after what it picks, which the panel it opens declares (data-tour-opener)
        button.dataset["tour"] = `Browse ${spec.widget}`;
        button.addEventListener("click", () => handlers.pick(node.id, spec));
        row.append(button);
      }
    }
    return row;
  }

  function port(node: LabNodeJson, side: "input" | "output", slot: number, width: number): HTMLElement[] {
    const held = side === "input" ? node.inputs![slot]! : node.outputs![slot]!;
    const name = held.label || held.name;
    const at = side === "input" ? PORT_INSET : width - PORT_INSET;
    const top = TITLE + (slot + 0.7) * SLOT;
    const dot = element("button", `lab-port lab-port-${side}`);
    dot.type = "button";
    dot.dataset["side"] = side;
    dot.dataset["slot"] = String(slot);
    dot.dataset["tour"] = `${side} ${name}`;
    const wired =
      side === "input" ? node.inputs![slot]!.link != null : !!node.outputs![slot]!.links?.length;
    dot.classList.toggle("lab-wired", wired);
    place(dot, at, top);
    const label = element("span", `lab-port-name lab-port-name-${side}`, name);
    label.dataset["side"] = side;
    label.dataset["slot"] = String(slot);
    place(label, side === "input" ? at + 10 : at - 10, top);
    return [dot, label];
  }

  function build(node: LabNodeJson, spec: NodeSpec | undefined, status: NodeStatus, layout: NodeLayout, into: NodeView) {
    const el = into.el;
    el.replaceChildren();
    // every node has the same buttons, so a tour says which node by its number, as SensAI writes it
    el.dataset["tourKind"] = "node";
    el.dataset["tourKey"] = `n${node.id}`;
    into.plot = null;
    if (into.note) noteSizes.unobserve(into.note);
    into.note = null;

    const title = element("div", "lab-title");
    const fold = element("button", "lab-fold");
    fold.type = "button";
    fold.title = collapsed(node) ? "Expand the node" : "Collapse the node";
    fold.dataset["tour"] = "Collapse";
    fold.dataset["fold"] = "";
    title.append(fold, element("span", "lab-title-text", status.title));
    if (node.flags?.["pinned"]) title.append(element("span", "lab-pin", "📌"));
    if (spec?.description) {
      const help = element("button", "lab-help", "?");
      help.type = "button";
      help.dataset["help"] = "";
      help.dataset["tour"] = "About this node";
      title.append(help);
    }
    el.append(title, element("span", "lab-problem", "!"));
    if (collapsed(node)) {
      // the wires of a folded node meet at the ends of its title
      return;
    }

    const body = element("div", "lab-body");
    el.append(body);
    for (let i = 0; i < (node.inputs?.length ?? 0); i++) el.append(...port(node, "input", i, layout.width));
    for (let i = 0; i < (node.outputs?.length ?? 0); i++) el.append(...port(node, "output", i, layout.width));

    const ports = Math.max(node.inputs?.length ?? 0, node.outputs?.length ?? 0);
    const rows = element("div", "lab-rows");
    rows.style.top = `${TITLE + ports * SLOT + PAD}px`;
    for (const setting of layout.settings) rows.append(widget(node, setting, status));
    for (const action of status.buttons) {
      const row = element("div", "lab-row");
      const button = element("button", "btn-secondary-sm lab-action", BUTTONS[action] ?? action);
      button.type = "button";
      button.addEventListener("click", () => handlers.action(node.id, action));
      row.append(button);
      rows.append(row);
    }
    for (const line of layout.description) rows.append(element("div", "lab-description", line));
    for (const line of status.lines) rows.append(element("div", `lab-line lab-line-${line.tone}`, line.text));
    el.append(rows);

    // where the rows end, below which a plot or a note's words go
    const below =
      TITLE +
      ports * SLOT +
      PAD +
      (layout.settings.length + status.buttons.length) * ROW +
      (layout.description.length + status.lines.length) * LINE;
    const room = TITLE + layout.height - below;
    if (spec?.actions.includes("expand")) {
      into.plot = element("canvas", "lab-plot");
      place(into.plot, PLOT_MARGIN, below);
      into.plot.style.width = `${layout.width - PLOT_MARGIN * 2}px`;
      into.plot.style.height = `${Math.max(0, room - PLOT_MARGIN)}px`;
      el.append(into.plot);
    }
    if (spec?.actions.includes("edit_note")) {
      const words = element("div", "lab-note");
      words.dataset["note"] = String(node.id);
      place(words, PLOT_MARGIN, below);
      words.style.width = `${layout.width - PLOT_MARGIN * 2}px`;
      const text = element("div", "sensai-md");
      renderNote(text, textOf(node.properties?.["text"]) || "Double-click to write a note.");
      words.append(text);
      into.note = words;
      el.append(words);
      noteSizes.observe(words);
    }
    const grip = element("div", "lab-grip");
    grip.dataset["resize"] = "";
    el.append(grip);
  }

  // where a node is and how it looks as a whole, which changes without anything inside it having to
  function move(node: LabNodeJson, status: NodeStatus, layout: NodeLayout, into: NodeView, scene: Scene): void {
    const el = into.el;
    place(el, node.pos[0], node.pos[1] - TITLE);
    const folded = collapsed(node);
    el.style.width = `${folded ? COLLAPSED : layout.width}px`;
    el.style.height = `${TITLE + (folded ? 0 : layout.height)}px`;
    const chosen = status.tone === "warn" ? "warn" : textOf(node.flags?.["color"]) || status.tone;
    el.style.setProperty("--lab-tone", toneColor(chosen));
    // the theme's title text is made for its own tones, so a picked color gets black or white, whichever reads
    const ink = inkOn(chosen);
    if (ink) el.style.setProperty("--lab-title-ink", ink);
    else el.style.removeProperty("--lab-title-ink");
    el.dataset["shape"] = SHAPES[node.shape ?? 0] ?? "round";
    el.classList.toggle("lab-selected", scene.selection.has(node.id));
    el.classList.toggle("lab-collapsed", folded);
    el.classList.toggle("lab-bypassed", !!node.flags?.["bypass"] && !!scene.catalog.get(node.type)?.bypass);
    el.classList.toggle("lab-marked", scene.problems.has(node.id));
  }

  function drawNodes(scene: Scene): void {
    const seen = new Set<number>();
    const titles = new Map<string, number>();
    for (const node of scene.graph.nodes) {
      seen.add(node.id);
      const spec = scene.catalog.get(node.type);
      const status = scene.status.nodes.get(node.id)!;
      const layout = scene.layouts.get(node.id)!;
      let view = drawn.get(node.id);
      if (!view) {
        view = { el: element("div", "lab-node"), drawn: "", plot: null, note: null };
        view.el.dataset["node"] = String(node.id);
        drawn.set(node.id, view);
      }
      const layer = spec?.actions.includes("edit_note") ? notes : nodes;
      if (view.el.parentElement !== layer) layer.append(view.el);
      // the tour finds a node by its area, so two of a title are told apart
      const nth = (titles.get(status.title) ?? 0) + 1;
      titles.set(status.title, nth);
      view.el.dataset["tourArea"] = nth > 1 ? `${status.title} ${nth}` : status.title;

      const contents = JSON.stringify([
        node.type,
        node.properties,
        node.inputs,
        node.outputs?.map((o) => [o.name, o.label, !!o.links?.length]),
        node.flags,
        status,
        layout.width,
        layout.height,
      ]);
      // a box being typed in is left as it is until it is done with, else what was typed would go
      const typing = view.el.contains(document.activeElement) && document.activeElement instanceof HTMLInputElement;
      if (view.drawn !== contents && !typing) {
        view.drawn = contents;
        build(node, spec, status, layout, view);
      }
      move(node, status, layout, view, scene);
      // the graph's order is what is in front, said without moving elements, which would lose a click
      view.el.style.zIndex = String(seen.size);
    }
    for (const [id, view] of drawn) {
      if (seen.has(id)) continue;
      if (view.note) noteSizes.unobserve(view.note);
      view.el.remove();
      drawn.delete(id);
      bodies.delete(id);
    }
  }

  function makeFrame(index: number): HTMLDivElement {
    const el = element("div", "lab-frame");
    el.dataset["frame"] = String(index);
    const grip = element("div", "lab-grip");
    grip.dataset["resize"] = "se";
    el.append(element("div", "lab-frame-title"), grip);
    // the other sides and corners, so a frame can grow any way without being moved, which would take its nodes
    for (const edges of ["n", "s", "e", "w", "ne", "nw", "sw"]) {
      const handle = element("div", "lab-edge");
      handle.dataset["resize"] = edges;
      el.append(handle);
    }
    return el;
  }

  // elements are kept from one draw to the next, since a double click needs both presses on the same one
  function drawFrames(scene: Scene): void {
    const held = framesOf(scene.graph);
    while (frames.children.length > held.length) frames.lastElementChild!.remove();
    held.forEach((frame, index) => {
      const el = (frames.children[index] as HTMLDivElement) ?? frames.appendChild(makeFrame(index));
      const [x, y, width, height] = frame.bounding;
      el.classList.toggle("lab-selected", scene.frame === index);
      el.classList.toggle("lab-pinned", pinnedFrame(frame));
      el.dataset["tourArea"] = frame.title || "Frame";
      place(el, x, y);
      el.style.width = `${width}px`;
      el.style.height = `${height}px`;
      el.style.setProperty("--lab-tone", toneColor(frame.color || "util"));
      const title = el.firstElementChild as HTMLElement;
      title.textContent = frame.title;
      if (pinnedFrame(frame)) title.append(element("span", "lab-pin", "📌"));
      const font = frameFont(frame);
      title.style.fontSize = `${font}px`;
      title.style.height = title.style.lineHeight = `${frameHead(font)}px`;
    });
  }

  function path(className: string, d: string): SVGPathElement {
    const made = document.createElementNS(SVG, "path");
    made.setAttribute("class", className);
    made.setAttribute("d", d);
    return made;
  }

  function drawWires(scene: Scene): void {
    const byId = new Map(scene.graph.nodes.map((n) => [n.id, n]));
    const made: SVGElement[] = [];
    const lit: SVGElement[] = [];
    const ends = new Set<number>();
    for (const link of scene.graph.links) {
      const [id, from, fromSlot, to, toSlot, type] = link;
      const source = byId.get(from);
      const target = byId.get(to);
      if (!source || !target) continue;
      const a = portPosition(source, "output", fromSlot);
      const b = portPosition(target, "input", toSlot);
      const group = document.createElementNS(SVG, "g");
      group.setAttribute("class", "lab-wire");
      group.dataset["link"] = String(id);
      if (type === "wrt") group.classList.add("lab-wire-wrt");
      if (scene.status.cyclicLinks.has(id)) group.classList.add("lab-wire-cyclic");
      if (link === held) group.classList.add("lab-wire-held");
      const selected = scene.selection.has(from) || scene.selection.has(to);
      if (selected) {
        group.classList.add("lab-wire-lit");
        ends.add(from).add(to);
      }
      const middle = document.createElementNS(SVG, "circle");
      const [x, y] = wirePoint(a, b, 0.5);
      middle.setAttribute("class", "lab-wire-middle");
      middle.setAttribute("cx", String(x));
      middle.setAttribute("cy", String(y));
      middle.setAttribute("r", "5");
      const d = wirePath(a, b);
      group.append(path("lab-wire-edge", d), path("lab-wire-line", d), middle);
      (selected ? lit : made).push(group);
    }
    wires.replaceChildren(...made);
    lifted.replaceChildren(...lit);
    // other nodes go under the lit wires, and the nodes those wires join stay over them, so ports are not crossed
    const top = scene.graph.nodes.length + 1;
    lifted.style.zIndex = String(top);
    for (const id of ends) {
      const el = drawn.get(id)?.el;
      if (el) el.style.zIndex = String(top + Number(el.style.zIndex));
    }
  }

  function drawPlots(): void {
    const ratio = (window.devicePixelRatio || 1) * Math.max(1, last?.view.scale ?? 1);
    for (const [id, view] of drawn) {
      const plot = view.plot;
      const width = Number.parseFloat(plot?.style.width ?? "0");
      const height = Number.parseFloat(plot?.style.height ?? "0");
      const context = plot?.getContext("2d");
      if (!plot || !context || !width || !height) continue;
      plot.width = Math.round(width * ratio);
      plot.height = Math.round(height * ratio);
      context.setTransform(ratio, 0, 0, ratio, 0, 0);
      handlers.drawPlot(id, context, { x: 0, y: 0, width, height });
    }
  }

  return {
    root,

    render(scene: Scene): void {
      last = scene;
      pan(scene.view);
      drawFrames(scene);
      drawNodes(scene);
      drawWires(scene);
      drawPlots();
      drawMap(scene.view);
      hint.hidden = scene.graph.nodes.length > 0;
    },

    // panning and zooming move the whole layer, so only the minimap is drawn again
    setView(view: View): void {
      if (last) last = { ...last, view };
      pan(view);
      drawMap(view);
    },
    // for when the canvas changes size
    redrawMap: () => last && drawMap(last.view),
    map,
    drawPlots,

    // the height a note's words take, once they are on the page
    bodyHeight: (id: number): number | undefined => bodies.get(id),

    nodeElement: (id: number): HTMLElement | null => drawn.get(id)?.el ?? null,

    // the wire following the pointer while one is being made. `free` is the end that follows
    dragWire(from: Point | null, to: Point | null, aim: Aim = "free", free: Point | null = null): void {
      if (!from || !to) {
        overlay.replaceChildren();
        return;
      }
      const wire = path("lab-wire-line lab-wire-new", wirePath(from, to));
      wire.classList.toggle("lab-wire-snapped", aim === "snap");
      const made: SVGElement[] = [wire];
      if (aim === "add" && free) {
        const plus = document.createElementNS(SVG, "g");
        plus.setAttribute("class", "lab-wire-plus");
        plus.setAttribute("transform", `translate(${free[0]} ${free[1]})`);
        const ring = document.createElementNS(SVG, "circle");
        ring.setAttribute("r", "10");
        plus.append(ring, path("", "M-5 0h10M0-5v10"));
        made.push(plus);
      }
      overlay.replaceChildren(...made);
    },

    // points a node out on the canvas and the minimap, without going to it
    markFound(id: number | null): void {
      if (id === found) return;
      root.querySelector(".lab-found")?.classList.remove("lab-found");
      found = id;
      if (id !== null) drawn.get(id)?.el.classList.add("lab-found");
      if (last) drawMap(last.view);
    },

    // lights the slot the wire being made would join, and its node
    markPort(end: { node: number; side: "input" | "output"; slot: number } | null): void {
      for (const lit of root.querySelectorAll(".lab-drop, .lab-drop-node")) lit.classList.remove("lab-drop", "lab-drop-node");
      const el = end && drawn.get(end.node)?.el;
      if (!el) return;
      el.classList.add("lab-drop-node");
      el.querySelector(`.lab-port[data-side="${end.side}"][data-slot="${end.slot}"]`)?.classList.add("lab-drop");
    },

    holdWire(link: LabLinkJson | null): void {
      held = link;
      root.querySelector(".lab-wire-held")?.classList.remove("lab-wire-held");
      if (link) root.querySelector(`.lab-wire[data-link="${link[0]}"]`)?.classList.add("lab-wire-held");
    },

    // the wire a dragged node would be spliced into
    markDrop(link: number | null): void {
      root.querySelector(".lab-wire-drop")?.classList.remove("lab-wire-drop");
      if (link !== null) root.querySelector(`[data-link="${link}"]`)?.classList.add("lab-wire-drop");
    },

    // the box being dragged over the canvas to select, in the root's pixels
    selectBox(box: Box | null): void {
      select.hidden = !box;
      if (!box) return;
      place(select, box.x, box.y);
      select.style.width = `${box.width}px`;
      select.style.height = `${box.height}px`;
    },

    destroy(): void {
      noteSizes.disconnect();
      drawn.clear();
      root.replaceChildren();
    },
  };
}

export type LabView = ReturnType<typeof createView>;
