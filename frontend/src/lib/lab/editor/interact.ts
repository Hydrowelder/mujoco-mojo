// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// what the pointer, the wheel and the keys do on the canvas. every change goes through editor.ts

import { isGroup } from "../canvas/group";
import type { PeekSpot } from "../nodes/peek";
import { kindOf, textOf } from "./catalog";
import type { LabEditor } from "./editor";
import {
  boxBetween,
  FRAME_MIN_HEIGHT,
  FRAME_MIN_WIDTH,
  frameFont,
  inside,
  nodeBox,
  overlaps,
  portPosition,
  type Point,
} from "./geometry";
import { icon, type IconName } from "./icons";
import { findLink, findNode, framesOf, type LabLinkJson, type LabNodeJson, type Slot } from "./graph";
import { colorPanel } from "./color-panel";
import { fontPanel } from "./font-panel";
import type { MenuEntry, MenuPlace } from "./menu";
import { panBy, toGraph, toScreen, zoomAt } from "./viewport";

// how far the pointer goes before a press is a drag
const SLOP = 3;
// how near a port a wire may be let go to join it, on screen
const PORT_REACH = 14;
const HOVER_WAIT_MS = 250;
const LONG_PRESS_MS = 500;
const SCRUB_PIXELS = 4;
// a node's controls, which work as themselves when pressed
const CONTROLS = "input, textarea, a, .col-handle, .lab-choice, .lab-action, .lab-pick, .lab-toggle, .lab-fold, .lab-help";
// LiteGraph's number for each shape, with its outline and title bar as drawn in the menu
const SHAPES: [string, number, string][] = [
  ["Box", 1, "M2 2h20v14H2z"],
  ["Round", 2, "M7 2h10a5 5 0 0 1 5 5v4a5 5 0 0 1-5 5H7a5 5 0 0 1-5-5V7a5 5 0 0 1 5-5z"],
  ["Card", 4, "M8 2h14v8a6 6 0 0 1-6 6H2V8a6 6 0 0 1 6-6z"],
];
const ROUND = 2;

// a key combination as this machine writes it
const combo = (other: string, mac: string): string =>
  /Mac|iPhone|iPod|iPad/.test(navigator.platform) ? mac : other;

const ALIGNS: ["left" | "right" | "top" | "bottom", IconName][] = [
  ["left", "alignLeft"],
  ["right", "alignRight"],
  ["top", "alignTop"],
  ["bottom", "alignBottom"],
];

function shapeIcon(outline: string): () => SVGElement {
  return () => {
    const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
    svg.setAttribute("class", "lab-menu-icon");
    svg.setAttribute("viewBox", "0 0 24 18");
    const path = document.createElementNS("http://www.w3.org/2000/svg", "path");
    path.setAttribute("d", `${outline}M2 7h20`);
    svg.append(path);
    return svg;
  };
}

// the color a node or frame has now, as a dot
function colorIcon(color: string): () => HTMLElement {
  return () => {
    const dot = document.createElement("span");
    dot.className = "lab-menu-dot";
    dot.style.background = color;
    return dot;
  };
}

export interface PageHooks {
  // asks for a line of text, or null when it is called off
  prompt(title: string, message: string, value: string): Promise<string | null>;
  extract(ids: number[]): void;
  // draws what is on the hovered wire over the canvas, called each frame while one is
  drawPeek(context: CanvasRenderingContext2D, spot: PeekSpot): void;
}

interface End {
  node: number;
  side: "input" | "output";
  slot: number;
}

// the canvas before a gesture that changes it, which Escape goes back to
type Mark = ReturnType<LabEditor["mark"]>;

type Drag =
  // `background` is a press on empty canvas, which is a click when it goes nowhere
  | { kind: "pan"; last: Point; background: boolean }
  | { kind: "box"; from: Point; add: boolean }
  | {
      kind: "nodes";
      before: Mark;
      from: Point;
      last: Point;
      primary: number;
      // where the primary node would be without snapping, and where it was last put
      raw: Point;
      applied: Point;
      moved: boolean;
      pull: boolean;
      copy: boolean;
    }
  | { kind: "frame"; before: Mark; index: number; last: Point; raw: Point; applied: Point; held: number[] }
  | {
      kind: "resize";
      before: Mark;
      node: number | null;
      frame: number | null;
      from: Point;
      // the x, y, width and height it had, and which of its edges are being dragged, as compass letters
      box: [number, number, number, number];
      edges: string;
      moved: boolean;
    }
  // `taken` says the wire was picked up off an input, which is done once the pointer moves
  | { kind: "wire"; before: Mark; end: End; from: Point; moved: boolean; taken: boolean }
  | { kind: "scrub"; before: Mark; node: number; setting: string; from: Point; start: number; step: number }
  | { kind: "pinch"; middle: Point; spread: number };

export function bindEditor(editor: LabEditor, page: PageHooks) {
  const root = editor.view.root;
  const menu = editor.menu;
  const controller = new AbortController();
  const { signal } = controller;
  const pointers = new Map<number, Point>();
  let drag: Drag | null = null;
  // where the pointer went down, to tell a click from a drag
  let down: Point = [0, 0];
  // a port that was clicked, waiting for the one to wire it to. `off` is the wire that was lifted to make it wait,
  // which stays in the graph until this one is put down
  let armed: (End & { off?: LabLinkJson }) | null = null;
  let pointer: Point | null = null;
  let space = false;
  let hover: ReturnType<typeof setTimeout> | null = null;
  let hovered: number | null = null;
  let press: ReturnType<typeof setTimeout> | null = null;
  // the wire dot under the pointer, for the peek (lib/lab/nodes/peek.ts)
  let dot: { wire: PeekSpot["wire"]; at: Point } | null = null;
  const peek = document.createElement("canvas");
  peek.className = "lab-peek";
  root.append(peek);
  let peeking = 0;

  // redrawn each frame while a dot is under the pointer, for the wait and the spinner
  function drawPeek(): void {
    cancelAnimationFrame(peeking);
    peeking = 0;
    const context = peek.getContext("2d");
    const width = root.clientWidth;
    const height = root.clientHeight;
    peek.width = width;
    peek.height = height;
    if (!context || !dot || !pointer) return;
    page.drawPeek(context, {
      wire: dot.wire,
      dot: dot.at,
      pointer: toGraph(editor.transform(), pointer),
      at: toScreen(editor.transform(), dot.at),
      room: { width, height },
    });
    peeking = requestAnimationFrame(drawPeek);
  }

  // follows the pointer onto and off a wire's middle dot
  function watchDot(over: Element): void {
    const middle = drag ? null : over.closest(".lab-wire-middle");
    const link = middle ? findLink(editor.graph(), dataOf(over, "[data-link]", "link")) : undefined;
    const next = link && {
      wire: { origin: link[1], slot: link[2] },
      at: [Number(middle!.getAttribute("cx")), Number(middle!.getAttribute("cy"))] as Point,
    };
    const changed = next?.wire.origin !== dot?.wire.origin || next?.wire.slot !== dot?.wire.slot;
    dot = next ?? null;
    if (changed) drawPeek();
  }

  const local = (event: { clientX: number; clientY: number }): Point => {
    const box = root.getBoundingClientRect();
    return [event.clientX - box.left, event.clientY - box.top];
  };
  const graphPoint = (event: { clientX: number; clientY: number }): Point =>
    toGraph(editor.transform(), local(event));

  const dataOf = (target: Element, selector: string, key: string): number | null => {
    const found = target.closest<HTMLElement>(selector)?.dataset[key];
    return found === undefined ? null : Number(found);
  };
  const nodeAt = (target: Element): LabNodeJson | undefined => {
    const id = dataOf(target, "[data-node]", "node");
    return id === null ? undefined : findNode(editor.graph(), id);
  };
  const endAt = (target: Element): End | null => {
    const port = target.closest<HTMLElement>("[data-side]");
    const node = nodeAt(target);
    if (!port || !node) return null;
    return { node: node.id, side: port.dataset["side"] as End["side"], slot: Number(port.dataset["slot"]) };
  };

  const positionOf = (end: End): Point => portPosition(findNode(editor.graph(), end.node)!, end.side, end.slot);

  // the node a point of the graph is on, the one drawn last first
  const under = (point: Point): LabNodeJson | undefined =>
    [...editor.graph().nodes].reverse().find((node) => inside(point, nodeBox(node)));

  // the slot a wire from `end` lands on at a point: a port near it, else the node's first free one
  function target(end: End, point: Point): End | null {
    const side = end.side === "output" ? "input" : "output";
    const reach = PORT_REACH / editor.transform().scale;
    for (const node of editor.graph().nodes) {
      const slots = (side === "input" ? node.inputs : node.outputs) ?? [];
      for (let slot = 0; slot < slots.length; slot++) {
        const [x, y] = portPosition(node, side, slot);
        if (node.id !== end.node && Math.hypot(point[0] - x, point[1] - y) <= reach) return { node: node.id, side, slot };
      }
    }
    const node = under(point);
    if (!node || node.id === end.node) return null;
    if (side === "output") return node.outputs?.length ? { node: node.id, side, slot: 0 } : null;
    const inputs = node.inputs ?? [];
    // an Inspector is deliberately the exception to taking the first free input: its first one, `x`, is what the
    // signals are plotted against, so a signal dropped on it goes to a signal input and `x` is wired at its own port
    const first = kindOf(node.type) === "inspector" ? 1 : 0;
    // the input a lifted wire is still in counts as free, so putting it back on its node changes nothing
    const free = inputs.findIndex((input, i) => i >= first && (input.link == null || input.link === armed?.off?.[0]));
    const slot = free >= 0 ? free : first;
    return inputs[slot] ? { node: node.id, side, slot } : null;
  }

  function join(a: End, b: End, off?: Slot): void {
    if (a.side === b.side) return;
    const [from, to] = a.side === "output" ? [a, b] : [b, a];
    editor.connect({ node: from.node, slot: from.slot }, { node: to.node, slot: to.slot }, off);
  }

  // the input a lifted wire is still in, unless the graph has changed under it
  function liftedFrom(wire: LabLinkJson | undefined): Slot | undefined {
    return wire && findLink(editor.graph(), wire[0]) === wire ? { node: wire[3], slot: wire[4] } : undefined;
  }

  // joins the waiting wire to `end`, taking it off where it was lifted from unless that is where it went back
  function putDown(end: End): void {
    const off = liftedFrom(armed!.off);
    if (!(off && end.node === off.node && end.slot === off.slot)) join(armed!, end, off);
    arm(null);
  }

  // gives up a waiting wire on empty canvas, which takes a lifted one off
  function letGo(): void {
    const off = liftedFrom(armed?.off);
    if (off) editor.disconnect(off.node, off.slot);
    arm(null);
  }

  // a click on a port waits for a second one. on a wired input it lifts that wire, as dragging from it would
  function pickUp(end: End, at: Point): void {
    const id = end.side === "input" ? findNode(editor.graph(), end.node)?.inputs?.[end.slot]?.link : null;
    const wire = findLink(editor.graph(), id);
    if (!wire) {
      arm(end);
      return;
    }
    arm({ node: wire[1], side: "output", slot: wire[2], off: wire });
    aim(armed!, at, false);
  }

  // a click on a node while a wire waits joins the slot the preview shows. not for a drag of the node, a click that
  // picks several nodes, or one on a control
  function joinNode(event: MouseEvent, over: Element): void {
    const at = local(event);
    if (!armed || event.shiftKey || event.ctrlKey || event.metaKey) return;
    if (Math.hypot(at[0] - down[0], at[1] - down[1]) > SLOP || over.closest(`${CONTROLS}, [data-scrub], [data-resize]`)) return;
    const landed = target(armed, toGraph(editor.transform(), at));
    if (landed) putDown(landed);
  }

  const editNote = (id: number) => document.dispatchEvent(new CustomEvent("mojo:lab-note", { detail: { id } }));

  // opens the Add Node picker for a place, wiring what it adds to `link`
  function pickNode(point: Point, link: { from?: Slot; to?: Slot } = {}): void {
    document.dispatchEvent(new CustomEvent("mojo:lab-add-node", { detail: { pos: point, ...link } }));
  }

  // draws the wire being made to a point of the graph, joined to the slot it would land on there
  function aim(end: End, point: Point, shift: boolean): void {
    const landed = target(end, point);
    const free = landed ? positionOf(landed) : point;
    const [from, to] = end.side === "output" ? [positionOf(end), free] : [free, positionOf(end)];
    editor.view.dragWire(from, to, landed ? "snap" : shift ? "add" : "free", free);
    editor.view.markPort(landed);
  }

  function dropAim(): void {
    editor.view.dragWire(null, null);
    editor.view.markPort(null);
  }

  const arm = (end: typeof armed) => {
    armed = end;
    editor.view.holdWire(end?.off ?? null);
    for (const port of root.querySelectorAll(".lab-armed")) port.classList.remove("lab-armed");
    if (!end) {
      dropAim();
      return;
    }
    editor.view
      .nodeElement(end.node)
      ?.querySelector(`.lab-port[data-side="${end.side}"][data-slot="${end.slot}"]`)
      ?.classList.add("lab-armed");
  };

  // ── menus ──────────────────────────────────────────────────────────────────

  function rename(node: LabNodeJson): void {
    void page.prompt("Rename node", "Title:", textOf(node.title)).then((title) => {
      if (title !== null) editor.setTitle(node.id, title);
    });
  }

  function renameFrame(index: number): void {
    const held = framesOf(editor.graph())[index]!;
    void page.prompt("Rename frame", "Title:", held.title).then((title) => {
      if (title !== null) editor.setFrame(index, { title });
    });
  }

  function renameSlot(end: End): void {
    const node = findNode(editor.graph(), end.node);
    const held = (end.side === "input" ? node?.inputs : node?.outputs)?.[end.slot];
    if (!held) return;
    void page.prompt("Rename slot", "Label:", held.label ?? held.name).then((label) => {
      if (label !== null) editor.renameSlot(end.node, end.side, end.slot, label);
    });
  }

  // a picker in place of a menu. what shows as it closes is kept as one step, and Escape puts back what was there
  function showPanel(at: MenuPlace, content: HTMLElement): void {
    const before = editor.mark();
    menu.panel(at, content, (cancelled) => {
      if (cancelled) editor.revert(before);
      else editor.commit();
    });
  }

  const pickColor = (at: MenuPlace, current: string, preview: (color: string | null) => void, shown: () => string) =>
    showPanel(at, colorPanel(current, preview, shown));
  // the color a drawn node or frame is in
  const toneOf = (selector: string): string =>
    root.querySelector<HTMLElement>(selector)?.style.getPropertyValue("--lab-tone") ?? "";

  function nodeMenu(node: LabNodeJson, at: MenuPlace): MenuEntry[] {
    if (!editor.selection.has(node.id)) editor.select([node.id]);
    const many = editor.selection.size > 1;
    const color = textOf(node.flags?.["color"]);
    const tone = editor.view.nodeElement(node.id)?.style.getPropertyValue("--lab-tone") ?? "";
    const folded = !!node.flags?.["collapsed"];
    const pinned = !!node.flags?.["pinned"];
    return [
      editor.canBypass(node) && {
        label: node.flags?.["bypass"] ? "Stop bypassing" : "Bypass",
        icon: icon("bypass"),
        keys: combo("Ctrl+/", "⌘/"),
        run: () => editor.bypass(),
      },
      { label: "Rename…", icon: icon("rename"), run: () => rename(node) },
      { label: folded ? "Expand" : "Collapse", icon: icon(folded ? "expand" : "collapse"), run: () => editor.collapse() },
      { label: pinned ? "Unpin" : "Pin", icon: icon(pinned ? "unpin" : "pin"), run: () => editor.pin() },
      { label: "Reset size", icon: icon("resize"), run: () => editor.resetSize() },
      {
        label: "Color…",
        icon: colorIcon(tone),
        run: () => {
          const ids = new Set(editor.selection);
          pickColor(at, color, (next) => editor.paint(ids, next), () => toneOf(`[data-node="${node.id}"]`));
        },
      },
      {
        label: "Shape",
        icon: icon("shape"),
        items: SHAPES.map(([label, shape, outline]) => ({
          label,
          icon: shapeIcon(outline),
          active: (node.shape ?? ROUND) === shape,
          run: () => editor.setShape(shape),
        })),
      },
      many && {
        label: "Align",
        icon: icon("alignLeft"),
        items: ALIGNS.map(([side, drawing]) => ({
          label: side,
          icon: icon(drawing),
          run: () => editor.align(side),
        })),
      },
      null,
      isGroup(node)
        ? { label: "Ungroup", icon: icon("ungroup"), keys: combo("Ctrl+Shift+G", "⌘⇧G"), run: () => editor.ungroup(node.id) }
        : { label: "Group", icon: icon("group"), keys: combo("Ctrl+G", "⌘G"), run: () => editor.group() },
      many && {
        label: "Extract selection as new Lab…",
        icon: icon("extract"),
        run: () => page.extract([...editor.selection]),
      },
      kindOf(node.type) === "note" && { label: "Edit text…", icon: icon("edit"), run: () => editNote(node.id) },
      null,
      { label: "Copy", icon: icon("copy"), keys: combo("Ctrl+C", "⌘C"), run: () => editor.copySelection() },
      { label: "Clone", icon: icon("clone"), keys: combo("Alt+drag", "⌥ drag"), run: () => editor.clone() },
      { label: "Remove", icon: icon("remove"), keys: combo("Del", "⌫"), run: () => editor.removeSelection() },
    ];
  }

  function wireMenu(linkId: number, point: Point): MenuEntry[] {
    const link = findLink(editor.graph(), linkId);
    if (!link) return [];
    const [, from, fromSlot, to, toSlot] = link;
    return [
      {
        label: "Add Node",
        icon: icon("add"),
        run: () => pickNode(point, { from: { node: from, slot: fromSlot }, to: { node: to, slot: toSlot } }),
      },
      { label: "Delete", icon: icon("remove"), run: () => editor.disconnect(to, toSlot) },
    ];
  }

  function frameMenu(index: number, at: MenuPlace): MenuEntry[] {
    editor.selectFrame(index);
    const color = framesOf(editor.graph())[index]?.color ?? "util";
    const pinned = !!framesOf(editor.graph())[index]?.flags?.["pinned"];
    return [
      { label: "Rename…", icon: icon("rename"), run: () => renameFrame(index) },
      { label: pinned ? "Unpin" : "Pin", icon: icon(pinned ? "unpin" : "pin"), run: () => editor.pinFrame(index) },
      {
        label: "Color…",
        icon: colorIcon(color.startsWith("#") ? color : `var(--color-node-${color})`),
        run: () =>
          pickColor(at, color, (next) => editor.paintFrame(index, next), () => toneOf(`.lab-frame[data-frame="${index}"]`)),
      },
      {
        label: "Font size…",
        icon: icon("font"),
        run: () => {
          const size = frameFont(framesOf(editor.graph())[index]!);
          showPanel(
            at,
            fontPanel(size, (next) => editor.sizeFrameTitle(index, next), () => menu.close()),
          );
        },
      },
      {
        label: "Select nodes inside",
        icon: icon("selectAll"),
        run: () => editor.select(editor.framed(framesOf(editor.graph())[index]!)),
      },
      { label: "Remove frame", icon: icon("remove"), keys: combo("Del", "⌫"), run: () => editor.removeFrame(index) },
    ];
  }

  function canvasMenu(point: Point): MenuEntry[] {
    const map = editor.view.map;
    return [
      { label: "Add Node", icon: icon("add"), run: () => pickNode(point) },
      { label: "Add Frame", icon: icon("frame"), run: () => editor.addFrame(point) },
      { label: "Paste", icon: icon("paste"), keys: combo("Ctrl+V", "⌘V"), run: () => editor.paste(point) },
      null,
      {
        label: "Select all",
        icon: icon("selectAll"),
        keys: combo("Ctrl+A", "⌘A"),
        run: () => editor.select(editor.graph().nodes.map((n) => n.id)),
      },
      { label: "Fit", icon: icon("fit"), keys: combo("Ctrl+Shift+F", "⌘⇧F"), run: () => editor.fitView() },
      { label: "Format", icon: icon("format"), keys: combo("Shift+Alt+F", "⇧⌥F"), run: () => editor.arrange() },
      null,
      {
        label: "Snap to grid",
        icon: icon("grid"),
        active: editor.snapping(),
        run: () => editor.setSnapping(!editor.snapping()),
      },
      { label: "Minimap", icon: icon("map"), active: map.shown(), run: () => map.show(!map.shown()) },
    ];
  }

  function openMenu(event: { clientX: number; clientY: number }, over: Element): void {
    const point = graphPoint(event);
    const at = { x: event.clientX, y: event.clientY };
    const node = nodeAt(over);
    const wire = dataOf(over, "[data-link]", "link");
    const frame = over.closest(".lab-frame-title") ? dataOf(over, "[data-frame]", "frame") : null;
    const end = endAt(over);
    let entries: MenuEntry[];
    if (end) {
      entries = [
        { label: "Rename slot…", icon: icon("rename"), run: () => renameSlot(end) },
        {
          label: "Disconnect",
          icon: icon("disconnect"),
          run: () => {
            if (end.side === "input") editor.disconnect(end.node, end.slot);
            else
              for (const id of [...(findNode(editor.graph(), end.node)?.outputs?.[end.slot]?.links ?? [])]) {
                const link = findLink(editor.graph(), id);
                if (link) editor.disconnect(link[3], link[4]);
              }
          },
        },
      ];
    } else if (node) entries = nodeMenu(node, at);
    else if (wire !== null) entries = wireMenu(wire, point);
    else if (frame !== null) entries = frameMenu(frame, at);
    else entries = canvasMenu(point);
    menu.open(at, entries);
  }

  // ── the pointer ────────────────────────────────────────────────────────────

  function endPress(): void {
    if (press) clearTimeout(press);
    press = null;
  }

  function hideHelp(): void {
    if (hover) clearTimeout(hover);
    hover = null;
    if (hovered !== null) document.dispatchEvent(new CustomEvent("mojo:lab-hover", { detail: null }));
    hovered = null;
  }

  // tells the page when the pointer rests on a node's "?", for its note (lib/lab/canvas/hover.ts)
  function showHelp(event: PointerEvent, over: Element): void {
    const node = over.closest("[data-help]") && !event.buttons ? nodeAt(over) : undefined;
    if (!node) return hideHelp();
    if (node.id === hovered) return;
    hideHelp();
    hovered = node.id;
    hover = setTimeout(() => {
      const { graph, ...properties } = node.properties ?? {};
      const held = graph as { nodes?: LabNodeJson[] } | undefined;
      const spec = editor.catalog.get(node.type);
      document.dispatchEvent(
        new CustomEvent("mojo:lab-hover", {
          detail: {
            type: node.type,
            title: node.title ?? spec?.title,
            desc: spec?.description,
            properties,
            held: held ? (held.nodes ?? []).filter((n) => !/template_(in|out)$/.test(n.type)).length : undefined,
            x: event.clientX,
            y: event.clientY,
          },
        }),
      );
    }, HOVER_WAIT_MS);
  }

  function start(event: PointerEvent): void {
    const over = event.target as Element;
    hideHelp();
    pointers.set(event.pointerId, local(event));
    if (pointers.size === 2) {
      // a second finger turns whatever the first was doing into a pinch
      endPress();
      const [a, b] = [...pointers.values()] as [Point, Point];
      drag = { kind: "pinch", middle: [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2], spread: Math.hypot(a[0] - b[0], a[1] - b[1]) };
      return;
    }
    const scrub = over.closest<HTMLElement>("[data-scrub]");
    if (!scrub && over.closest(CONTROLS)) {
      const node = nodeAt(over);
      if (node && !editor.selection.has(node.id)) editor.select([node.id]);
      return;
    }
    const pressed = nodeAt(over);
    if (pressed) editor.raise(pressed.id);
    if (event.button === 2) return;
    root.focus();
    const at = local(event);
    if (event.pointerType === "touch") {
      press = setTimeout(() => {
        drag = null;
        openMenu(event, over);
      }, LONG_PRESS_MS);
    }
    if (event.button === 1 || space) {
      drag = { kind: "pan", last: at, background: false };
    } else if (scrub) {
      const node = nodeAt(over)!;
      const name = scrub.dataset["scrub"]!;
      const spec = editor.catalog.get(node.type)?.settings.find((s) => s.name === name);
      drag = {
        kind: "scrub",
        before: editor.mark(),
        node: node.id,
        setting: name,
        from: at,
        start: Number(node.properties?.[name] ?? 0),
        step: spec?.step ?? 1,
      };
    } else if (over.closest("[data-resize]")) {
      const node = nodeAt(over);
      const frame = dataOf(over, "[data-frame]", "frame");
      drag = {
        kind: "resize",
        before: editor.mark(),
        node: node?.id ?? null,
        frame,
        from: at,
        box: node ? [...node.pos, ...node.size!] : [...framesOf(editor.graph())[frame!]!.bounding],
        edges: over.closest<HTMLElement>("[data-resize]")!.dataset["resize"] || "se",
        moved: false,
      };
    } else if (over.closest(".lab-port")) {
      drag = { kind: "wire", before: editor.mark(), end: endAt(over)!, from: at, moved: false, taken: false };
    } else if (nodeAt(over)) {
      pressNode(event, nodeAt(over)!, at);
    } else if (over.closest(".lab-frame-title")) {
      const index = dataOf(over, "[data-frame]", "frame")!;
      editor.selectFrame(index);
      const frame = framesOf(editor.graph())[index]!;
      const [x, y] = frame.bounding;
      // with Ctrl or Cmd the frame moves out from under its nodes
      const held = event.ctrlKey || event.metaKey ? [] : editor.framed(frame);
      drag = { kind: "frame", before: editor.mark(), index, last: at, raw: [x, y], applied: [x, y], held };
    } else if (event.ctrlKey || event.metaKey || event.shiftKey) {
      drag = { kind: "box", from: at, add: event.shiftKey };
    } else {
      // a wire is left to its own click, anything else is the background
      if (over.closest(".lab-wire-middle")) return;
      editor.select([]);
      drag = { kind: "pan", last: at, background: true };
    }
    down = at;
  }

  function pressNode(event: PointerEvent, node: LabNodeJson, at: Point): void {
    const add = event.ctrlKey || event.metaKey;
    if (add) {
      if (editor.selection.has(node.id)) editor.selection.delete(node.id);
      else editor.selection.add(node.id);
      editor.select([...editor.selection]);
    } else if (!editor.selection.has(node.id)) {
      editor.select([node.id], event.shiftKey);
    }
    drag = {
      kind: "nodes",
      before: editor.mark(),
      from: at,
      last: at,
      primary: node.id,
      raw: [...node.pos] as Point,
      applied: [...node.pos] as Point,
      moved: false,
      pull: event.shiftKey,
      copy: event.altKey,
    };
  }

  // gives up what is half done, as Escape does: a menu, a drag, or a wire waiting for its second click. false when
  // there was nothing, and the key is for the page
  function cancel(): boolean {
    if (menu.close(true)) return true;
    const done = drag;
    if (done && done.kind !== "pinch") {
      drag = null;
      endPress();
      editor.view.selectBox(null);
      editor.view.markDrop(null);
      if ("before" in done) editor.revert(done.before);
      arm(null);
      dropAim();
      return true;
    }
    if (!armed) return false;
    arm(null);
    return true;
  }

  // how far to move what is being dragged, so that it lands on the grid while snapping is on. the drag keeps where
  // it would be without, or steps smaller than the grid's would be lost
  function travel(held: { last: Point; raw: Point; applied: Point }, at: Point): Point {
    const { scale } = editor.transform();
    held.raw = [held.raw[0] + (at[0] - held.last[0]) / scale, held.raw[1] + (at[1] - held.last[1]) / scale];
    held.last = at;
    const next: Point = [editor.snapped(held.raw[0]), editor.snapped(held.raw[1])];
    const by: Point = [next[0] - held.applied[0], next[1] - held.applied[1]];
    held.applied = next;
    return by;
  }

  function move(event: PointerEvent): void {
    const at = local(event);
    pointer = at;
    if (pointers.has(event.pointerId)) pointers.set(event.pointerId, at);
    const view = editor.transform();
    const over = event.target as Element;
    watchDot(over);
    if (armed && !findNode(editor.graph(), armed.node)) arm(null);
    if (!drag) {
      showHelp(event, over);
      if (armed) aim(armed, toGraph(view, at), false);
      return;
    }
    const far = Math.hypot(at[0] - down[0], at[1] - down[1]) > SLOP;
    if (far) {
      endPress();
      // held only once it is a drag, so that a click still lands on what was pressed
      root.setPointerCapture?.(event.pointerId);
    }

    if (drag.kind === "pinch") {
      if (pointers.size < 2) return;
      const [a, b] = [...pointers.values()] as [Point, Point];
      const center: Point = [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2];
      const spread = Math.hypot(a[0] - b[0], a[1] - b[1]);
      const moved = panBy(view, center[0] - drag.middle[0], center[1] - drag.middle[1]);
      editor.setTransform(zoomAt(moved, center, spread / (drag.spread || spread)));
      drag = { kind: "pinch", middle: center, spread };
      return;
    }

    if (drag.kind === "pan") {
      editor.setTransform(panBy(view, at[0] - drag.last[0], at[1] - drag.last[1]));
      drag.last = at;
      // a wire waiting for its second click stays under the pointer while the canvas moves
      if (armed) aim(armed, toGraph(editor.transform(), at), false);
    } else if (drag.kind === "box") {
      const box = boxBetween(drag.from, at);
      editor.view.selectBox(box);
    } else if (drag.kind === "nodes") {
      if (!drag.moved) {
        if (!far) return;
        drag.moved = true;
        if (drag.copy) {
          // copies come in the graph's order, so the one of the node that was pressed is found by its place
          const pressed = drag.primary;
          const index = editor
            .graph()
            .nodes.filter((n) => editor.selection.has(n.id))
            .findIndex((n) => n.id === pressed);
          editor.duplicate();
          drag.primary = [...editor.selection][index]!;
        } else if (drag.pull) {
          // Shift takes the node out of its wires as it starts to move, and only that node moves
          editor.select([drag.primary]);
          editor.pull(drag.primary);
        }
      }
      const [dx, dy] = travel(drag, at);
      editor.moveNodes(editor.selection, dx, dy);
      editor.view.markDrop(editor.wireBelow(drag.primary)?.id ?? null);
    } else if (drag.kind === "frame") {
      const [dx, dy] = travel(drag, at);
      editor.moveFrame(drag.index, dx, dy, drag.held);
    } else if (drag.kind === "resize") {
      // the jitter of a double click is not a resize
      if (!drag.moved && !far) return;
      drag.moved = true;
      const [dx, dy] = [(at[0] - drag.from[0]) / view.scale, (at[1] - drag.from[1]) / view.scale];
      const [x, y, width, height] = drag.box;
      // the edges being dragged are what land on the grid
      const edge = (side: string, value: number, by: number) =>
        drag!.kind === "resize" && drag!.edges.includes(side) ? editor.snapped(value + by) : value;
      let left = edge("w", x, dx);
      let top = edge("n", y, dy);
      let right = edge("e", x + width, dx);
      let bottom = edge("s", y + height, dy);
      if (drag.node !== null) editor.resizeNode(drag.node, right - left, bottom - top);
      else {
        // too small stops at the edge being dragged, so the one across from it stays put
        if (drag.edges.includes("w")) left = Math.min(left, right - FRAME_MIN_WIDTH);
        if (drag.edges.includes("n")) top = Math.min(top, bottom - FRAME_MIN_HEIGHT);
        right = Math.max(right, left + FRAME_MIN_WIDTH);
        bottom = Math.max(bottom, top + FRAME_MIN_HEIGHT);
        editor.resizeFrame(drag.frame!, [left, top, right - left, bottom - top]);
      }
    } else if (drag.kind === "wire") {
      if (!drag.moved && !far) return;
      if (!drag.moved) {
        drag.moved = true;
        const { node, side, slot } = drag.end;
        // a wired input gives up its wire, to be taken somewhere else from the output it came from
        const link = side === "input" ? findLink(editor.graph(), findNode(editor.graph(), node)?.inputs?.[slot]?.link) : undefined;
        if (link) {
          editor.unplug(node, slot);
          drag.end = { node: link[1], side: "output", slot: link[2] };
          drag.taken = true;
        }
      }
      aim(drag.end, toGraph(view, at), event.shiftKey);
    } else if (drag.kind === "scrub") {
      const steps = Math.round((at[0] - drag.from[0]) / SCRUB_PIXELS);
      editor.preview(drag.node, drag.setting, Number((drag.start + steps * drag.step).toPrecision(12)));
    }
  }

  function finish(event: PointerEvent): void {
    endPress();
    pointers.delete(event.pointerId);
    const done = drag;
    if (done?.kind === "pinch") {
      if (!pointers.size) drag = null;
      return;
    }
    drag = null;
    if (!done) return;
    const at = local(event);
    const point = toGraph(editor.transform(), at);

    if (done.kind === "box") {
      editor.view.selectBox(null);
      const a = toGraph(editor.transform(), done.from);
      const area = boxBetween(a, point);
      editor.select(
        editor.graph().nodes.filter((n) => overlaps(nodeBox(n), area)).map((n) => n.id),
        done.add,
      );
    } else if (done.kind === "nodes") {
      editor.view.markDrop(null);
      if (done.moved) editor.drop(done.primary);
      // a click on one of several selected picks it alone
      else if (!event.ctrlKey && !event.metaKey && !event.shiftKey) editor.select([done.primary]);
    } else if (done.kind === "frame" || done.kind === "resize" || done.kind === "scrub") {
      editor.commit();
    } else if (done.kind === "pan") {
      // a click on empty canvas lets a waiting wire go, and a pan does not
      if (done.background && Math.hypot(at[0] - down[0], at[1] - down[1]) <= SLOP) letGo();
    } else if (done.kind === "wire") {
      // a press that did not move is a click, which is handled as one below
      if (!done.moved) return;
      dropAim();
      arm(null);
      const landed = target(done.end, point);
      if (landed) join(done.end, landed);
      else if (event.shiftKey) {
        const slot = { node: done.end.node, slot: done.end.slot };
        pickNode(point, done.end.side === "output" ? { from: slot } : { to: slot });
      }
      // a wire taken off and let go anywhere else is a change of its own
      if (done.taken) editor.commit();
    }
  }

  // the tour asks for a control to be brought into view, which here means panning to it
  root.addEventListener(
    "mojo:tour-reveal",
    (event) => {
      const over = event.target as Element;
      if (over === root) return;
      event.preventDefault();
      const room = root.getBoundingClientRect();
      const box = over.getBoundingClientRect();
      const seen =
        box.left >= room.left && box.right <= room.right && box.top >= room.top && box.bottom <= room.bottom;
      if (seen) return;
      editor.setTransform(
        panBy(
          editor.transform(),
          room.left + room.width / 2 - (box.left + box.width / 2),
          room.top + room.height / 2 - (box.top + box.height / 2),
        ),
      );
    },
    { signal },
  );
  root.addEventListener("pointerdown", start, { signal });
  root.addEventListener("pointermove", move, { signal });
  root.addEventListener("pointerup", finish, { signal });
  root.addEventListener("pointercancel", finish, { signal });
  root.addEventListener(
    "pointerleave",
    () => {
      pointer = null;
      dot = null;
      drawPeek();
      hideHelp();
    },
    { signal },
  );

  root.addEventListener(
    "click",
    (event) => {
      const over = event.target as Element;
      const node = nodeAt(over);
      if (node && over.closest("[data-fold]")) editor.collapse([node.id]);
      // two clicks make a wire too. this waits for the click, since wiring redraws the port and a port that is
      // replaced while pressed is never clicked, which the tour waits for
      const end = over.closest(".lab-port") ? endAt(over) : null;
      if (end && armed && armed.side !== end.side) putDown(end);
      else if (end) pickUp(end, graphPoint(event));
      else if (armed && node) joinNode(event, over);
      const wire = over.closest(".lab-wire-middle") ? dataOf(over, "[data-link]", "link") : null;
      if (wire !== null) menu.open({ x: event.clientX, y: event.clientY }, wireMenu(wire, graphPoint(event)));
    },
    { signal },
  );

  root.addEventListener(
    "dblclick",
    (event) => {
      const over = event.target as Element;
      // a double click on a note table's column edge fits the column (lib/shared/widgets/table-columns.ts)
      if (over.closest("input, select, textarea, button, a, .col-handle")) return;
      const node = nodeAt(over);
      const end = endAt(over);
      const frame = over.closest(".lab-frame-title") ? dataOf(over, "[data-frame]", "frame") : null;
      // a node's handle fits it to what it holds
      if (over.closest("[data-resize]")) {
        if (node) editor.resetSize([node.id]);
      } else if (end) renameSlot(end);
      else if (frame !== null) renameFrame(frame);
      else if (node && kindOf(node.type) === "note") editNote(node.id);
      else if (node && over.closest(".lab-title")) rename(node);
      else if (!node && !over.closest("[data-link]")) pickNode(graphPoint(event));
    },
    { signal },
  );

  root.addEventListener(
    "contextmenu",
    (event) => {
      const over = event.target as Element;
      // a box keeps the browser's own menu, to paste into it
      if (over.closest("input, textarea")) return;
      event.preventDefault();
      endPress();
      drag = null;
      openMenu(event, over);
    },
    { signal },
  );

  root.addEventListener(
    "wheel",
    (event) => {
      event.preventDefault();
      hideHelp();
      editor.setTransform(zoomAt(editor.transform(), local(event), Math.exp(-event.deltaY * 0.0015)));
      editor.view.drawPlots();
      if (armed) aim(armed, graphPoint(event), false);
    },
    { signal, passive: false },
  );

  root.addEventListener(
    "keydown",
    (event) => {
      hideHelp();
      if ((event.target as Element).closest("input, select, textarea")) return;
      const command = event.ctrlKey || event.metaKey;
      const key = event.key.toLowerCase();
      if (event.key === " ") space = true;
      else if (event.key === "Delete" || event.key === "Backspace") editor.removeSelection();
      else if (command && key === "a") editor.select(editor.graph().nodes.map((n) => n.id));
      else if (command && key === "c" && !event.shiftKey) editor.copySelection();
      // with Shift the copies stay wired to what the originals read
      else if (command && key === "v") editor.paste(pointer && toGraph(editor.transform(), pointer), event.shiftKey);
      // on the trial viewer the page has already asked for this, through mojoLabCancel
      else if (!(event.key === "Escape" && cancel())) return;
      // handled here, so the page does not act on it as well
      event.preventDefault();
      event.stopPropagation();
    },
    { signal },
  );
  window.addEventListener("keyup", (event) => event.key === " " && (space = false), { signal });
  // Shift decides what letting go of a wire does, so it shows as soon as it is pressed or let go
  for (const type of ["keydown", "keyup"] as const) {
    window.addEventListener(
      type,
      (event) => {
        if (event.key === "Shift" && drag?.kind === "wire" && drag.moved && pointer) {
          aim(drag.end, toGraph(editor.transform(), pointer), type === "keydown");
        }
      },
      { signal },
    );
  }

  return {
    cancel,
    // opens the picker for where an event happened, or the middle of the canvas
    openPicker(event: { clientX: number; clientY: number } | null, link: { from?: Slot; to?: Slot } = {}): void {
      const point = event ? graphPoint(event) : toGraph(editor.transform(), [root.clientWidth / 2, root.clientHeight / 2]);
      pickNode(point, link);
    },
    destroy(): void {
      controller.abort();
      cancelAnimationFrame(peeking);
      peek.remove();
      endPress();
      hideHelp();
      menu.close();
    },
  };
}

export type LabBindings = ReturnType<typeof bindEditor>;
