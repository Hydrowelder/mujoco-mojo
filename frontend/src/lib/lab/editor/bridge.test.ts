// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// @vitest-environment happy-dom
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { listControls } from "../../sensai/tour-controls";
import { install, pickerNodes } from "./bridge";
import { LAB_CATALOG } from "../../generated/catalog.generated";
import { framesOf, type LabGraphJson } from "./graph";

const shown = () => true;

const graph = () => window.mojoLabSerialize!() as LabGraphJson;
const root = () => document.querySelector<HTMLElement>(".lab-editor")!;
const nodeEl = (id: number) => root().querySelector<HTMLElement>(`[data-node="${id}"]`)!;
const port = (id: number, side: "input" | "output") =>
  nodeEl(id).querySelector<HTMLElement>(`.lab-port[data-side="${side}"][data-slot="0"]`)!;

const pointer = (target: Element, type: string, x = 0, y = 0) =>
  target.dispatchEvent(new PointerEvent(type, { bubbles: true, button: 0, clientX: x, clientY: y, pointerId: 1 }));

// what a browser sends for a press and release in place
const click = (target: Element) => {
  pointer(target, "pointerdown");
  pointer(target, "pointerup");
  pointer(target, "click");
};

const key = (name: string) => root().dispatchEvent(new KeyboardEvent("keydown", { key: name, bubbles: true }));

// a Signal In and a Signal Out, side by side
function add(): [number, number] {
  window.mojoLabAddNode!("Signal/signal_in", {}, { pos: [0, 0] });
  window.mojoLabAddNode!("Signal/signal_out", {}, { pos: [400, 0] });
  const [source, sink] = graph().nodes.map((n) => n.id);
  return [source!, sink!];
}

let baseline: string | null;

beforeEach(() => {
  baseline = null;
  localStorage.clear();
  vi.stubGlobal("Alpine", { store: () => ({ toast: () => {} }) });
  document.body.innerHTML = `
    <div data-toc="Signal Lab">
      <div id="lab-canvas" data-tour="Lab canvas" data-about="where nodes go" tabindex="0"></div>
    </div>`;
  window.mojoLabGetBaseline = () => baseline;
  window.mojoLabSetBaseline = (state) => {
    baseline = state;
  };
  install(LAB_CATALOG);
  window.mojoLabSetActiveHistoryTab!("tab");
  window.mojoLabInit!(document.querySelector("#lab-canvas")!, ["box.x"], null, null);
});

afterEach(() => {
  document.body.innerHTML = "";
  vi.unstubAllGlobals();
});

describe("mounting", () => {
  it("draws into the template's canvas element, which keeps its names for the tour", () => {
    expect(root()).toBe(document.getElementById("lab-canvas"));
    expect(root().dataset).toMatchObject({ tour: "Lab canvas", about: "where nodes go" });
  });

  it("offers the picker only the node types that are not legacy", () => {
    expect(pickerNodes(LAB_CATALOG).length).toBe(LAB_CATALOG.filter((s) => s.offered).length);
  });
});

describe("editing", () => {
  it("adds nodes and draws their ports and settings", () => {
    const [source, sink] = add();

    expect(root().querySelectorAll(".lab-node")).toHaveLength(2);
    expect(port(source, "output").dataset["tour"]).toBe("output signal");
    expect(nodeEl(sink).querySelector('[data-setting="label"]')).not.toBeNull();
  });

  it("wires two ports by clicking one and then the other", () => {
    const [source, sink] = add();
    const clicked = vi.fn((event: Event) => (event.target as Element).isConnected);
    document.addEventListener("click", clicked, true);

    click(port(source, "output"));
    click(port(sink, "input"));
    document.removeEventListener("click", clicked, true);

    expect(graph().links).toEqual([[1, source, 0, sink, 0, "series"]]);
    expect(root().querySelectorAll(".lab-wire")).toHaveLength(1);
    // the tour hears each click on a port that is still there
    expect(clicked.mock.results.map((r) => r.value)).toEqual([true, true]);
  });

  it("keeps a frame's element from one draw to the next", () => {
    add();
    const serialized = graph();
    serialized.groups = [{ title: "Inputs", bounding: [0, 0, 200, 200] }];
    window.mojoLabInit!(document.querySelector("#lab-canvas")!, ["box.x"], serialized, null);
    const title = root().querySelector(".lab-frame-title")!;

    pointer(title, "pointerdown");
    pointer(title, "pointerup");

    expect(title.isConnected).toBe(true);
    expect(title.textContent).toBe("Inputs");
  });

  it("deletes the selection, and undo brings it back", () => {
    const [, sink] = add();
    expect(graph().nodes).toHaveLength(2);

    // the node added last is the one selected
    key("Delete");
    expect(graph().nodes.map((n) => n.id)).not.toContain(sink);

    window.mojoLabUndo!();
    expect(graph().nodes.map((n) => n.id)).toContain(sink);
  });

  it("keeps what is typed in a setting", () => {
    const [, sink] = add();
    const box = nodeEl(sink).querySelector<HTMLInputElement>('input[data-setting="label"]')!;

    box.value = "speed";
    box.dispatchEvent(new Event("change", { bubbles: true }));

    expect(graph().nodes.find((n) => n.id === sink)!.properties!["label"]).toBe("speed");
  });

  it("is unsaved until the baseline is taken again", () => {
    add();
    expect(window.mojoLabHasUnsavedChanges!()).toBe(true);

    window.mojoLabRebaseline!();
    expect(window.mojoLabHasUnsavedChanges!()).toBe(false);
  });
});

describe("the quick tour's goals", () => {
  it("takes back a wrong pick, and puts the right one in its place", () => {
    window.mojoLabAddNode!("Signal/signal_out", {}, { pos: [70, 70] });

    expect(window.mojoLabGoalWrong!("signal_in")).toContain("That added Signal Out");
    expect(graph().nodes).toEqual([]);
    expect(window.mojoLabGoalWrong!("signal_in")).toBe("");

    window.mojoLabAddNode!("Signal/signal_in", {}, { pos: [70, 70] });
    expect(window.mojoLabGoalMet!("signal_in")).toBe(true);
    window.mojoLabGoalReached!("signal_in");

    expect(graph().nodes[0]!.pos).toEqual([0, 0]);
  });

  it("frames the canvas for the first node, and leaves it there after", () => {
    window.mojoLabMakeGoal!("signal_in");
    const framed = structuredClone(viewport());

    window.mojoLabAddNode!("Display/inspector", {}, { pos: [2000, 900] });
    window.mojoLabGoalReached!("inspector");
    window.mojoLabMakeGoal!("signal_out");

    expect(viewport()).toEqual(framed);
  });

  it("does a goal the user passes over", () => {
    window.mojoLabMakeGoal!("watched");

    expect(window.mojoLabGoalMet!("watched")).toBe(true);
    expect(root().querySelectorAll(".lab-wire")).toHaveLength(1);
  });

  it("puts a pasted pair in its place", () => {
    window.mojoLabMakeGoal!("copied");
    const copy = graph().nodes.filter((n) => n.type === "Signal/signal_in")[1]!;
    const placed = [...copy.pos];
    copy.pos = [900, 900];

    window.mojoLabGoalReached!("copied");

    expect(graph().nodes.filter((n) => n.type === "Signal/signal_in")[1]!.pos).toEqual(placed);
  });
});

// a press, a move and a release, which is a drag
const drag = (target: Element, to: [number, number], keys: PointerEventInit = {}) => {
  const send = (type: string, [x, y]: [number, number]) =>
    target.dispatchEvent(
      new PointerEvent(type, { bubbles: true, button: 0, pointerId: 1, clientX: x, clientY: y, ...keys }),
    );
  send("pointerdown", [0, 0]);
  send("pointermove", to);
  send("pointerup", to);
};

const contextMenu = (target: Element) =>
  target.dispatchEvent(new MouseEvent("contextmenu", { bubbles: true, cancelable: true }));
const menuItems = () => [...document.querySelectorAll<HTMLElement>(".lab-menu-item")];
const item = (label: string) => menuItems().find((b) => b.textContent.startsWith(label))!;

describe("copying", () => {
  it("drags a copy off a node with Alt, leaving the original", () => {
    const [source] = add();
    const before = graph().nodes.find((n) => n.id === source)!.pos;

    drag(nodeEl(source).querySelector(".lab-title")!, [50, 200], { altKey: true });

    const nodes = graph().nodes;
    expect(nodes).toHaveLength(3);
    expect(nodes.find((n) => n.id === source)!.pos).toEqual(before);
    expect(root().querySelectorAll(".lab-node")).toHaveLength(3);
  });

  it("clones from the menu", () => {
    const [source] = add();

    contextMenu(nodeEl(source));
    item("Clone").click();

    expect(graph().nodes).toHaveLength(3);
  });
});

describe("menus", () => {
  it("draws no divider for what does not apply", () => {
    const [source] = add();

    contextMenu(nodeEl(source));

    const rows = [...document.querySelector(".lab-menu")!.children].map((el) => el.className);
    expect(rows.filter((c) => c === "lab-menu-rule")).toHaveLength(2);
    expect(rows.join()).not.toContain("lab-menu-rule,lab-menu-rule");
  });

  it("draws each shape beside its name", () => {
    const [source] = add();

    contextMenu(nodeEl(source));
    item("Shape").click();

    const shapes = [...document.querySelectorAll(".lab-menu-aside .lab-menu-item")];
    expect(shapes.map((b) => !!b.querySelector("svg"))).toEqual([true, true, true]);
  });

  it("colors a node from the swatches, as one step", () => {
    const [source] = add();
    const color = () => graph().nodes.find((n) => n.id === source)!.flags!["color"];

    contextMenu(nodeEl(source));
    item("Color").click();
    const swatches = document.querySelectorAll<HTMLElement>(".lab-swatches button");
    swatches[1]!.click();
    swatches[0]!.click();
    expect(color()).toBe("#00b8db");

    // a press elsewhere closes it, which keeps the color
    pointer(document.body, "pointerdown");
    window.mojoLabUndo!();
    expect(color()).toBeUndefined();
  });

  it("puts the color back when escape closes the picker", () => {
    const [source] = add();
    contextMenu(nodeEl(source));
    item("Color").click();
    document.querySelector<HTMLElement>(".lab-swatches button")!.click();

    expect(window.mojoLabCancel!()).toBe(true);

    expect(graph().nodes.find((n) => n.id === source)!.flags!["color"]).toBeUndefined();
    expect(document.querySelector(".lab-menu")).toBeNull();
  });

  it("opens an item's own list beside it on hover, and keeps the menu", () => {
    vi.useFakeTimers();
    const [source] = add();
    contextMenu(nodeEl(source));
    const shape = item("Shape");

    shape.dispatchEvent(new PointerEvent("pointerenter"));
    const aside = document.querySelector<HTMLElement>(".lab-menu-aside")!;
    expect(aside.textContent).toContain("Round");
    expect(document.querySelectorAll(".lab-menu")).toHaveLength(2);

    // crossing from the item to the list leaves it open
    shape.dispatchEvent(new PointerEvent("pointerleave", { pointerType: "mouse" }));
    aside.dispatchEvent(new PointerEvent("pointerenter"));
    vi.runAllTimers();
    expect(document.querySelector(".lab-menu-aside")).not.toBeNull();

    aside.dispatchEvent(new PointerEvent("pointerleave", { pointerType: "mouse" }));
    vi.runAllTimers();
    expect(document.querySelectorAll(".lab-menu")).toHaveLength(1);
    vi.useRealTimers();
  });

  it("drops a setting's choices down from its box", () => {
    window.mojoLabAddNode!("Trigonometry/trig", {}, { pos: [0, 0] });
    const id = graph().nodes[0]!.id;
    const box = nodeEl(id).querySelector<HTMLElement>(".lab-choice")!;

    box.click();
    const offered = menuItems();
    offered[1]!.click();

    const setting = box.dataset["setting"]!;
    expect(graph().nodes[0]!.properties![setting]).toBe(offered[1]!.textContent);
    expect(document.querySelector(".lab-menu")).toBeNull();
  });
});

describe("making a wire", () => {
  it("lights the slot it would join", () => {
    const [source, sink] = add();

    click(port(source, "output"));
    pointer(nodeEl(sink), "pointermove", 450, 20);

    expect(port(sink, "input").classList.contains("lab-drop")).toBe(true);
    expect(root().querySelector(".lab-wire-snapped")).not.toBeNull();
  });

  // a press and release at a point of the canvas, which here is also the graph's
  const clickAt = (target: Element, x: number, y: number, keys: PointerEventInit = {}) => {
    for (const type of ["pointerdown", "pointerup", "click"]) {
      target.dispatchEvent(new PointerEvent(type, { bubbles: true, button: 0, clientX: x, clientY: y, pointerId: 1, ...keys }));
    }
  };

  it("is completed by clicking the node it would join", () => {
    const [source, sink] = add();

    click(port(source, "output"));
    clickAt(nodeEl(sink), 450, 20);

    expect(graph().links).toMatchObject([[expect.any(Number), source, 0, sink, 0, expect.anything()]]);
  });

  it("is not completed by a click that picks nodes", () => {
    const [source, sink] = add();

    click(port(source, "output"));
    clickAt(nodeEl(sink), 450, 20, { shiftKey: true });

    expect(graph().links).toHaveLength(0);
  });

  it("keeps waiting for the second click while the canvas is panned", () => {
    const [source, sink] = add();

    click(port(source, "output"));
    drag(root(), [120, 80]);
    click(port(sink, "input"));

    expect(graph().links).toHaveLength(1);
  });

  it("lets go of it on a click on empty canvas", () => {
    const [source, sink] = add();

    click(port(source, "output"));
    click(root());
    click(port(sink, "input"));

    expect(graph().links).toHaveLength(0);
  });

  // a wired Signal In and Signal Out, and a second Signal Out to move the wire to
  function wired(): [number, number, number] {
    const [source, sink] = add();
    window.mojoLabAddNode!("Signal/signal_out", {}, { pos: [400, 300] });
    // read before any press, which reorders the nodes
    const other = graph().nodes[2]!.id;
    click(port(source, "output"));
    click(port(sink, "input"));
    return [source, sink, other];
  }
  const joins = () => graph().links.map((link) => [link[1], link[3]]);

  it("lifts a wire clicked at its input, and takes it off on empty canvas", () => {
    const [source, sink] = wired();

    click(port(sink, "input"));

    expect(root().querySelector(".lab-wire-held")).not.toBeNull();
    expect(joins()).toEqual([[source, sink]]);
    click(root());
    expect(joins()).toEqual([]);
    window.mojoLabUndo!();
    expect(joins()).toEqual([[source, sink]]);
  });

  it("moves a lifted wire in one step", () => {
    const [source, sink, other] = wired();

    click(port(sink, "input"));
    click(port(other, "input"));

    expect(joins()).toEqual([[source, other]]);
    window.mojoLabUndo!();
    expect(joins()).toEqual([[source, sink]]);
  });

  it("leaves a lifted wire as it was when put back or escaped", () => {
    const [source, sink] = wired();
    window.mojoLabRebaseline!();

    click(port(sink, "input"));
    clickAt(nodeEl(sink), 450, 20);
    click(port(sink, "input"));
    key("Escape");

    expect(joins()).toEqual([[source, sink]]);
    expect(root().querySelector(".lab-wire-held")).toBeNull();
    window.mojoLabUndo!();
    expect(joins()).toEqual([]);
  });

  it("opens the picker when let go on empty canvas with Shift", () => {
    const [source] = add();
    const asked = vi.fn();
    document.addEventListener("mojo:lab-add-node", asked);

    drag(port(source, "output"), [900, 500], { shiftKey: true });
    document.removeEventListener("mojo:lab-add-node", asked);

    expect(asked).toHaveBeenCalledOnce();
    expect((asked.mock.calls[0]![0] as CustomEvent).detail).toMatchObject({ from: { node: source, slot: 0 } });
  });
});

const posOf = (id: number) => graph().nodes.find((n) => n.id === id)!.pos;

// a press and a move, with the button still down
const hold = (target: Element, to: [number, number]) => {
  pointer(target, "pointerdown");
  pointer(target, "pointermove", ...to);
};

describe("escape", () => {
  it("has nothing to give up on an idle canvas", () => {
    add();

    expect(window.mojoLabCancel!()).toBe(false);
  });

  it("puts a node being dragged back", () => {
    const [source] = add();
    const before = posOf(source);

    hold(nodeEl(source).querySelector(".lab-title")!, [50, 200]);
    expect(posOf(source)).not.toEqual(before);

    expect(window.mojoLabCancel!()).toBe(true);
    pointer(root(), "pointerup", 50, 200);
    expect(posOf(source)).toEqual(before);
  });

  it("puts back a wire that was being moved off an input", () => {
    const [source, sink] = add();
    click(port(source, "output"));
    click(port(sink, "input"));

    hold(port(sink, "input"), [700, 600]);
    expect(graph().links).toHaveLength(0);

    window.mojoLabCancel!();
    pointer(root(), "pointerup", 700, 600);
    expect(graph().links).toHaveLength(1);
  });

  it("lets go of a wire waiting for its second click", () => {
    const [source, sink] = add();
    click(port(source, "output"));

    expect(window.mojoLabCancel!()).toBe(true);

    click(port(sink, "input"));
    expect(graph().links).toHaveLength(0);
  });
});

describe("snap to grid", () => {
  const toggle = () => {
    contextMenu(root());
    item("Snap to grid").click();
  };
  const onGrid = (values: number[]) => values.every((v) => Math.abs(v % 10) < 1e-9);

  // a node moved off the grid with snapping off, which is left off
  const offGrid = () => {
    const [source] = add();
    toggle();
    drag(nodeEl(source).querySelector(".lab-title")!, [53, 207]);
    window.mojoLabRebaseline!();
    return { source, at: posOf(source) };
  };

  it("puts a node on the grid when asked, as a save does, in one step", () => {
    const { source, at } = offGrid();
    toggle();

    window.mojoLabSnapToGrid!();

    expect(onGrid(posOf(source))).toBe(true);
    window.mojoLabUndo!();
    expect(posOf(source)).toEqual(at);
  });

  it("changes nothing for a save while off", () => {
    const { source, at } = offGrid();

    window.mojoLabSnapToGrid!();

    expect(posOf(source)).toEqual(at);
    expect(window.mojoLabHasUnsavedChanges!()).toBe(false);
  });

  it("puts a frame's corners on the grid when asked", () => {
    add();
    const saved = JSON.parse(JSON.stringify(graph())) as Record<string, unknown>;
    saved["groups"] = [{ title: "Inputs", bounding: [-47, -83, 304, 206] }];
    window.mojoLabInit!(document.querySelector("#lab-canvas")!, ["box.x"], saved, null);

    window.mojoLabSnapToGrid!();

    expect((graph() as unknown as { groups: { bounding: number[] }[] }).groups[0]!.bounding).toEqual([-50, -80, 310, 200]);
  });

  it("lands a dragged node on the grid", () => {
    const [source] = add();

    drag(nodeEl(source).querySelector(".lab-title")!, [53, 207]);

    expect(onGrid(posOf(source))).toBe(true);
    expect(posOf(source)).not.toEqual([0, 0]);
  });

  it("lands the corner of a resized node on the grid", () => {
    window.mojoLabAddNode!("Display/inspector", {}, { pos: [0, 0] });
    const id = graph().nodes[0]!.id;

    drag(nodeEl(id).querySelector("[data-resize]")!, [53, 47]);

    expect(onGrid(graph().nodes[0]!.size!)).toBe(true);
  });

  it("leaves a drag as it is while off", () => {
    const [source] = add();
    toggle();
    const before = posOf(source);

    drag(nodeEl(source).querySelector(".lab-title")!, [53, 207]);

    expect(posOf(source)).toEqual([before[0] + 53, before[1] + 207]);
  });
});

const press = (name: string, keys: KeyboardEventInit) =>
  root().dispatchEvent(new KeyboardEvent("keydown", { key: name, bubbles: true, ...keys }));

const framed = (font?: number) => {
  add();
  const serialized = graph();
  serialized.groups = [{ title: "Inputs", bounding: [-50, -80, 300, 200], ...(font ? { font_size: font } : {}) }];
  window.mojoLabInit!(document.querySelector("#lab-canvas")!, ["box.x"], serialized, null);
  return root().querySelector<HTMLElement>(".lab-frame-title")!;
};

describe("stacking", () => {
  it("brings a pressed node to the front, which is not a change to save", () => {
    const [source, sink] = add();
    window.mojoLabRebaseline!();

    click(nodeEl(source).querySelector(".lab-title")!);

    expect(graph().nodes.map((n) => n.id)).toEqual([sink, source]);
    expect(Number(nodeEl(source).style.zIndex)).toBeGreaterThan(Number(nodeEl(sink).style.zIndex));
    expect(window.mojoLabHasUnsavedChanges!()).toBe(false);
  });

  it("lights the wires of a selected node", () => {
    const [source, sink] = add();
    click(port(source, "output"));
    click(port(sink, "input"));
    const lit = () => root().querySelectorAll(".lab-wire-lit").length;

    click(root());
    expect(lit()).toBe(0);
    click(nodeEl(sink).querySelector(".lab-title")!);
    expect(lit()).toBe(1);
  });

  it("lifts a selected node's wires over the nodes they do not join", () => {
    const [source, sink] = add();
    window.mojoLabAddNode!("Signal/signal_out", {}, { pos: [200, 0] });
    const other = graph().nodes[2]!.id;
    click(port(source, "output"));
    click(port(sink, "input"));
    click(nodeEl(sink).querySelector(".lab-title")!);

    const depth = (el: Element) => Number((el as HTMLElement).style.zIndex);
    const wire = root().querySelector(".lab-wire-lit")!.parentElement!;
    expect(wire.parentElement).toBe(nodeEl(other).parentElement);
    expect(depth(wire)).toBeGreaterThan(depth(nodeEl(other)));
    expect(depth(nodeEl(sink))).toBeGreaterThan(depth(wire));
    expect(depth(nodeEl(source))).toBeGreaterThan(depth(wire));
  });
});

describe("pasting", () => {
  const copyWired = () => {
    const [source, sink] = add();
    click(port(source, "output"));
    click(port(sink, "input"));
    click(nodeEl(sink).querySelector(".lab-title")!);
    press("c", { ctrlKey: true });
    return source;
  };

  it("leaves a copy unwired", () => {
    copyWired();

    press("v", { ctrlKey: true });

    expect(graph().nodes).toHaveLength(3);
    expect(graph().links).toHaveLength(1);
  });

  it("keeps a copy's inputs wired with Shift", () => {
    const source = copyWired();

    press("V", { ctrlKey: true, shiftKey: true });

    expect(graph().links.map((l) => l[1])).toEqual([source, source]);
  });

  it("does not wire to a node that only shares the source's number", () => {
    const source = copyWired();
    const box = nodeEl(source).querySelector<HTMLElement>(".lab-title")!;
    click(box);
    press("Delete", {});
    window.mojoLabAddNode!("Signal/variable", {}, { pos: [0, 0] });

    press("V", { ctrlKey: true, shiftKey: true });

    expect(graph().links).toHaveLength(0);
  });
});

describe("sizes", () => {
  it("resets a node to the size of a new one", () => {
    window.mojoLabAddNode!("Display/inspector", {}, { pos: [0, 0] });
    const id = graph().nodes[0]!.id;
    const natural = graph().nodes[0]!.size;
    drag(nodeEl(id).querySelector("[data-resize]")!, [200, 150]);
    expect(graph().nodes[0]!.size).not.toEqual(natural);

    contextMenu(nodeEl(id));
    item("Reset size").click();

    expect(graph().nodes[0]!.size).toEqual(natural);
  });
});

describe("frames", () => {
  it("moves alone with Ctrl", () => {
    const title = framed();
    const before = graph().nodes.map((n) => n.pos);

    drag(title, [40, 40], { ctrlKey: true });

    expect(framesOf(graph())[0]).toMatchObject({ bounding: [-10, -40, 300, 200] });
    expect(graph().nodes.map((n) => n.pos)).toEqual(before);
  });

  it("selects the nodes inside from its menu", () => {
    const title = framed();
    const [source, sink] = graph().nodes.map((n) => n.id);

    contextMenu(title);
    item("Select nodes inside").click();

    expect(nodeEl(source!).classList).toContain("lab-selected");
    expect(nodeEl(sink!).classList).not.toContain("lab-selected");
  });

  it("draws its title at the saved size, or LiteGraph's", () => {
    expect(framed(40).style.fontSize).toBe("40px");
    expect(framed().style.fontSize).toBe("24px");
  });

  it("takes a typed title size, which escape puts back", () => {
    add();
    contextMenu(root());
    item("Add Frame").click();
    const title = root().querySelector<HTMLElement>(".lab-frame-title")!;
    const open = () => {
      contextMenu(title);
      item("Font size").click();
      return document.querySelector<HTMLInputElement>(".lab-font input")!;
    };
    const type = (box: HTMLInputElement, text: string) => {
      box.value = text;
      box.dispatchEvent(new Event("input", { bubbles: true }));
    };

    type(open(), "32");
    expect(title.style.fontSize).toBe("32px");
    window.mojoLabCancel!();
    expect(title.style.fontSize).toBe("24px");

    type(open(), "40");
    pointer(document.body, "pointerdown");
    expect(framesOf(graph())[0]).toMatchObject({ font_size: 40 });
    window.mojoLabUndo!();
    expect(framesOf(graph())[0]).toMatchObject({ font_size: 24 });
  });
});

describe("the minimap", () => {
  const map = () => root().querySelector<HTMLElement>(".lab-minimap")!;
  const zoom = () => map().querySelector(".lab-map-zoom")!.textContent;
  const view = () => (graph().extra as { viewport: { scale: number; offset: [number, number] } }).viewport;

  it("shows the nodes, what is on screen and the zoom, once there is a node", () => {
    expect(map().hidden).toBe(true);

    add();

    expect(map().hidden).toBe(false);
    expect(map().querySelectorAll(".lab-map-node")).toHaveLength(2);
    expect(map().querySelectorAll(".lab-map-view")).toHaveLength(1);
    expect(zoom()).toBe("100%");
  });

  it("goes where it is pressed, and keeps the selection", () => {
    const [, sink] = add();
    const node = map().querySelectorAll(".lab-map-node")[1]!;
    const middle = (at: string, size: string) => Number(node.getAttribute(at)) + Number(node.getAttribute(size)) / 2;

    // the test page lays nothing out, so the map's corner is the window's
    pointer(map(), "pointerdown", middle("x", "width"), middle("y", "height"));
    pointer(map(), "pointerup");

    const { scale, offset } = view();
    const at = graph().nodes.find((n) => n.id === sink)!;
    expect(400 / scale - offset[0]).toBeCloseTo(at.pos[0] + at.size![0] / 2);
    expect(nodeEl(sink).classList).toContain("lab-selected");
  });

  it("zooms with the wheel", () => {
    add();

    map().dispatchEvent(new WheelEvent("wheel", { deltaY: 500, bubbles: true, cancelable: true }));

    expect(view().scale).toBeLessThan(1);
    expect(zoom()).toBe(`${Math.round(view().scale * 100)}%`);
  });

  it("is turned off from the canvas menu", () => {
    add();

    contextMenu(root());
    item("Minimap").click();

    expect(map().hidden).toBe(true);
    expect(localStorage.getItem("mojo-lab-minimap")).toBe("false");
  });
});

describe("boxes to type in", () => {
  it("wear the Dojo's input classes", () => {
    const [, sink] = add();
    window.mojoLabAddNode!("Smoothing/low_pass", {}, { pos: [0, 300] });

    expect(nodeEl(sink).querySelector('input[data-setting="label"]')!.className).toContain("input-text");
    const numbers = root().querySelectorAll<HTMLInputElement>(".input-number-wrap input.input-number");
    expect(numbers.length).toBeGreaterThan(0);
    expect(numbers[0]!.dataset["step"]).toBeDefined();
  });
});

describe("menu icons", () => {
  const bare = () => menuItems().filter((b) => !b.querySelector("svg, .lab-menu-dot")).map((b) => b.textContent);

  it("draws one beside every item", () => {
    const [source, sink] = add();
    click(port(source, "output"));
    click(port(sink, "input"));
    window.mojoLabInit!(
      document.querySelector("#lab-canvas")!,
      ["box.x"],
      { ...graph(), groups: [{ title: "Inputs", bounding: [0, 0, 200, 200] }] },
      null,
    );

    for (const target of [
      root(),
      nodeEl(source),
      port(sink, "input"),
      root().querySelector(".lab-wire-middle")!,
      root().querySelector(".lab-frame-title")!,
    ]) {
      contextMenu(target);
      expect(menuItems().length).toBeGreaterThan(0);
      expect(bare()).toEqual([]);
    }
  });
});

describe("resize handles", () => {
  const node = () => graph().nodes[0]!;
  const handle = (edges: string) => root().querySelector<HTMLElement>(`[data-frame] [data-resize="${edges}"]`)!;
  const dblclick = (target: Element) => target.dispatchEvent(new MouseEvent("dblclick", { bubbles: true }));
  const grip = () => nodeEl(node().id).querySelector("[data-resize]")!;

  it("fits a node to what it holds on a double click", () => {
    window.mojoLabAddNode!("Smoothing/low_pass", {}, { pos: [0, 0] });
    const natural = node().size;
    drag(grip(), [90, 100]);

    dblclick(grip());

    expect(node().size).toEqual(natural);
    expect(document.querySelector(".lab-menu")).toBeNull();
  });

  it("holds any node taller than what it holds, snapping or not", () => {
    for (const snap of [false, true]) {
      window.mojoLabAddNode!("Smoothing/low_pass", {}, { pos: [0, snap ? 300 : 0] });
      const added = () => graph().nodes.at(-1)!;
      if (snap) {
        contextMenu(root());
        item("Snap to grid").click();
      }
      const [, natural] = added().size!;

      drag(nodeEl(added().id).querySelector("[data-resize]")!, [0, 83]);
      const [, tall] = added().size!;
      expect(tall).toBeGreaterThan(natural + 70);

      // back under what it holds, it is its natural height again
      drag(nodeEl(added().id).querySelector("[data-resize]")!, [0, -200]);
      expect(added().size![1]).toBe(natural);
      expect(added().flags!["height"]).toBeUndefined();
    }
  });

  it("takes a jitter on a handle for no resize", () => {
    window.mojoLabAddNode!("Display/inspector", {}, { pos: [0, 0] });
    contextMenu(root());
    item("Snap to grid").click();
    const before = node().size;

    drag(grip(), [1, 1]);

    expect(node().size).toEqual(before);
  });

  it("moves any side of a frame and leaves its nodes", () => {
    add();
    contextMenu(root());
    item("Select all").click();
    contextMenu(root());
    item("Add Frame").click();
    const box = () => framesOf(graph())[0]!.bounding;
    const [x, y, width, height] = box();
    const before = graph().nodes.map((n) => n.pos);

    drag(handle("nw"), [-30, -20]);
    expect(box()).toEqual([x - 30, y - 20, width + 30, height + 20]);

    // shrunk past its least size, the side across stays where it was
    drag(handle("w"), [5000, 0]);
    expect(box()).toEqual([x + width - 140, y - 20, 140, height + 20]);
    expect(graph().nodes.map((n) => n.pos)).toEqual(before);
  });

  it("holds a pinned frame and its nodes where they are", () => {
    add();
    contextMenu(root());
    item("Select all").click();
    contextMenu(root());
    item("Add Frame").click();
    window.mojoLabRebaseline!();
    const title = () => root().querySelector<HTMLElement>(".lab-frame-title")!;
    const box = () => framesOf(graph())[0]!.bounding;
    const before = { box: box(), nodes: graph().nodes.map((n) => n.pos) };

    contextMenu(title());
    item("Pin").click();

    expect(window.mojoLabHasUnsavedChanges!()).toBe(true);
    drag(title(), [50, 50]);
    drag(handle("nw"), [-30, -20]);
    expect({ box: box(), nodes: graph().nodes.map((n) => n.pos) }).toEqual(before);

    contextMenu(title());
    item("Unpin").click();
    drag(title(), [50, 50]);
    expect(box()).not.toEqual(before.box);
  });
});

const viewport = () => (graph().extra as { viewport: { scale: number; offset: [number, number] } }).viewport;
// happy-dom's WheelEvent has no pointer position, so it is put on
const wheel = (target: Element, deltaY: number, x = 0, y = 0) => {
  const event = new WheelEvent("wheel", { deltaY, bubbles: true, cancelable: true });
  Object.defineProperties(event, { clientX: { value: x }, clientY: { value: y } });
  target.dispatchEvent(event);
};

describe("a node narrower than its words", () => {
  const column = "Bodies/a_very_long_signal_name_that_goes_on_and_on_and_on:x";
  const node = () => graph().nodes[0]!;

  it("keeps the width it is dragged to, until it is reset", () => {
    window.mojoLabAddNode!("Signal/signal_in", { column }, { pos: [0, 0] });
    const [natural] = node().size!;
    expect(nodeEl(node().id).querySelector<HTMLInputElement>("input.lab-text")!.title).toBe(column);

    drag(nodeEl(node().id).querySelector("[data-resize]")!, [-2000, 0]);

    expect(node().size![0]).toBeLessThan(natural);
    expect(node().flags!["width"]).toBe(node().size![0]);

    contextMenu(nodeEl(node().id));
    item("Reset size").click();
    expect(node().size![0]).toBe(natural);
    expect(node().flags!["width"]).toBeUndefined();
  });
});

describe("finding a node", () => {
  it("points one out without moving the view", () => {
    const [source] = add();
    const before = viewport();

    window.mojoLabHighlightNode!(source);

    expect(nodeEl(source).classList).toContain("lab-found");
    expect(root().querySelectorAll(".lab-map-found")).toHaveLength(1);
    expect(viewport()).toEqual(before);

    window.mojoLabHighlightNode!(null);
    expect(nodeEl(source).classList).not.toContain("lab-found");
    expect(root().querySelector(".lab-map-found")).toBeNull();
  });

  it("goes to it at the zoom in use, unless that is too far out to read", () => {
    const [source] = add();
    wheel(root(), -100);
    const near = viewport().scale;

    window.mojoLabRevealNode!(source);
    expect(viewport().scale).toBe(near);

    wheel(root(), 2000);
    window.mojoLabRevealNode!(source);
    expect(viewport().scale).toBe(1);
  });

  it("outlines the nodes that have a problem", () => {
    const [, sink] = add();
    const marked = () => [...root().querySelectorAll(".lab-map-node")].map((n) => n.classList.contains("lab-map-warning"));

    // the Signal In reads no column yet, which its node says without being asked
    expect(marked()).toEqual([true, false]);

    window.mojoLabMarkProblems!([{ node: sink, message: "nothing is wired to it" }]);
    expect(marked()).toEqual([true, true]);

    window.mojoLabMarkProblems!([]);
    expect(marked()).toEqual([true, false]);
  });

  it("gives each node's color", () => {
    add();

    expect(window.mojoLabCanvasNodes!().every((n) => !!n.color)).toBe(true);
  });
});

describe("the minimap's wheel", () => {
  it("zooms about the spot under the pointer, which stays where it was on screen", () => {
    const [, sink] = add();
    const rect = root().querySelectorAll(".lab-map-node")[1]!;
    const middle = (at: string, size: string) => Number(rect.getAttribute(at)) + Number(rect.getAttribute(size)) / 2;
    const at = graph().nodes.find((n) => n.id === sink)!;
    const onScreen = () => (at.pos[0] + at.size![0] / 2 + viewport().offset[0]) * viewport().scale;
    const before = onScreen();

    wheel(root().querySelector(".lab-minimap")!, -200, middle("x", "width"), middle("y", "height"));

    expect(viewport().scale).toBeGreaterThan(1);
    expect(onScreen()).toBeCloseTo(before);
  });
});

describe("the color box", () => {
  it("holds the color on screen when opened and as it changes", () => {
    const [source] = add();
    const token = /var\((--color-node-[a-z]+)\)/.exec(nodeEl(source).style.getPropertyValue("--lab-tone"))![1]!;
    document.documentElement.style.setProperty(token, "#123456");

    contextMenu(nodeEl(source));
    item("Color").click();
    const box = () => document.querySelector<HTMLInputElement>(".input-color")!.value;
    expect(box()).toBe("123456");

    document.querySelector<HTMLElement>(".lab-swatches button")!.click();
    expect(box()).toBe("00b8db");

    [...document.querySelectorAll<HTMLElement>(".lab-colors button")].at(-1)!.click();
    expect(box()).toBe("123456");

    document.documentElement.style.removeProperty(token);
  });
});

describe("a note's table", () => {
  it("is fitted by a double click on a column edge, which does not open the editor", () => {
    window.mojoLabAddNode!("Display/note", { text: "| a | b |\n|---|---|\n| 1 | 2 |" }, { pos: [0, 0] });
    const opened = vi.fn();
    document.addEventListener("mojo:lab-note", opened);
    const before = graph().nodes[0]!.pos;
    const handle = root().querySelector<HTMLElement>(".lab-note .col-handle")!;

    drag(handle, [50, 40]);
    handle.dispatchEvent(new MouseEvent("dblclick", { bubbles: true }));
    document.removeEventListener("mojo:lab-note", opened);

    expect(opened).not.toHaveBeenCalled();
    expect(graph().nodes[0]!.pos).toEqual(before);
  });
});

describe("menu keys", () => {
  it("writes the key combination beside what has one", () => {
    const [source] = add();

    contextMenu(nodeEl(source));

    expect(item("Copy").querySelector(".lab-menu-keys")!.textContent).toBe("Ctrl+C");
    expect(item("Rename").querySelector(".lab-menu-keys")).toBeNull();
  });
});

describe("the tour", () => {
  it("lists each node's ports and settings under the node's title", () => {
    add();
    window.mojoLabAddNode!("Signal/signal_out", {}, { pos: [400, 300] });

    const controls = listControls(document, shown).map((c) => `${c.area} > ${c.name}`);

    expect(controls).toEqual(
      expect.arrayContaining([
        "Signal Lab > Lab canvas",
        "Signal In > output signal",
        "Signal In > Browse signal",
        "Signal Out > input signal",
        "Signal Out > label",
        "Signal Out 2 > label",
      ]),
    );
  });
});
