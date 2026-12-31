// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// what the steps of the Signal Lab's quick tour ask to be built (`goal` in lib/shell/quick-tours.json). each goal can
// tell whether the graph has it, say what was done in its place, and put it there along with whatever it builds on, so
// that pressing Next still ends in a whole lab

import { textOf, type Catalog } from "./catalog";
import {
  addNode,
  connect,
  copyNodes,
  createNode,
  disconnectInput,
  findLink,
  findNode,
  pasteNodes,
  removeNodes,
  type LabGraphJson,
  type LabNodeJson,
} from "./graph";

export interface LabGoal {
  // the type of node the step asks to have picked from the list
  adds?: string;
  // the step asks for nodes to be copied and pasted
  copies?: boolean;
  met(graph: LabGraphJson): boolean;
  make(graph: LabGraphJson, catalog: Catalog): void;
  // why what was done instead is not it, or "" with nothing to say
  wrong?(graph: LabGraphJson, catalog: Catalog): string;
}

const SIGNAL_IN = "Signal/signal_in";
const SIGNAL_OUT = "Signal/signal_out";
// a box's speed levels off, so its rate of change is a step, which plainly differs from it on the Inspector
const DERIVATIVE = "Calculus/derivative";
const INSPECTOR = "Display/inspector";

// the signal of the demo job the lab is built on
export const DEMO_SIGNAL = "Bodies/box1/xvelp:x";
// the other box's, for the copy to read
export const OTHER_SIGNAL = "Bodies/box2/xvelp:x";
const SIGNAL_NAME = "box1_accel";

// the nodes the tour adds, in the order it asks for them
const ADDED = [SIGNAL_IN, INSPECTOR, SIGNAL_OUT, DERIVATIVE];

// where each goes: the chain from left to right, the Derivative above it until it is dropped on
const PLACES: Record<string, [number, number]> = {
  [SIGNAL_IN]: [0, 0],
  [DERIVATIVE]: [320, -170],
  [SIGNAL_OUT]: [660, 0],
  [INSPECTOR]: [660, 230],
};

// where the copies go
const COPY_PLACES: Record<string, [number, number]> = {
  [SIGNAL_IN]: [0, 320],
  [DERIVATIVE]: [320, 320],
};

// what all of them take up, with room for the last ones' own width and height
export const LAYOUT = { x: 0, y: -200, width: 1040, height: 740 };

const all = (graph: LabGraphJson, type: string): LabNodeJson[] => graph.nodes.filter((n) => n.type === type);

const of = (graph: LabGraphJson, type: string): LabNodeJson | undefined => all(graph, type)[0];

// the second of a type, which is the pasted copy
const copyOf = (graph: LabGraphJson, type: string): LabNodeJson | undefined => all(graph, type)[1];

const titleOf = (catalog: Catalog, type: string): string => catalog.get(type)?.title ?? type;

function ensure(graph: LabGraphJson, catalog: Catalog, type: string): LabNodeJson {
  return of(graph, type) ?? addNode(graph, createNode(catalog.get(type)!, PLACES[type]!));
}

const sourceOf = (graph: LabGraphJson, id: number | null | undefined): LabNodeJson | undefined => {
  const link = findLink(graph, id);
  return link && findNode(graph, link[1]);
};

// the node feeding the first wired input of the node of `type`
const feeding = (graph: LabGraphJson, type: string): LabNodeJson | undefined =>
  of(graph, type)
    ?.inputs?.map((input) => sourceOf(graph, input.link))
    .find((found) => found);

// the types of node on the way back from Signal Out, nearest first. only a node's first input is the signal it works on
function upstream(graph: LabGraphJson): string[] {
  const seen: LabNodeJson[] = [];
  let node = feeding(graph, SIGNAL_OUT);
  while (node && !seen.includes(node)) {
    seen.push(node);
    node = sourceOf(graph, node.inputs?.[0]?.link);
  }
  return seen.map((n) => n.type);
}

// what the Inspector is plotting. its first input is what the others are plotted against, which is not watching them
const watched = (graph: LabGraphJson): LabNodeJson[] =>
  of(graph, INSPECTOR)
    ?.inputs?.filter((input) => input.name !== "x")
    .flatMap((input) => sourceOf(graph, input.link) ?? []) ?? [];

const plots = (graph: LabGraphJson, node: LabNodeJson | undefined): boolean => !!node && watched(graph).includes(node);

// whether something was wired to what the Inspector plots against
const againstX = (graph: LabGraphJson): boolean =>
  !!sourceOf(graph, of(graph, INSPECTOR)?.inputs?.find((input) => input.name === "x")?.link);

const AGAINST_X = "x is what the others are plotted against. Press Ctrl+Z, then drop on signal instead.";

const wire = (graph: LabGraphJson, catalog: Catalog, from: LabNodeJson, to: LabNodeJson, slot = 0): void =>
  void connect(graph, catalog, { node: from.id, slot: 0 }, { node: to.id, slot });

// wires a node to the next free input the Inspector plots
function inspect(graph: LabGraphJson, catalog: Catalog, from: LabNodeJson): void {
  const inspector = ensure(graph, catalog, INSPECTOR);
  const free = inspector.inputs!.findIndex((input, slot) => slot > 0 && input.link == null);
  wire(graph, catalog, from, inspector, free);
}

const column = (node: LabNodeJson | undefined): string => textOf(node?.properties?.["column"]);

// a step that only asks for a node of one type to be picked
const picks = (type: string): LabGoal => ({
  adds: type,
  met: (graph) => !!of(graph, type),
  make: (graph, catalog) => void ensure(graph, catalog, type),
});

const isWired = (graph: LabGraphJson, node: LabNodeJson): boolean =>
  graph.links.some(([, from, , to]) => from === node.id || to === node.id);

// the nodes added by mistake at a step that asks for one or for a copy: of another type than the tour has added by then,
// or a second. a wired one is not, as a pick is not yet wired to anything and a copy of both comes wired
export function strays(graph: LabGraphJson, goal: LabGoal): LabNodeJson[] {
  if (!goal.adds && !goal.copies) return [];
  const allowed = new Set(goal.adds ? ADDED.slice(0, ADDED.indexOf(goal.adds) + 1) : ADDED);
  return graph.nodes.filter((node) => !allowed.delete(node.type) && !isWired(graph, node));
}

// takes them off again and says so
export function takeBack(graph: LabGraphJson, catalog: Catalog, goal: LabGoal): string {
  const extra = strays(graph, goal);
  if (!extra.length) return "";
  const [first] = extra;
  const added = titleOf(catalog, first!.type);
  removeNodes(graph, catalog, new Set(extra.map((n) => n.id)));
  if (!goal.adds) {
    const both = `${titleOf(catalog, SIGNAL_IN)} and ${titleOf(catalog, DERIVATIVE)}`;
    return `That copied only ${added}, so it was taken off again. Select both ${both}, then copy.`;
  }
  const what = of(graph, first!.type) ? `a second ${added}` : added;
  return `That added ${what}, so it was taken off again. This step adds ${titleOf(catalog, goal.adds)}.`;
}

// puts what was just added in its place, clear of the others
export function place(graph: LabGraphJson, goal: LabGoal): void {
  const node = goal.adds ? of(graph, goal.adds) : undefined;
  if (node) node.pos = [...PLACES[node.type]!];
  if (!goal.copies) return;
  for (const [type, pos] of Object.entries(COPY_PLACES)) {
    const copy = copyOf(graph, type);
    if (copy) copy.pos = [...pos];
  }
}

const signalPicked: LabGoal = {
  met: (graph) => column(of(graph, SIGNAL_IN)) === DEMO_SIGNAL,
  make(graph, catalog) {
    ensure(graph, catalog, SIGNAL_IN).properties!["column"] = DEMO_SIGNAL;
  },
  wrong(graph) {
    const picked = column(of(graph, SIGNAL_IN));
    if (picked === "" || picked === "time" || picked === DEMO_SIGNAL) return "";
    return `That reads ${picked}. This step reads ${DEMO_SIGNAL}, so press Browse again.`;
  },
};

const watchedIn: LabGoal = {
  met: (graph) => plots(graph, of(graph, SIGNAL_IN)) && !againstX(graph),
  make(graph, catalog) {
    if (watchedIn.met(graph)) return;
    signalPicked.make(graph, catalog);
    const inspector = ensure(graph, catalog, INSPECTOR);
    disconnectInput(graph, catalog, inspector.id, inspector.inputs!.findIndex((input) => input.name === "x"));
    if (!plots(graph, of(graph, SIGNAL_IN))) inspect(graph, catalog, of(graph, SIGNAL_IN)!);
  },
  wrong: (graph) => (againstX(graph) ? AGAINST_X : ""),
};

const wired: LabGoal = {
  met: (graph) => upstream(graph).includes(SIGNAL_IN),
  make(graph, catalog) {
    if (wired.met(graph)) return;
    signalPicked.make(graph, catalog);
    wire(graph, catalog, of(graph, SIGNAL_IN)!, ensure(graph, catalog, SIGNAL_OUT));
  },
};

const inserted: LabGoal = {
  met: (graph) => upstream(graph).includes(DERIVATIVE) && upstream(graph).includes(SIGNAL_IN),
  make(graph, catalog) {
    if (inserted.met(graph)) return;
    wired.make(graph, catalog);
    const derivative = ensure(graph, catalog, DERIVATIVE);
    wire(graph, catalog, of(graph, SIGNAL_IN)!, derivative);
    wire(graph, catalog, derivative, of(graph, SIGNAL_OUT)!);
    derivative.pos = [PLACES[DERIVATIVE]![0], 0];
  },
  wrong(graph, catalog) {
    const derivative = of(graph, DERIVATIVE);
    const title = titleOf(catalog, DERIVATIVE);
    if (upstream(graph).includes(DERIVATIVE)) {
      if (upstream(graph).includes(SIGNAL_IN)) return "";
      return `${title} has no signal to work on. Drag from ${titleOf(catalog, SIGNAL_IN)} onto signal on ${title}.`;
    }
    return plots(graph, derivative)
      ? `That went onto the wire to the Inspector. Press Ctrl+Z, then drop it on the wire into Signal Out.`
      : "";
  },
};

// the rate of change beside the speed it is of
const inspected: LabGoal = {
  met: (graph) => plots(graph, of(graph, SIGNAL_IN)) && plots(graph, of(graph, DERIVATIVE)),
  make(graph, catalog) {
    if (inspected.met(graph)) return;
    watchedIn.make(graph, catalog);
    const derivative = ensure(graph, catalog, DERIVATIVE);
    if (!plots(graph, derivative)) inspect(graph, catalog, derivative);
  },
  wrong(graph, catalog) {
    if (inspected.met(graph)) return "";
    if (againstX(graph)) return AGAINST_X;
    if (!plots(graph, of(graph, DERIVATIVE))) return "";
    return `That took the speed's place. Drag from ${titleOf(catalog, SIGNAL_IN)} to the empty signal input.`;
  },
};

const bypassed: LabGoal = {
  met: (graph) => !!of(graph, DERIVATIVE)?.flags?.["bypass"],
  make(graph, catalog) {
    const derivative = ensure(graph, catalog, DERIVATIVE);
    derivative.flags = { ...derivative.flags, bypass: true };
  },
  wrong(graph, catalog) {
    const other = graph.nodes.find((n) => n !== of(graph, DERIVATIVE) && n.flags?.["bypass"]);
    if (!other) return "";
    const title = titleOf(catalog, other.type);
    return `That bypassed ${title}. Choose Bypass on it again, then bypass ${titleOf(catalog, DERIVATIVE)}.`;
  },
};

// so that the lab the tour ends with takes the rate of change again
const restored: LabGoal = {
  met: (graph) => {
    const derivative = of(graph, DERIVATIVE);
    return !!derivative && !derivative.flags?.["bypass"];
  },
  make(graph, catalog) {
    delete ensure(graph, catalog, DERIVATIVE).flags?.["bypass"];
  },
};

// the Signal In and Derivative pasted together, wired as the two they were copied from
const copied: LabGoal = {
  copies: true,
  met(graph) {
    const signal = copyOf(graph, SIGNAL_IN);
    const derivative = copyOf(graph, DERIVATIVE);
    const single = all(graph, SIGNAL_OUT).length === 1 && all(graph, INSPECTOR).length === 1;
    return single && !!signal && !!derivative && sourceOf(graph, derivative.inputs?.[0]?.link) === signal;
  },
  make(graph, catalog) {
    if (copied.met(graph)) return;
    inserted.make(graph, catalog);
    inspected.make(graph, catalog);
    const pair = new Set([of(graph, SIGNAL_IN)!.id, of(graph, DERIVATIVE)!.id]);
    for (const node of pasteNodes(graph, copyNodes(graph, pair), null)) node.pos = [...COPY_PLACES[node.type]!];
  },
  wrong(graph, catalog) {
    if (all(graph, SIGNAL_OUT).length < 2 && all(graph, INSPECTOR).length < 2) return "";
    const both = `${titleOf(catalog, SIGNAL_IN)} and ${titleOf(catalog, DERIVATIVE)}`;
    return `That copied more than the two. Press Ctrl+Z, then select only ${both}.`;
  },
};

const otherPicked: LabGoal = {
  met: (graph) => column(of(graph, SIGNAL_IN)) === DEMO_SIGNAL && column(copyOf(graph, SIGNAL_IN)) === OTHER_SIGNAL,
  make(graph, catalog) {
    if (otherPicked.met(graph)) return;
    copied.make(graph, catalog);
    of(graph, SIGNAL_IN)!.properties!["column"] = DEMO_SIGNAL;
    copyOf(graph, SIGNAL_IN)!.properties!["column"] = OTHER_SIGNAL;
  },
  wrong(graph, catalog) {
    const title = titleOf(catalog, SIGNAL_IN);
    if (column(of(graph, SIGNAL_IN)) !== DEMO_SIGNAL) {
      return `That changed the first ${title}. Set it back to ${DEMO_SIGNAL}, and press Browse on ${title} 2.`;
    }
    const picked = column(copyOf(graph, SIGNAL_IN));
    if (["", "time", DEMO_SIGNAL, OTHER_SIGNAL].includes(picked)) return "";
    return `That reads ${picked}. This step reads ${OTHER_SIGNAL}, so press Browse again.`;
  },
};

const compared: LabGoal = {
  met: (graph) => plots(graph, of(graph, DERIVATIVE)) && plots(graph, copyOf(graph, DERIVATIVE)),
  make(graph, catalog) {
    if (compared.met(graph)) return;
    otherPicked.make(graph, catalog);
    inspected.make(graph, catalog);
    const copy = copyOf(graph, DERIVATIVE)!;
    if (!plots(graph, copy)) inspect(graph, catalog, copy);
  },
  wrong(graph, catalog) {
    if (compared.met(graph)) return "";
    if (againstX(graph)) return AGAINST_X;
    const title = titleOf(catalog, DERIVATIVE);
    if (plots(graph, copyOf(graph, SIGNAL_IN))) {
      return `That plots ${titleOf(catalog, SIGNAL_IN)} 2. Drag from ${title} 2 instead.`;
    }
    return plots(graph, copyOf(graph, DERIVATIVE))
      ? `That took box1's place. Drag from ${title} to the empty signal input.`
      : "";
  },
};

export const LAB_GOALS: Record<string, LabGoal> = {
  signal_in: picks(SIGNAL_IN),
  signal_picked: signalPicked,
  inspector: picks(INSPECTOR),
  watched: watchedIn,
  signal_out: picks(SIGNAL_OUT),
  wired,
  extra: picks(DERIVATIVE),
  inserted,
  inspected,
  named: {
    met: (graph) => {
      const label = textOf(of(graph, SIGNAL_OUT)?.properties?.["label"]).trim();
      return label !== "" && !label.includes("/");
    },
    make(graph, catalog) {
      ensure(graph, catalog, SIGNAL_OUT).properties!["label"] = SIGNAL_NAME;
    },
    wrong: (graph) =>
      textOf(of(graph, SIGNAL_OUT)?.properties?.["label"]).includes("/")
        ? "A name cannot hold /. Type one without it."
        : "",
  },
  bypassed,
  restored,
  copied,
  other_picked: otherPicked,
  compared,
};
