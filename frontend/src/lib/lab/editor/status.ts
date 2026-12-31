// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// what each node shows besides its settings: its color, what is wrong with it, and which buttons apply. it is
// worked out from the graph and what the page knows of the trial and the saved labs

import type { EnumMap } from "../../plot/enum-axes";
import type { LabSchema } from "../schemas";
import { sourceLab } from "../schemas";
import { isGroup } from "../canvas/group";
import { equalsWidget, type EqualsWidget } from "../nodes/trim";
import { kindOf, textOf as text, type Catalog } from "./catalog";
import { findLink, findNode, type LabGraphJson, type LabNodeJson } from "./graph";
import type { LineTone, NodeExtras, NodeLine } from "./geometry";

export interface LabContext {
  // the open trial's columns, saved labs' outputs included
  columns: string[];
  schemas: LabSchema[];
  // the lab on the canvas, "" for one with no name yet
  currentName: string;
  // what a column is, for those that say
  descriptions: Record<string, string>;
  // the labels of the columns that are counts of something named
  enums: Record<string, EnumMap>;
  // what each variable is worth on this trial, once it has been asked for
  variables?: ReadonlyMap<string, { text: string }> | undefined;
}

export const emptyContext = (): LabContext => ({
  columns: [],
  schemas: [],
  currentName: "",
  descriptions: {},
  enums: {},
});

export interface NodeStatus extends NodeExtras {
  tone: string;
  title: string;
  lines: NodeLine[];
  buttons: string[];
  // a group has no settings of its own
  group: boolean;
  // how a trim's `equals` is picked: by label when its condition has them
  equals?: EqualsWidget;
}

export interface GraphStatus {
  nodes: Map<number, NodeStatus>;
  // the wires a loop between labs runs along
  cyclicLinks: Set<number>;
}

const COMPARISONS: Record<string, string> = { gt: ">", gte: ">=", lt: "<", lte: "<=", eq: "==", neq: "!=" };

const shorten = (name: string): string => (name.length > 26 ? `${name.slice(0, 24)}…` : name);

const line = (words: string, tone: LineTone = "warn"): NodeLine => ({ text: words, tone });

// the vectors among the columns: a base with x, y and z is one that turns, and with w too is a quaternion
export function vectorBases(columns: string[]): { rotatable: Set<string>; quaternion: Set<string> } {
  const parts = new Map<string, Set<string>>();
  for (const column of columns) {
    const at = column.lastIndexOf(":");
    if (at < 0) continue;
    const base = column.slice(0, at);
    if (!parts.has(base)) parts.set(base, new Set());
    parts.get(base)!.add(column.slice(at + 1));
  }
  const rotatable = new Set<string>();
  const quaternion = new Set<string>();
  for (const [base, found] of parts) {
    if (["x", "y", "z"].every((part) => found.has(part))) (found.has("w") ? quaternion : rotatable).add(base);
  }
  return { rotatable, quaternion };
}

interface Cycle {
  // the columns that only a loop could give, and the lab each is from
  columns: Map<string, string>;
  nodes: Set<number>;
  links: Set<number>;
}

// the saved labs that read this lab's outputs, directly or through others, cannot be read by it in turn
export function cycleOf(graph: LabGraphJson, context: LabContext): Cycle {
  const found: Cycle = { columns: new Map(), nodes: new Set(), links: new Set() };
  const { schemas, currentName } = context;
  if (!currentName) return found;
  const mine = new Set(
    graph.nodes
      .filter((n) => kindOf(n.type) === "signal_out" && text(n.properties?.["label"]))
      .map((n) => `Lab/${currentName}/${text(n.properties?.["label"])}`),
  );
  if (!mine.size) return found;

  const others = schemas.filter((s) => s.name !== currentName);
  const producer = new Map<string, string>();
  for (const schema of others) {
    for (const output of schema.outputs) {
      const path = `Lab/${schema.name}/${output}`;
      if (!producer.has(path)) producer.set(path, schema.name);
    }
  }
  const dependents = new Set(others.filter((s) => s.signal_in_columns.some((c) => mine.has(c))).map((s) => s.name));
  if (!dependents.size) return found;
  for (let grew = true; grew; ) {
    grew = false;
    for (const schema of others) {
      if (dependents.has(schema.name)) continue;
      if (schema.signal_in_columns.some((c) => dependents.has(producer.get(c) ?? ""))) {
        dependents.add(schema.name);
        grew = true;
      }
    }
  }
  for (const [column, lab] of producer) if (dependents.has(lab)) found.columns.set(column, lab);

  // only what is downstream of a node reading such a column is part of the loop
  const queue = graph.nodes
    .filter((n) => kindOf(n.type) === "signal_in" && found.columns.has(text(n.properties?.["column"])))
    .map((n) => n.id);
  while (queue.length) {
    const id = queue.shift()!;
    if (found.nodes.has(id)) continue;
    found.nodes.add(id);
    for (const output of findNode(graph, id)?.outputs ?? []) {
      for (const linkId of output.links ?? []) {
        const link = findLink(graph, linkId);
        if (!link) continue;
        found.links.add(linkId);
        queue.push(link[3]);
      }
    }
  }
  return found;
}

// whether what feeds a node's first input is a component of a vector that can be turned or moved
function readsVector(graph: LabGraphJson, node: LabNodeJson, rotatable: Set<string>): boolean {
  const link = findLink(graph, node.inputs?.[0]?.link);
  const from = link && findNode(graph, link[1]);
  if (!from || kindOf(from.type) !== "signal_in") return false;
  const column = text(from.properties?.["column"]);
  const at = column.lastIndexOf(":");
  return at >= 0 && ["x", "y", "z"].includes(column.slice(at + 1)) && rotatable.has(column.slice(0, at));
}

// the labels a trim's condition can be matched against, when it is read straight from a signal that has them
export function conditionLabels(graph: LabGraphJson, node: LabNodeJson, context: LabContext): EnumMap | undefined {
  const link = findLink(graph, node.inputs?.[1]?.link);
  const from = link && findNode(graph, link[1]);
  if (!from || kindOf(from.type) !== "signal_in") return undefined;
  return context.enums[text(from.properties?.["column"])];
}

// a template's node holds a copy of its ports, which the saved template may have changed since
function portsChanged(node: LabNodeJson, schemas: LabSchema[]): boolean {
  const name = text(node.properties?.["name"]);
  if (!name || !node.inputs?.length) return false;
  const schema = schemas.find((s) => s.name === name);
  if (!schema?.is_template) return true;
  const same = (slots: { name: string }[] | undefined, names: string[]) =>
    (slots ?? []).length === names.length && names.every((n, i) => slots![i]!.name === n);
  return !same(node.inputs, schema.template_inputs) || !same(node.outputs, schema.template_outputs);
}

export function graphStatus(graph: LabGraphJson, catalog: Catalog, context: LabContext): GraphStatus {
  const columns = new Set(context.columns);
  const { rotatable, quaternion } = vectorBases(context.columns);
  const cycle = cycleOf(graph, context);

  const outputNames = new Map<string, number>();
  for (const node of graph.nodes) {
    const label = kindOf(node.type) === "signal_out" ? text(node.properties?.["label"]) : "";
    if (label) outputNames.set(label, (outputNames.get(label) ?? 0) + 1);
  }

  const nodes = new Map<number, NodeStatus>();
  for (const node of graph.nodes) {
    const spec = catalog.get(node.type);
    const kind = kindOf(node.type);
    const properties = node.properties ?? {};
    const group = isGroup(node);
    const lines: NodeLine[] = [];
    let warn = cycle.nodes.has(node.id) && kind !== "signal_in" && kind !== "signal_out";
    const warning = (words: string) => {
      warn = true;
      lines.push(line(words));
    };
    let description: string | undefined;

    if (!spec) {
      warning("unknown node type");
      lines.push(line(shorten(node.type), "detail"));
    } else if (kind === "signal_in") {
      const column = text(properties["column"]);
      description = context.descriptions[column];
      const source = cycle.columns.get(column);
      if (source !== undefined) {
        warning("circular dependency");
        lines.push(line(shorten(source), "detail"));
      } else if (column && !columns.has(column)) {
        warning("not in this trial");
      }
    } else if (kind === "signal_out") {
      const label = text(properties["label"]);
      // another lab's outputs are read by their full path, so only the trial's own columns can clash
      if (label && columns.has(label) && !label.startsWith("Lab/")) {
        warning("name already exists");
        lines.push(line("trial column", "detail"));
      } else if ((outputNames.get(label) ?? 0) > 1) {
        warning("duplicate in this lab");
      } else if (cycle.nodes.has(node.id) && label) {
        warning("part of cycle");
      } else if (label && node.inputs?.[0]?.link == null) {
        lines.push(line("no input connected", "hint"));
      }
    } else if (kind === "variable") {
      const found = context.variables?.get(text(properties["name"]) || "Trial/number");
      if (found) lines.push(line(`= ${found.text}`, "hint"));
      else if (context.variables) lines.push(line("not in this trial"));
    } else if (kind === "compare") {
      lines.push(line(`a ${COMPARISONS[text(properties["operator"])] ?? "?"} b`, "note"));
    } else if (kind === "rotation") {
      const quat = text(properties["quat_col"]);
      const origin = text(properties["origin_col"]);
      if (!quat && !origin) warning("set a quaternion and/or origin base");
      if (origin && !rotatable.has(origin)) warning("unknown origin base");
      if (quat && !quaternion.has(quat)) warning("unknown quaternion base");
      if (!readsVector(graph, node, rotatable)) warning("input is not a rotatable vector");
    } else if (kind === "translation") {
      const origin = text(properties["origin_col"]);
      if (!origin || !rotatable.has(origin)) warning(origin ? "unknown origin base" : "set an origin base");
      if (!readsVector(graph, node, rotatable)) warning("input is not a rotatable vector");
    } else if (kind === "template_ref" && !group) {
      if (portsChanged(node, context.schemas)) warning("ports changed, pick again to update");
      else if (text(properties["name"]) && !properties["graph"]) lines.push(line("click Pick to configure ports", "note"));
    } else if (spec.repeats && !spec.actions.includes("expand") && !group) {
      const last = node.inputs?.[node.inputs.length - 1];
      if (last && last.link == null) lines.push(line("wire to add inputs", "note"));
    }

    const buttons: string[] = (spec?.actions ?? []).filter((action) => {
      if (group) return false;
      if (action !== "open_lab") return true;
      if (kind === "template_ref") return !!text(properties["name"]);
      const source = sourceLab(text(properties["column"]));
      return !!source && context.schemas.some((s) => s.name === source.lab);
    });
    if (group) buttons.push("ungroup");

    let equals: EqualsWidget | undefined;
    if (kind === "trim") {
      // blank is saved as "" by SensAI
      const wanted = typeof properties["equals"] === "number" ? properties["equals"] : null;
      equals = equalsWidget(wanted, conditionLabels(graph, node, context));
    }

    nodes.set(node.id, {
      tone: warn ? "warn" : (spec?.tone ?? "warn"),
      title: node.title ?? (group ? "Group" : (spec?.title ?? node.type)),
      lines,
      buttons,
      group,
      ...(description ? { description } : {}),
      ...(equals ? { equals } : {}),
    });
  }
  return { nodes, cyclicLinks: cycle.links };
}
