// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// signal lab logic for the trial viewer, moved out of trial-viewer.ts so it
// can be tested without an alpine component: which labs can run on a trial,
// the lab tab objects, the lab URL, and what a saved lab makes stale in the
// plot's data cache. the generic tab-strip mechanics live in tab-session.ts.

import type { LabTab } from "./library/tabs";
import { encodeNamePath } from "../shared/name-path";
import { byCodeUnit } from "../shared/sort";
import { newTabId } from "../shared/widgets/tab-session";

// the basics every page needs live in lib/lab/library/tabs.ts, to keep their download small
export { isReusableLabTab, legacyLabTabs, placeLabTab, type LabTab } from "./library/tabs";

// one saved lab as the trial viewer holds it: what the server reports about
// it, plus whether this trial can run it
export interface LabSchema {
  name: string;
  signal_in_columns: string[];
  outputs: string[];
  modified: number;
  valid: boolean;
  missing: string[];
  circular: string[]; // the missing signals that only a loop of labs could give
  is_template: boolean;
  template_inputs: string[];
  template_outputs: string[];
  // signals that rotation and translation nodes name
  frame_columns?: string[];
  // saved templates the lab holds as nodes
  templates?: string[];
  // changes whenever the saved lab does
  revision?: string;
  // what the lab's Note nodes say
  notes?: string[];
}

// whether the lab list's search box finds a lab: by its name or by anything its notes say
export function labMatches(lab: Pick<LabSchema, "name" | "notes">, query: string): boolean {
  const q = query.toLowerCase();
  return lab.name.toLowerCase().includes(q) || (lab.notes ?? []).some((note) => note.toLowerCase().includes(q));
}

// the lab and output a column such as `Lab/folder/name/output` comes from
export function sourceLab(column: string): { lab: string; output: string } | null {
  if (!column.startsWith("Lab/")) return null;
  // lab names may contain '/' (nested folders), so split from the right
  const rest = column.slice(4);
  const split = rest.lastIndexOf("/");
  return split > 0 ? { lab: rest.slice(0, split), output: rest.slice(split + 1) } : null;
}

export function labUrl(name: string): string {
  return `/mosaic/api/lab/${encodeNamePath(name)}`;
}

export function labFolderUrl(path: string): string {
  return `/mosaic/api/lab-folder/${encodeNamePath(path)}`;
}

// what a new lab is saved with
export const EMPTY_LAB = { last_node_id: 0, last_link_id: 0, nodes: [], links: [] };

// what the server sends for a lab, before this trial has decided if it can run
export type RawLabSchema = Omit<LabSchema, "valid" | "missing" | "circular">;

// `reads` maps each lab to the labs it reads. `order` has every lab after those it reads, and `looped` holds the ones
// in a loop or reading one that is, which can never run
export function dependencyOrder(reads: ReadonlyMap<string, readonly string[]>): {
  order: string[];
  looped: Set<string>;
} {
  const order: string[] = [];
  const looped = new Set<string>();
  const state = new Map<string, "open" | "done">();
  for (const root of reads.keys()) {
    if (state.has(root)) continue;
    state.set(root, "open");
    // a stack of our own, since a long chain would overflow the call stack
    const stack = [{ name: root, next: 0 }];
    while (stack.length) {
      const top = stack[stack.length - 1]!;
      const source = reads.get(top.name)![top.next++];
      if (source === undefined) {
        stack.pop();
        state.set(top.name, "done");
        order.push(top.name);
        const parent = stack[stack.length - 1];
        if (parent && looped.has(top.name)) looped.add(parent.name);
      } else if (reads.has(source)) {
        const seen = state.get(source);
        if (seen === undefined) {
          state.set(source, "open");
          stack.push({ name: source, next: 0 });
        } else if (seen === "open" || looped.has(source)) {
          looped.add(top.name);
        }
      }
    }
  }
  return { order, looped };
}

// the missing signals that come from a lab in a loop, or from `own`, the lab doing the reading
export function circularSignals(
  missing: readonly string[],
  schemas: readonly Pick<LabSchema, "name" | "circular">[],
  own: string,
): string[] {
  const looped = new Set(schemas.filter((s) => s.circular.length).map((s) => s.name));
  return missing.filter((c) => {
    const source = sourceLab(c)?.lab;
    return source !== undefined && (source === own || looped.has(source));
  });
}

// decides which labs this trial can run, and which columns exist once they
// have. A lab is valid when all its inputs are available, so each is tried after
// the labs it reads. Returns the labs with their `valid`, `missing` and
// `circular` filled in, and the trial's column list rebuilt from scratch (which
// drops stale entries from deleted labs).
export function resolveLabSchemas(
  all: RawLabSchema[],
  columns: string[],
): { schemas: LabSchema[]; columns: string[] } {
  // deduplicate and sort inputs/outputs for each lab.
  const schemas = all.map((lab) => ({
    ...lab,
    signal_in_columns: [...new Set(lab.signal_in_columns)].sort(byCodeUnit),
    outputs: [...new Set(lab.outputs)].sort(byCodeUnit),
    is_template: lab.is_template ?? false,
    template_inputs: lab.template_inputs ?? [],
    template_outputs: lab.template_outputs ?? [],
  }));
  const baseColumns = columns.filter((c) => !c.startsWith("Lab/"));
  const available = new Set(baseColumns);
  const validLabs = new Set<string>();
  const byName = new Map(schemas.map((lab) => [lab.name, lab]));
  const { order, looped } = dependencyOrder(
    new Map(schemas.map((lab) => [lab.name, lab.signal_in_columns.flatMap((c) => sourceLab(c)?.lab ?? [])])),
  );
  for (const name of order) {
    const lab = byName.get(name)!;
    if (lab.signal_in_columns.every((c) => available.has(c))) {
      validLabs.add(name);
      lab.outputs.forEach((o) => available.add(`Lab/${name}/${o}`));
    }
  }
  return {
    schemas: schemas.map((lab) => {
      const missing = lab.signal_in_columns.filter((c) => !available.has(c));
      return {
        ...lab,
        missing,
        circular: missing.filter((c) => looped.has(sourceLab(c)?.lab ?? "")),
        valid: validLabs.has(lab.name),
      };
    }),
    // rebuild virtual Lab columns from scratch - removes stale entries from deleted labs.
    columns: [...available].sort(byCodeUnit),
  };
}

interface SavedNode {
  id?: number;
  type?: string;
  properties?: { column?: unknown };
}

interface SavedGraph {
  nodes?: SavedNode[];
  links?: [number, number, number, number, ...unknown[]][];
}

// the nodes that are not Inspectors and do not feed only them, as `LabExecutor` runs a saved lab
function withoutInspectors({ nodes = [], links = [] }: SavedGraph): SavedNode[] {
  const feeds = new Map<number | undefined, number[]>();
  for (const [, from, , to] of links) feeds.set(from, [...(feeds.get(from) ?? []), to]);
  const dropped = new Set(nodes.filter((n) => n.type?.split("/").pop() === "inspector").map((n) => n.id));
  for (let more = dropped.size > 0; more; ) {
    more = false;
    for (const node of nodes) {
      if (!dropped.has(node.id) && feeds.get(node.id)?.every((to) => dropped.has(to))) {
        dropped.add(node.id);
        more = true;
      }
    }
  }
  return nodes.filter((n) => !dropped.has(n.id));
}

// the signals a graph's Signal In nodes read that are not among `columns`, by the rule that makes a saved lab invalid.
// none while the trial's columns are not known yet
export function missingSignals(graph: object | null, columns: readonly string[]): string[] {
  if (!columns.length) return [];
  const read = withoutInspectors((graph as SavedGraph | null) ?? {}).flatMap((n) => {
    const column = n.type?.split("/").pop() === "signal_in" ? n.properties?.column : undefined;
    return typeof column === "string" && column ? [column] : [];
  });
  const known = new Set(columns);
  return [...new Set(read)].filter((c) => !known.has(c)).sort(byCodeUnit);
}

export function makeBlankLabTab(): LabTab {
  return {
    id: newTabId(),
    name: "",
    graph: null,
    savedState: null,
    viewport: null,
    dirty: false,
  };
}

// a tab shows its lab's own name, with the folders only when another open lab has the same one
export function tabLabel(name: string, open: readonly string[]): string {
  const leaf = (path: string) => path.slice(path.lastIndexOf("/") + 1);
  return open.some((other) => other !== name && leaf(other) === leaf(name)) ? name : leaf(name);
}

// the first free name for a copy of a lab, in its folder. the server keeps 64 characters of a name, so a long one is
// cut for the suffix to fit
export function copyName(name: string, taken: readonly string[]): string {
  const leaf = name.lastIndexOf("/") + 1;
  for (let i = 1; ; i++) {
    const suffix = i === 1 ? "_copy" : `_copy_${i}`;
    const copy = name.slice(0, leaf) + name.slice(leaf, leaf + 64 - suffix.length) + suffix;
    if (!taken.includes(copy)) return copy;
  }
}

// a tab for a lab just fetched from the server
export function labTabFor(name: string, graph: object, revision?: string): LabTab {
  return {
    id: newTabId(),
    name,
    savedAs: name,
    revision,
    graph,
    savedState: null,
    viewport: null,
    dirty: false,
  };
}

// where a tab's graph is saved. over the lab it holds only while that is as the tab last saw it, and over any other
// only once that is agreed to, which the server asks for with a 409
export function labSaveUrl(name: string, holds?: string, revision?: string): string {
  if (holds !== name) return `${labUrl(name)}?create=true`;
  return revision ? `${labUrl(name)}?expect=${revision}` : labUrl(name);
}

export type SavedLabTab = LabTab & { savedAs: string };

// the tabs whose saved lab may no longer be what they read. one with edits and no revision to go by is left to its
// save, and one that is gone from the list was moved or deleted
export function tabsChangedElsewhere(tabs: LabTab[], schemas: LabSchema[]): SavedLabTab[] {
  const revisions = new Map(schemas.map((s) => [s.name, s.revision]));
  return tabs.filter((tab): tab is SavedLabTab => {
    if (tab.savedAs === undefined) return false;
    const now = revisions.get(tab.savedAs);
    return now !== undefined && now !== tab.revision && (tab.revision !== undefined || !tab.dirty);
  });
}

// gives a tab with no edits the lab as it is saved now
export function reloadLabTab(tab: LabTab, graph: object, revision?: string): void {
  tab.graph = graph;
  tab.revision = revision;
  tab.savedState = null;
  tab.dirty = false;
}

// a move rewrites the references in saved labs, which their tabs follow on their own, so a tab that was in step with
// one stays in step
export function followRewrites(tabs: LabTab[], revisions: Record<string, [string, string]>): void {
  for (const tab of tabs) {
    const rewrite = tab.savedAs === undefined ? undefined : revisions[tab.savedAs];
    if (rewrite && tab.revision === rewrite[0]) tab.revision = rewrite[1];
  }
}

// compute the transitive closure of labs whose outputs may now be stale: the
// saved lab itself, plus any lab that (directly or transitively) reads from it.
export function staleLabs(schemas: LabSchema[], saved: string): Set<string> {
  const dependents = new Map<string, string[]>();
  for (const lab of schemas) {
    for (const col of lab.signal_in_columns) {
      const src = sourceLab(col)?.lab;
      if (src) {
        if (!dependents.has(src)) dependents.set(src, []);
        dependents.get(src)!.push(lab.name);
      }
    }
  }
  const toInvalidate = new Set<string>([saved]);
  const bfsQueue = [saved];
  while (bfsQueue.length > 0) {
    const cur = bfsQueue.shift()!;
    for (const dep of dependents.get(cur) ?? []) {
      if (!toInvalidate.has(dep)) {
        toInvalidate.add(dep);
        bfsQueue.push(dep);
      }
    }
  }
  return toInvalidate;
}

// the data cache without the entries of the given labs' outputs, and whether
// anything was dropped; the given cache is not changed
export function evictLabData(
  data: Record<string, number[]> | null,
  labs: Set<string>,
): { data: Record<string, number[]>; evicted: boolean } {
  const newData = { ...(data ?? {}) };
  let evicted = false;
  for (const labName of labs) {
    const prefix = `Lab/${labName}/`;
    for (const key of Object.keys(newData)) {
      if (key.startsWith(prefix)) {
        delete newData[key];
        evicted = true;
      }
    }
  }
  return { data: newData, evicted };
}

// the plotted columns (y-axes, then the x-axis) that belong to one of the
// given labs and are missing from the data cache, so need fetching again
export function evictedPlottedColumns(
  yAxisCols: string[],
  xAxisCol: string,
  labs: Set<string>,
  data: Record<string, number[]> | null,
): string[] {
  return [...yAxisCols, xAxisCol].filter((c) => {
    for (const labName of labs) {
      if (
        c.startsWith(`Lab/${labName}/`) &&
        !Object.prototype.hasOwnProperty.call(data ?? {}, c)
      )
        return true;
    }
    return false;
  });
}
