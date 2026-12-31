// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// which labs a lab is built from and which are built on it, and the Signal Lab's dialog that shows both

import { sourceLab, type LabSchema } from "../schemas";
import { byCodeUnit } from "../../shared/sort";

// what a lab takes from elsewhere: the signals it reads and the templates it holds
export interface LineageRefs {
  columns: string[];
  templates: string[];
}

// how one lab uses another: the outputs it reads, and whether it holds it as a template
export interface LineageLink {
  outputs: string[];
  template: boolean;
}

// one line of a tree, drawn indented by its depth
export interface LineageRow extends LineageLink {
  name: string;
  depth: number;
  missing: boolean; // no saved lab has the name
  invalid: boolean; // saved, but this trial cannot run it
  loops: boolean; // already on the way down to this row
  repeated: boolean; // its own tree is drawn higher up
}

interface GraphNode {
  type?: string;
  properties?: Record<string, unknown>;
}

// the references of a graph as the canvas holds it, saved or not
export function graphRefs(graph: object | null): LineageRefs {
  const nodes = (graph as { nodes?: GraphNode[] } | null)?.nodes ?? [];
  const columns: string[] = [];
  const templates: string[] = [];
  for (const node of nodes) {
    const kind = node.type?.split("/").pop();
    const text = (key: string): string => {
      const value = node.properties?.[key];
      return typeof value === "string" ? value : "";
    };
    if (kind === "signal_in") columns.push(text("column"));
    else if (kind === "rotation" || kind === "translation") columns.push(text("quat_col"), text("origin_col"));
    else if (kind === "template_ref") templates.push(text("name"));
  }
  return { columns: columns.filter(Boolean), templates: templates.filter(Boolean) };
}

const schemaRefs = (schema: LabSchema): LineageRefs => ({
  columns: [...schema.signal_in_columns, ...(schema.frame_columns ?? [])],
  templates: schema.templates ?? [],
});

// the labs that the references lead to, each with how it is used
function links(refs: LineageRefs): Map<string, LineageLink> {
  const found = new Map<string, LineageLink>();
  const link = (name: string): LineageLink => {
    const made = found.get(name) ?? { outputs: [], template: false };
    found.set(name, made);
    return made;
  };
  for (const column of refs.columns) {
    const source = sourceLab(column);
    if (!source) continue;
    const { outputs } = link(source.lab);
    if (!outputs.includes(source.output)) outputs.push(source.output);
  }
  for (const name of refs.templates) link(name).template = true;
  return found;
}

function walk(
  root: string,
  next: (name: string) => Map<string, LineageLink>,
  saved: Map<string, LabSchema>,
): LineageRow[] {
  const rows: LineageRow[] = [];
  const path = new Set([root]);
  const drawn = new Set<string>();
  const visit = (name: string, depth: number): void => {
    for (const [other, link] of [...next(name)].sort(([a], [b]) => a.localeCompare(b))) {
      const schema = saved.get(other);
      const loops = path.has(other);
      // each lab's tree is drawn once, so labs that share sources cannot multiply the rows
      const repeated = !loops && drawn.has(other) && next(other).size > 0;
      rows.push({
        name: other,
        depth,
        outputs: [...link.outputs].sort(byCodeUnit),
        template: link.template,
        missing: !schema,
        invalid: !!schema && !schema.valid,
        loops,
        repeated,
      });
      if (loops || repeated) continue;
      drawn.add(other);
      path.add(other);
      visit(other, depth + 1);
      path.delete(other);
    }
  };
  visit(root, 0);
  return rows;
}

// the labs the open graph is built from, and theirs in turn
export function builtFrom(name: string, graph: object | null, schemas: LabSchema[]): LineageRow[] {
  const saved = new Map(schemas.map((schema) => [schema.name, schema]));
  const open = links(graphRefs(graph));
  return walk(
    name,
    (other) => {
      // the open graph may have changes its saved file lacks
      if (other === name) return open;
      const schema = saved.get(other);
      return schema ? links(schemaRefs(schema)) : new Map<string, LineageLink>();
    },
    saved,
  );
}

// the saved labs built on the named lab, and on those in turn
export function usedBy(name: string, schemas: LabSchema[]): LineageRow[] {
  if (!name) return [];
  const saved = new Map(schemas.map((schema) => [schema.name, schema]));
  const users = new Map<string, Map<string, LineageLink>>();
  for (const schema of schemas) {
    for (const [source, link] of links(schemaRefs(schema))) {
      const found = users.get(source) ?? new Map<string, LineageLink>();
      found.set(schema.name, link);
      users.set(source, found);
    }
  }
  return walk(name, (other) => users.get(other) ?? new Map<string, LineageLink>(), saved);
}

// what is said beside a row: how it is used, then anything wrong with it
export function lineageNote(row: LineageRow): string {
  const notes = [...row.outputs];
  if (row.template) notes.push("template");
  if (row.missing) notes.push("not saved");
  else if (row.invalid) notes.push("can't run on this trial");
  if (row.loops) notes.push("loops back");
  if (row.repeated) notes.push("shown above");
  return notes.join(" · ");
}

export function labLineage() {
  return {
    open: false,
    name: "",
    sources: [] as LineageRow[],
    users: [] as LineageRow[],
    note: lineageNote,

    init() {
      // the page's Escape handler runs first, so it asks the dialog to close itself
      window.mojoLabCloseLineage = () => {
        if (!this.open) return false;
        this.close();
        return true;
      };
    },

    show(name: string, graph: object | null, schemas: LabSchema[]) {
      this.name = name;
      this.sources = builtFrom(name, graph, schemas);
      this.users = usedBy(name, schemas);
      this.open = true;
    },

    close() {
      this.open = false;
    },
  };
}
