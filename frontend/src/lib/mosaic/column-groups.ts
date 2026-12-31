// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// the headings the Mosaic's pickers list its columns under

import type { CorrelationColumn } from "../../models";

export interface ColumnGroup {
  label: string;
  columns: CorrelationColumn[];
}

// the category of a distribution or named value whose author gave it none
const UNCATEGORIZED = "uncategorized";
const UNCATEGORIZED_LABEL = "Uncategorized";

// the inputs under their categories, in the order each category first appears, with the uncategorized ones last
export function categoryGroups(inputs: readonly CorrelationColumn[]): ColumnGroup[] {
  const groups = new Map<string, CorrelationColumn[]>();
  for (const column of inputs) {
    const category = column.category || UNCATEGORIZED;
    const label = category === UNCATEGORIZED ? UNCATEGORIZED_LABEL : category;
    const members = groups.get(label);
    if (members) members.push(column);
    else groups.set(label, [column]);
  }
  // a stable sort, so only the uncategorized group moves
  return [...groups]
    .map(([label, columns]) => ({ label, columns }))
    .sort((a, b) => Number(a.label === UNCATEGORIZED_LABEL) - Number(b.label === UNCATEGORIZED_LABEL));
}

// what the Pareto front can compare: the metrics, the score first, then the inputs under their categories
export function paretoGroups(
  metrics: readonly CorrelationColumn[],
  inputs: readonly CorrelationColumn[],
): ColumnGroup[] {
  if (metrics.length === 0) return [];
  return [{ label: "Metrics", columns: [...metrics] }, ...categoryGroups(inputs)];
}

export interface CategoryFacet {
  // the headings of `categoryGroups`, and how many inputs are under each
  options: string[];
  counts: Record<string, number>;
  // those picked, where null is all of them
  picked: string[] | null;
  // the inputs under the picked headings, in the order given
  inputs: CorrelationColumn[];
}

// narrows a list of inputs to the categories of `choice`, which may be saved from another job: categories this one
// lacks are passed over, and it is all of them when none are left or there is only one. an empty choice stays empty
export function categoryFacet(inputs: readonly CorrelationColumn[], choice: string[] | null): CategoryFacet {
  const groups = categoryGroups(inputs);
  const options = groups.map((group) => group.label);
  const counts = Object.fromEntries(groups.map((group) => [group.label, group.columns.length]));
  let picked = options.length > 1 ? choice : null;
  if (picked?.length) {
    const here = picked.filter((label) => options.includes(label));
    picked = here.length > 0 && here.length < options.length ? here : null;
  }
  const kept = new Set(
    groups.filter((g) => picked === null || picked.includes(g.label)).flatMap((g) => g.columns.map((c) => c.key)),
  );
  return { options, counts, picked, inputs: inputs.filter((column) => kept.has(column.key)) };
}

// what trials can be sorted by: the inputs under their categories, then the metrics
export function sortGroups(columns: readonly CorrelationColumn[]): ColumnGroup[] {
  const inputs = categoryGroups(columns.filter((column) => column.kind === "input"));
  const metrics = columns.filter((column) => column.kind === "metric");
  return metrics.length ? [...inputs, { label: "Metrics", columns: metrics }] : inputs;
}
