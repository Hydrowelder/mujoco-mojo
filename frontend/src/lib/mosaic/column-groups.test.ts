// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

import { describe, expect, it } from "vitest";

import type { CorrelationColumn } from "../../models";
import { categoryFacet, categoryGroups, paretoGroups, sortGroups } from "./column-groups";

const column = (name: string, kind: CorrelationColumn["kind"], category?: string): CorrelationColumn => ({
  key: `${kind}:${name}`,
  kind,
  name,
  label: name,
  category: category ?? null,
  unit: null,
  lower: null,
  upper: null,
});

const columns = [
  column("loose", "input", "uncategorized"),
  column("mass", "input", "body"),
  column("gain", "input", "control"),
  column("inertia", "input", "body"),
  column("bare", "input"),
  column("peak", "metric"),
  column("arrives", "requirement"),
];

const listed = (groups: ReturnType<typeof categoryGroups>) =>
  groups.map((group) => [group.label, group.columns.map((c) => c.name)]);

describe("the headings of a picker", () => {
  it("lists inputs by category as each first appears, with the uncategorized last", () => {
    expect(listed(categoryGroups(columns.filter((c) => c.kind === "input")))).toEqual([
      ["body", ["mass", "inertia"]],
      ["control", ["gain"]],
      ["Uncategorized", ["loose", "bare"]],
    ]);
  });

  it("puts the metrics after the inputs to sort by, and leaves the requirements out", () => {
    expect(sortGroups(columns).map((group) => group.label)).toEqual(["body", "control", "Uncategorized", "Metrics"]);
    expect(sortGroups(columns.filter((c) => c.kind !== "metric")).map((group) => group.label)).not.toContain("Metrics");
  });

  it("puts the metrics first for the Pareto front, then the inputs by category", () => {
    const metrics = columns.filter((c) => c.kind === "metric");
    const inputs = columns.filter((c) => c.kind === "input");
    expect(paretoGroups(metrics, inputs).map((group) => group.label)).toEqual([
      "Metrics",
      "body",
      "control",
      "Uncategorized",
    ]);
  });

  it("offers no Pareto axes without a metric", () => {
    expect(paretoGroups([], columns.filter((c) => c.kind === "input"))).toEqual([]);
  });
});

describe("narrowing the inputs to categories", () => {
  const inputs = columns.filter((c) => c.kind === "input");
  const kept = (choice: string[] | null) => categoryFacet(inputs, choice).inputs.map((c) => c.name);

  it("counts the inputs under each heading", () => {
    const facet = categoryFacet(inputs, null);
    expect(facet.options).toEqual(["body", "control", "Uncategorized"]);
    expect(facet.counts).toEqual({ body: 2, control: 1, Uncategorized: 2 });
  });

  it("keeps the inputs of every category picked, in the order given", () => {
    expect(kept(null)).toEqual(["loose", "mass", "gain", "inertia", "bare"]);
    expect(kept(["body", "Uncategorized"])).toEqual(["loose", "mass", "inertia", "bare"]);
    expect(kept([])).toEqual([]);
  });

  it("passes over categories saved from another job", () => {
    expect(categoryFacet(inputs, ["control", "wing"]).picked).toEqual(["control"]);
    expect(categoryFacet(inputs, ["wing"]).picked).toBeNull();
    expect(categoryFacet(inputs, ["body", "control", "Uncategorized", "wing"]).picked).toBeNull();
  });

  it("narrows nothing where there is only one category", () => {
    const body = inputs.filter((c) => c.category === "body");
    expect(categoryFacet(body, []).picked).toBeNull();
    expect(categoryFacet(body, []).inputs).toEqual(body);
  });
});
