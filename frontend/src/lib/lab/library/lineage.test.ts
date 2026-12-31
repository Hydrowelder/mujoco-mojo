// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// which labs a lab is built from and which are built on it (lib/lab/library/lineage.ts)

import { describe, expect, it } from "vitest";

import { sourceLab, type LabSchema } from "../schemas";
import { builtFrom, graphRefs, lineageNote, usedBy, type LineageRow } from "./lineage";

function lab(name: string, reads: string[] = [], extra: Partial<LabSchema> = {}): LabSchema {
  return {
    name,
    signal_in_columns: reads,
    outputs: ["out"],
    modified: 0,
    valid: true,
    missing: [],
    circular: [],
    is_template: false,
    template_inputs: [],
    template_outputs: [],
    ...extra,
  };
}

const graph = (...nodes: [string, Record<string, unknown>][]) => ({
  nodes: nodes.map(([type, properties]) => ({ type, properties })),
});

const reads = (column: string) => graph(["Signal/signal_in", { column }]);

const drawn = (rows: LineageRow[]) => rows.map((row) => `${"  ".repeat(row.depth)}${row.name} ${lineageNote(row)}`);

describe("sourceLab", () => {
  it("splits a lab column at its last slash", () => {
    expect(sourceLab("Lab/arm/tip/speed")).toEqual({ lab: "arm/tip", output: "speed" });
    expect(sourceLab("Bodies/box1/xpos:x")).toBeNull();
    expect(sourceLab("Lab/nothing")).toBeNull();
  });
});

describe("graphRefs", () => {
  it("takes signal inputs, frames and templates", () => {
    const refs = graphRefs(
      graph(
        ["Signal/signal_in", { column: "time" }],
        ["Vector/rotation", { quat_col: "Lab/a/q", origin_col: "" }],
        ["Template/template_ref", { name: "smooth" }],
        ["Template/template_ref", { name: "" }],
        ["Signal/signal_out", { label: "x" }],
      ),
    );

    expect(refs).toEqual({ columns: ["time", "Lab/a/q"], templates: ["smooth"] });
    expect(graphRefs(null)).toEqual({ columns: [], templates: [] });
  });
});

describe("builtFrom", () => {
  const schemas = [
    lab("speed", ["Lab/smooth/out", "time"], { templates: ["offset"] }),
    lab("smooth", ["Bodies/box1/xpos:x"]),
    lab("offset", [], { is_template: true }),
  ];

  it("draws what the lab reads and holds, and theirs in turn", () => {
    expect(drawn(builtFrom("top", reads("Lab/speed/out"), schemas))).toEqual([
      "speed out",
      "  offset template",
      "  smooth out",
    ]);
  });

  it("reads the open graph rather than the saved file", () => {
    expect(drawn(builtFrom("speed", reads("time"), schemas))).toEqual([]);
  });

  it("marks a lab that is not saved or cannot run", () => {
    const rows = builtFrom("top", graph(["Signal/signal_in", { column: "Lab/gone/out" }]), schemas);
    expect(drawn(rows)).toEqual(["gone out · not saved"]);

    const broken = [lab("broken", [], { valid: false })];
    expect(drawn(builtFrom("top", reads("Lab/broken/out"), broken))).toEqual(["broken out · can't run on this trial"]);
  });

  it("stops at a loop", () => {
    const loop = [lab("a", ["Lab/b/out"]), lab("b", ["Lab/a/out"])];
    expect(drawn(builtFrom("a", reads("Lab/b/out"), loop))).toEqual(["b out", "  a out · loops back"]);
  });

  it("draws a shared source's own tree once", () => {
    const shared = [
      lab("left", ["Lab/base/out"]),
      lab("right", ["Lab/base/out"]),
      lab("base", ["Lab/root/out"]),
      lab("root"),
    ];
    const open = graph(["Signal/signal_in", { column: "Lab/left/out" }], ["Signal/signal_in", { column: "Lab/right/out" }]);

    expect(drawn(builtFrom("top", open, shared))).toEqual([
      "left out",
      "  base out",
      "    root out",
      "right out",
      "  base out · shown above",
    ]);
  });
});

describe("usedBy", () => {
  const schemas = [
    lab("base"),
    lab("speed", ["Lab/base/out"]),
    lab("energy", ["Lab/speed/out"]),
    lab("holder", [], { templates: ["base"] }),
  ];

  it("draws what reads or holds the lab, and what uses those", () => {
    expect(drawn(usedBy("base", schemas))).toEqual(["holder template", "speed out", "  energy out"]);
  });

  it("has nothing for an unnamed lab", () => {
    expect(usedBy("", schemas)).toEqual([]);
  });
});
