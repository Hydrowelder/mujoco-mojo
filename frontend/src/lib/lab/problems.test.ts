// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

import { describe, expect, it } from "vitest";

import type { LabSchema } from "./schemas";
import { problemKey } from "./problems";

const graph = (column: string, pos: number[] = [0, 0], link: number | null = 1) => ({
  nodes: [{ id: 1, type: "Signal/signal_in", pos, properties: { column }, inputs: [{ link }] }],
  links: [[1, 1, 0, 2, 0, "series"]],
});

const schema = (name: string, revision: string) => ({ name, revision }) as LabSchema;

describe("problemKey", () => {
  const key = problemKey(graph("a"), "trial_000", [schema("x", "1")]);

  it("is the same after a node is only moved", () => {
    expect(problemKey(graph("a", [50, 60]), "trial_000", [schema("x", "1")])).toBe(key);
  });

  it("changes when a node is bypassed", () => {
    const bypassed = graph("a");
    Object.assign(bypassed.nodes[0]!, { flags: { bypass: true } });
    expect(problemKey(bypassed, "trial_000", [schema("x", "1")])).not.toBe(key);
  });

  it("changes when an input is renamed", () => {
    const renamed = graph("a");
    Object.assign(renamed.nodes[0]!.inputs[0]!, { label: "speed" });
    expect(problemKey(renamed, "trial_000", [schema("x", "1")])).not.toBe(key);
  });

  it("changes with a setting, the wiring, the trial or a saved lab", () => {
    for (const other of [
      problemKey(graph("b"), "trial_000", [schema("x", "1")]),
      problemKey(graph("a", [0, 0], null), "trial_000", [schema("x", "1")]),
      problemKey(graph("a"), "trial_001", [schema("x", "1")]),
      problemKey(graph("a"), "trial_000", [schema("x", "2")]),
    ]) {
      expect(other).not.toBe(key);
    }
  });
});
