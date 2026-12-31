// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

import { describe, expect, it } from "vitest";

import { findNodes, kindOf, type FindableNode } from "./find";

function node(id: number, title: string, type: string, text = ""): FindableNode {
  return { id, title, type, text };
}

const NODES = [
  node(1, "Signal In", "Signal/signal_in", "Bodies/box1/xvelp:x"),
  node(2, "Signal In", "Signal/signal_in", "Bodies/box2/xvelp:x"),
  node(3, "Low Pass", "Smoothing/low_pass", "0.2"),
  node(4, "speed", "Signal/signal_out", "box speed m/s"),
  node(5, "Expression", "Arithmetic/expression", "a * 2 + b"),
];

const ids = (query: string): number[] => findNodes(NODES, query).map((n) => n.id);

describe("findNodes", () => {
  it("lists every node, in the order they were made, for an empty query", () => {
    expect(ids("  ")).toEqual([1, 2, 3, 4, 5]);
  });

  it("finds a node by its title", () => {
    expect(ids("low pass")).toEqual([3]);
    expect(ids("LOW_PASS")).toEqual([3]);
  });

  it("finds a node by what it is set to", () => {
    expect(ids("box2")).toEqual([2]);
    expect(ids("m/s")).toEqual([4]);
    expect(ids("a * 2")).toEqual([5]);
  });

  it("finds a renamed node by its kind", () => {
    expect(ids("signal out")).toEqual([4]);
  });

  it("needs every word, wherever each one is", () => {
    expect(ids("signal in xvelp")).toEqual([1, 2]);
    expect(ids("signal zzz")).toEqual([]);
  });

  it("puts the titles that start with the query first, then the rest of the titles, then the settings", () => {
    const found = findNodes(
      [node(1, "Speed", "Signal/signal_out"), node(2, "Wheel speed", "Signal/signal_out"), node(3, "A", "Signal/signal_in", "speed")],
      "speed",
    );

    expect(found.map((n) => n.id)).toEqual([1, 2, 3]);
  });
});

describe("kindOf", () => {
  it("is the type without its category, as words", () => {
    expect(kindOf("Smoothing/low_pass")).toBe("low pass");
    expect(kindOf("plain")).toBe("plain");
  });
});
