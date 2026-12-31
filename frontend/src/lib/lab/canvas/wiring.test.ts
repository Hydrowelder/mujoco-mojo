// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

import { describe, expect, it, vi } from "vitest";

import { wireNewNode, type WireNode } from "./wiring";

// a node that accepts a wire when both ends have the slot
function fakeNode(inputs: number, outputs: number, type?: string) {
  const node = {
    type,
    slots: inputs,
    connect: vi.fn((slot: number, target: WireNode, targetSlot: number) =>
      slot < outputs && targetSlot < (target as unknown as { slots: number }).slots ? {} : null,
    ),
  };
  return node;
}

const source = () => fakeNode(0, 2);
const sink = () => fakeNode(2, 0);

describe("wireNewNode", () => {
  it("puts a node added on a wire into it", () => {
    const [from, node, to] = [source(), fakeNode(1, 1), sink()];
    wireNewNode(node, { node: from, slot: 1 }, { node: to, slot: 1 });
    expect(from.connect).toHaveBeenCalledWith(1, node, 0);
    expect(node.connect).toHaveBeenCalledWith(0, to, 1);
  });

  it("leaves the wire alone for a node with no input", () => {
    const [from, node, to] = [source(), fakeNode(0, 1), sink()];
    wireNewNode(node, { node: from, slot: 0 }, { node: to, slot: 0 });
    expect(node.connect).not.toHaveBeenCalled();
  });

  it("taps a wire into an Inspector's signal, not its x axis", () => {
    const [from, node, to] = [source(), fakeNode(2, 0, "Display/inspector"), sink()];
    wireNewNode(node, { node: from, slot: 0 }, { node: to, slot: 0 });
    expect(from.connect).toHaveBeenCalledWith(0, node, 1);
  });

  it("wires a dragged wire's node to the one end it came from", () => {
    const [from, node, to] = [source(), fakeNode(1, 1), sink()];
    wireNewNode(node, { node: from, slot: 0 }, null);
    expect(node.connect).not.toHaveBeenCalled();
    wireNewNode(node, null, { node: to, slot: 1 });
    expect(node.connect).toHaveBeenCalledWith(0, to, 1);
  });
});
