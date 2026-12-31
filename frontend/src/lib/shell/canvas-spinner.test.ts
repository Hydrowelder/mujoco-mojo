// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

import { describe, expect, it, vi } from "vitest";

import { drawSpinner } from "./canvas-spinner";

function fakeContext() {
  return {
    save: vi.fn(),
    restore: vi.fn(),
    beginPath: vi.fn(),
    arc: vi.fn(),
    stroke: vi.fn(),
    lineWidth: 0,
    strokeStyle: "",
  };
}

const draw = (ctx: ReturnType<typeof fakeContext>, width: number, height: number, now: number) =>
  drawSpinner(ctx as unknown as CanvasRenderingContext2D, { x: 10, y: 20, width, height }, "faint", "bright", now);

describe("drawSpinner", () => {
  it("draws the ring and a quarter of it in the middle of the box", () => {
    const ctx = fakeContext();
    draw(ctx, 200, 100, 0);
    expect(ctx.arc.mock.calls[0]).toEqual([110, 70, 22, 0, 2 * Math.PI]);
    const [, , , start, end] = ctx.arc.mock.calls[1] as number[];
    expect(start).toBeCloseTo((-3 * Math.PI) / 4);
    expect(end! - start!).toBeCloseTo(Math.PI / 2);
  });

  it("turns once a second", () => {
    const ctx = fakeContext();
    draw(ctx, 200, 100, 250);
    draw(ctx, 200, 100, 1250);
    const starts = [1, 3].map((i) => (ctx.arc.mock.calls[i] as number[])[3]!);
    expect(starts[0]).toBeCloseTo(-Math.PI / 4);
    expect(starts[1]).toBeCloseTo(starts[0]!);
  });

  it("shrinks to fit a small box", () => {
    const ctx = fakeContext();
    draw(ctx, 40, 100, 0);
    expect((ctx.arc.mock.calls[0] as number[])[2]).toBe(10);
  });

  it("draws nothing in a box with no room", () => {
    const ctx = fakeContext();
    draw(ctx, 0, 100, 0);
    expect(ctx.arc).not.toHaveBeenCalled();
  });
});
