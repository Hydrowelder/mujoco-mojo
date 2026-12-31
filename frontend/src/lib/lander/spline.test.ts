// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

import { describe, expect, it } from "vitest";

import { spline } from "./spline";

type Point = [number, number];

// each curve drawn, as where it starts, its two controls, and where it ends
function curves(points: Point[]): Point[][] {
  const drawn: Point[][] = [];
  let at: Point = [NaN, NaN];
  spline(
    {
      moveTo: (x, y) => void (at = [x, y]),
      bezierCurveTo: (ax, ay, bx, by, x, y) => {
        drawn.push([at, [ax, ay], [bx, by], [x, y]]);
        at = [x, y];
      },
    },
    points,
  );
  return drawn;
}

// whether one curve leaves the way the one before it arrived
function smooth(before: Point[], after: Point[]): boolean {
  const step = (from: Point, to: Point): Point => [to[0] - from[0], to[1] - from[1]];
  const [ax, ay] = step(before[2]!, before[3]!);
  const [bx, by] = step(after[0]!, after[1]!);
  return Math.abs(ax * by - ay * bx) < 1e-9 && ax * bx + ay * by > 0;
}

describe("a spline", () => {
  // unevenly spaced, as a forecast's points are
  const points: Point[] = [[0, 0], [40, 30], [42, 31], [100, 20]];

  it("passes through every point, turning no corner at any", () => {
    const drawn = curves(points);
    expect(drawn.map((c) => c[0])).toEqual(points.slice(0, -1));
    expect(drawn.map((c) => c[3])).toEqual(points.slice(1));
    expect(smooth(drawn[0]!, drawn[1]!)).toBe(true);
    expect(smooth(drawn[1]!, drawn[2]!)).toBe(true);
  });

  it("is as smooth where it closes on itself", () => {
    const drawn = curves([[10, 0], [0, 10], [-30, 0], [0, -10], [10, 0]]);
    expect(smooth(drawn.at(-1)!, drawn[0]!)).toBe(true);
  });

  it("draws nothing for no points, and no curve for one", () => {
    expect(curves([])).toEqual([]);
    expect(curves([[1, 2]])).toEqual([]);
  });
});
