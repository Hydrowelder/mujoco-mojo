// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

import { describe, expect, it } from "vitest";

import { canopy, coefficients, stagnation, type Capsule } from "./aero";

const sphereCone = (cone: number, nose: number, trim = 0): Capsule => ({ diameter: 1, cone, nose, trim, gamma: 1.4 });
const peak = stagnation(25, 1.4);

describe("a capsule's coefficients", () => {
  it("has the stagnation pressure of a strong normal shock", () => {
    expect(stagnation(1000, 1.4)).toBeCloseTo(1.839, 3);
  });

  it("drags half the peak as a hemisphere, and the peak times the sine of its half angle squared as a sharp cone", () => {
    expect(coefficients(sphereCone(0.001, 1)).drag).toBeCloseTo(peak / 2, 3);
    expect(coefficients(sphereCone(30, 1e-6)).drag).toBeCloseTo(peak / 4, 3);
  });

  it("makes no lift head on, and Curiosity's at its trim", () => {
    expect(coefficients(sphereCone(70, 0.5)).lift).toBeCloseTo(0, 6);
    const { drag, lift } = coefficients({ ...sphereCone(70, 0.5, 16), gamma: 1.3 });
    expect(drag).toBeCloseTo(1.5, 1);
    expect(lift / drag).toBeCloseTo(0.247, 2);
  });
});

it("drags least by a canopy at the speed of sound", () => {
  expect(canopy(0.2)).toBe(0.61);
  expect(canopy(1)).toBe(0.37);
  expect(canopy(1.7)).toBeCloseTo(0.5425);
  expect(canopy(5)).toBe(0.38);
});
