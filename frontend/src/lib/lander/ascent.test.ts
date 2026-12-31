// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

import { describe, expect, it } from "vitest";

import { Ascent, coast, mach, ORBITAL, SPACE, SPIN, STAGES, TO_THE_MOON } from "./ascent";

// flies a climb, leaning toward the angle `plan` gives for each moment, and staging `late` s after a stage runs out
function climb(plan: [from: number, degrees: number][], late = 0.1): Ascent {
  const ascent = new Ascent();
  let empty = 0;
  while (!ascent.over && ascent.clock < 400) {
    empty = ascent.spent ? empty + 0.05 : 0;
    if (empty > late) ascent.separate();
    const want = (plan.filter(([from]) => ascent.clock >= from).at(-1)?.[1] ?? 0) * (Math.PI / 180);
    ascent.step(0.05, Math.abs(want - ascent.pitch) < 0.01 ? 0 : Math.sign(want - ascent.pitch));
  }
  return ascent;
}

// leans over a little at a time, which keeps it climbing as it speeds up
const GENTLE: [number, number][] = [[4, 10], [9, 25], [15, 40], [22, 55], [30, 70], [50, 80], [65, 90]];

describe("the Saturn V", () => {
  it("weighs what the real one did, and lifts off", () => {
    const ascent = new Ascent();
    expect(ascent.mass).toBeGreaterThan(2.8e6);
    expect(ascent.mass).toBeLessThan(2.97e6);
    ascent.step(0.5, 0);
    expect(ascent.thrust / ascent.mass).toBeGreaterThan(9.81);
    expect(ascent.h).toBeGreaterThan(0);
  });

  it("gets lighter as it burns, and by a whole stage when one is dropped", () => {
    const ascent = new Ascent();
    const full = ascent.mass;
    ascent.step(1, 0);
    expect(ascent.mass).toBeLessThan(full);
    const before = ascent.mass;
    const left = ascent.propellant;
    expect(ascent.separate()).toBe(true);
    expect(before - ascent.mass).toBeCloseTo(STAGES[0]!.dry + left + 4200);
    // it has no fourth stage
    expect([ascent.separate(), ascent.separate()]).toEqual([true, false]);
  });

  it("reaches the Moon's speed when flown well, and does worse laid over at once", () => {
    const gentle = climb(GENTLE);
    expect(gentle.crashed).toBe(false);
    expect(gentle.vx).toBeGreaterThan(ORBITAL);
    expect(gentle.vx).toBeGreaterThan(0.93 * TO_THE_MOON);
    expect(climb([[0.5, 45]]).vx).toBeLessThan(gentle.vx - 2000);
    // it starts with the Earth's spin, and climbing straight up trades some of that away
    expect(new Ascent().vx).toBe(SPIN);
    expect(climb([]).vx).toBeLessThan(SPIN);
  });

  it("falls when laid flat on leaving the pad, and when a spent stage is never dropped", () => {
    expect(climb([[0.2, 90]]).crashed).toBe(true);
    const kept = climb([[2, 20]], Infinity);
    expect(kept).toMatchObject({ crashed: true, stage: 0 });
  });

  it("takes about a minute and a half", () => {
    const { clock } = climb(GENTLE);
    expect(clock).toBeGreaterThan(60);
    expect(clock).toBeLessThan(120);
  });
});

describe("the speed of sound", () => {
  it("is slower up where it is cold, and counts only speed through the air", () => {
    expect(mach({ h: 0, vx: SPIN, vz: 0 })).toBe(0);
    expect(mach({ h: 0, vx: SPIN, vz: 340 })).toBeCloseTo(1);
    expect(mach({ h: 15_000, vx: SPIN + 295, vz: 0 })).toBeCloseTo(1);
    expect(mach({ h: 5_500, vx: SPIN, vz: 317.5 })).toBeCloseTo(1);
    expect(mach({ h: 300_000, vx: SPIN, vz: 274 })).toBeCloseTo(1);
  });
});

describe("coasting with the engines off", () => {
  const UP = 185_000; // m

  it("stays up at orbital speed, and leaves at more than escape speed", () => {
    const round = coast({ h: UP, vx: 7793, vz: 0 });
    expect(round.lowest).toBeGreaterThan(SPACE);
    expect(round).toMatchObject({ escapes: false, falls: undefined });
    expect(round.path[0]![1]).toBeCloseTo(UP);
    expect(coast({ h: UP, vx: 12_000, vz: 0 }).escapes).toBe(true);
  });

  it("goes from an ellipse through a parabola to a hyperbola as it speeds up", () => {
    const escape = Math.sqrt((2 * 9.80665 * 6.371e6 ** 2) / (6.371e6 + UP));
    const [slower, faster, gone] = [0.95, 1, 1.2].map((share) => coast({ h: UP, vx: share * escape, vz: 0 }));
    // an ellipse comes back around, and the others never do
    expect(slower!.highest).toBeLessThan(Infinity);
    expect(slower!.path.at(-1)![0]).toBeCloseTo(2 * Math.PI);
    expect(faster!.highest).toBeGreaterThan(1e12);
    expect(gone!.highest).toBe(Infinity);
    for (const open of [faster!, gone!]) expect(open.path.at(-1)![0]).toBeLessThan(Math.PI);
  });

  // the same path flown a step at a time, until it stops climbing or stops falling, s
  function turns(h: number, vx: number, vz: number): number {
    let [r, across, up, t] = [6.371e6 + h, vx, vz, 0];
    for (const dt = 0.02; up * vz > 0; t += dt) {
      up += (across ** 2 / r - (9.80665 * 6.371e6 ** 2) / r ** 2) * dt;
      across -= ((across * up) / r) * dt;
      r += up * dt;
    }
    return t;
  }

  it.each([
    ["short of orbit and climbing", 100_000, 3000, 1000, "toApogee"],
    ["in orbit and climbing", 200_000, 8000, 100, "toApogee"],
    ["in orbit and falling", 200_000, 8000, -100, "toPerigee"],
    ["escaping, on the way in", 400_000, 11_500, -1000, "toPerigee"],
  ] as const)("says how long until it turns, %s", (_, h, vx, vz, which) => {
    expect(coast({ h, vx, vz })[which]! / turns(h, vx, vz)).toBeCloseTo(1, 2);
  });

  it("gives no time for what it will not reach", () => {
    // the low point of a path short of orbit is under the ground, and past its top it only comes down
    expect(coast({ h: 100_000, vx: 3000, vz: 1000 }).toPerigee).toBeUndefined();
    expect(coast({ h: 100_000, vx: 3000, vz: -1000 }).toApogee).toBeUndefined();
    const gone = coast({ h: 400_000, vx: 11_500, vz: 1000 });
    expect([gone.toApogee, gone.toPerigee]).toEqual([undefined, undefined]);
  });

  it("falls from rest in about the time a stone would take, to the ground", () => {
    const { falls, path } = coast({ h: SPACE, vx: 0, vz: 0 });
    // sqrt(2h/g), with g as it is up there
    expect(falls).toBeGreaterThan(140);
    expect(falls).toBeLessThan(150);
    expect(path.at(-1)![1]).toBeCloseTo(0, -2);
  });
});
