// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

import { describe, expect, it } from "vitest";
import { far, shownDistance, shownHeight, shownSpeed } from "./scale";
import { CRASH, PROBE, startHeight } from "./sim";
import { WORLDS } from "./worlds";

describe("shown numbers", () => {
  it("are true for every speed a landing is judged by, and close to the ground", () => {
    for (const world of WORLDS) {
      for (const speed of [-PROBE.crash, -CRASH, -0.5, 0, 3]) expect(shownSpeed(world, speed)).toBe(speed);
      expect(shownHeight(world, 12, 8)).toBe(12);
      expect(shownDistance(world, 60)).toBe(60);
    }
  });

  it("read as the world's real ones where a flight starts", () => {
    for (const world of WORLDS) {
      expect(shownSpeed(world, world.orbit)).toBeCloseTo(world.real.speed);
      expect(shownSpeed(world, -world.orbit)).toBeCloseTo(-world.real.speed);
      expect(shownHeight(world, startHeight(world))).toBeCloseTo(world.real.height);
    }
  });

  it("grow with what they stand for", () => {
    const moon = WORLDS.find((world) => world.name === "Moon")!;
    for (let value = 1; value < 500; value++) {
      expect(shownSpeed(moon, value)).toBeGreaterThan(shownSpeed(moon, value - 1));
      expect(shownHeight(moon, value, -12)).toBeGreaterThan(shownHeight(moon, value - 1, -12));
    }
  });

  it("tell a height from the pad high up, whatever hill is below", () => {
    const moon = WORLDS.find((world) => world.name === "Moon")!;
    expect(shownHeight(moon, 130, -10)).toBeCloseTo(shownHeight(moon, 110, 10));
  });

  it("write long distances in kilometers", () => {
    expect([far(350), far(1300), far(37_800), far(1_000_000)]).toEqual(["350 m", "1,300 m", "38 km", "1,000 km"]);
  });
});
