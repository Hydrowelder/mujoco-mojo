// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

import { describe, expect, it } from "vitest";

import { countryOf } from "./biomes";
import { drawScatter } from "./scatter";
import { viewAt } from "./scenery";
import { course, groundAt } from "./sim";
import { WORLDS } from "./worlds";

// where things are put on the screen, and any call a canvas would refuse
function fakeContext() {
  const places: [number, number][] = [];
  const bad: string[] = [];
  const set: Record<string, unknown> = {};
  const ctx = new Proxy(set, {
    get: (set, name: string) =>
      set[name] ??
      ((...args: unknown[]) => {
        if (args.some((arg) => typeof arg === "number" && !Number.isFinite(arg))) bad.push(name);
        if (name === "ellipse" && ((args[2] as number) < 0 || (args[3] as number) < 0)) bad.push("a negative radius");
        if (name === "translate") places.push(args as [number, number]);
      }),
  });
  return { ctx: ctx as unknown as CanvasRenderingContext2D, places, bad };
}

describe.each(WORLDS)("what stands on $name", (world) => {
  const day = course(world, "2027-01-01");
  const ground = (x: number): number => groundAt(day, x);
  const drawn = (middle: number, slid = 0) => {
    const through = fakeContext();
    const view = viewAt(1600, 900, middle, day.pad.z, 150);
    drawScatter(through.ctx, world.name, view, (x) => ground(x + slid), day.pad, world.liquid, slid);
    return through;
  };

  it("leaves the pad clear, and draws nothing a canvas would refuse", () => {
    const { places, bad } = drawn(day.pad.x);
    expect(bad).toEqual([]);
    expect(places.length).toBeGreaterThan(10);
    // the pad is mid screen, at 6 px to the meter
    for (const [x] of places) expect(Math.abs(x - 800)).toBeGreaterThanOrEqual((day.pad.half + 4) * 6);
  });

  it("draws nothing a canvas would refuse in any of its biomes", () => {
    const country = countryOf(world.name, day.pad.x, day.period);
    const names = new Set<string>();
    const through = fakeContext();
    for (let away = 0; away < day.period; away += 200) {
      const view = viewAt(1600, 900, day.pad.x + away, day.pad.z, 150);
      drawScatter(through.ctx, world.name, view, ground, day.pad, world.liquid, 0, country);
      names.add(country(day.pad.x + away).name);
    }
    expect(names.size).toBeGreaterThanOrEqual(3);
    expect(through.bad).toEqual([]);
  });

  it("is the same a lap on", () => {
    const along = (middle: number): number[] => drawn(middle).places.map(([x]) => Math.round(x));
    const away = day.pad.x + 600;
    expect(along(away + day.period)).toEqual(along(away));
  });
});
