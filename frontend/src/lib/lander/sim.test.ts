// @vitest-environment happy-dom
import { describe, expect, it } from "vitest";

import { CRAFT } from "./craft";
import { addResult, loadRecord, saveRecord } from "./record";
import { course, Flight, FUEL, judge, type Mujoco, PER_SECOND, REST, SPAN, windAt } from "./sim";
import { WORLDS } from "./worlds";

it("has a lander of its own for every world", () => {
  expect(Object.keys(CRAFT).sort()).toEqual(WORLDS.map((w) => w.name).sort());
  expect(new Set(Object.values(CRAFT).map((c) => c.body)).size).toBe(WORLDS.length);
});

describe("a day's course", () => {
  it.each(WORLDS)("is the same for everyone on $name, with a flat pad", (world) => {
    const a = course(world, "2027-01-01");
    expect(course(world, "2027-01-01")).toEqual(a);
    expect(course(world, "2027-01-02")).not.toEqual(a);
    const step = (2 * SPAN) / (a.ground.length - 1);
    const onPad = a.ground.filter((_, i) => Math.abs(-SPAN + i * step - a.pad.x) <= a.pad.half);
    expect(onPad.length).toBeGreaterThan(3);
    expect(new Set(onPad)).toEqual(new Set([a.pad.z]));
    // a pad under a lake could not be landed on
    expect(a.pad.z).toBeGreaterThan(world.liquid ?? -1);
  });

  it.each(WORLDS)("gusts the same way for everyone on $name, within the briefed limit", (world) => {
    const flight = () => {
      const day = course(world, "2027-01-01");
      return Array.from({ length: 600 }, (_, i) => windAt(world, day, i / 10));
    };
    expect(flight()).toEqual(flight());
    expect(Math.max(...flight().map(Math.abs))).toBeLessThanOrEqual(world.wind * 1.5);
    if (world.wind) expect(new Set(flight()).size).toBeGreaterThan(100);
  });
});

describe("judging a touchdown", () => {
  const good = { vertical: 1, horizontal: 0.2, tilt: 2, offset: 2 };

  it("scores one within every limit", () => {
    const verdict = judge(good, 7, FUEL / 2, 40);
    expect(verdict.outcome).toBe("Succeeded");
    expect(verdict.score).toBeGreaterThan(judge(good, 7, FUEL / 4, 40).score);
    expect(verdict.points.reduce((sum, [, points]) => sum + points, 0)).toBe(verdict.score);
  });

  it("takes points for every second, however long the flight", () => {
    const after = (time: number) => judge(good, 7, FUEL / 2, time).score;
    expect(after(20) - after(21)).toBe(PER_SECOND);
    expect(after(90) - after(91)).toBe(PER_SECOND);
  });

  it.each([{ vertical: 6 }, { horizontal: 2 }, { tilt: 20 }, { offset: 9 }])("fails the requirement missed by %o", (miss) => {
    const verdict = judge({ ...good, ...miss }, 7, FUEL, 30);
    expect(verdict).toMatchObject({ outcome: "Failed requirements", score: 0 });
    expect(verdict.checks.filter((c) => !c.passed)).toHaveLength(1);
  });
});

describe("touchdown speeds", () => {
  const moon = WORLDS.find((w) => w.name === "Moon")!;
  const day = course(moon, "2027-01-01");

  // flies an engine that only replays `frames`: the sideways speed, how high the feet are, and whether they touch
  function replay(frames: [vx: number, up: number, touching: boolean][]): string {
    let at = 0;
    class Data {
      qpos = new Float64Array(3);
      qvel = new Float64Array(3);
      ctrl = new Float64Array(2);
      qfrc_applied = new Float64Array(3);
      sensordata = new Float64Array(3);
      delete(): void {}
    }
    const engine: Mujoco = {
      MjModel: {
        from_xml_string: () => ({
          hfield_data: new Float32Array(2 * day.ground.length),
          opt: { gravity: new Float64Array(3), density: 0, wind: new Float64Array(3) },
          delete: () => {},
        }),
      },
      MjData: Data,
      mj_step: (_, data) => {
        // the last frame holds, so that the lander comes to rest on it
        const [vx, up, touching] = frames[Math.min(at++, frames.length - 1)]!;
        data.qpos.set([day.pad.x, day.pad.z + REST + up, 0]);
        data.qvel.set([vx, 0, 0]);
        data.sensordata.set([0, Number(touching), Number(touching)]);
      },
    };
    const flight = new Flight(engine, moon, day);
    for (let i = 0; i < 1000 && !flight.verdict; i++) flight.step(false, 0);
    return flight.verdict!.checks.find((c) => c.name === "Horizontal speed")!.value;
  }

  // the speed judged is the one going into the step that finds the contact
  const arrive: [number, number, boolean][] = [[0.2, 2, false], [0.2, 0, true]];

  it("ignores the swing of a bounce", () => {
    expect(replay([...arrive, [1.5, 0.2, false], [1.5, 0, true], [0, 0, true]])).toBe("0.20 m/s");
  });

  it("counts coming down again from a hop", () => {
    expect(replay([...arrive, [1.5, 3, false], [1.5, 0, true], [0, 0, true]])).toBe("1.50 m/s");
  });
});

describe("the logbook", () => {
  it("keeps today's bests and starts over the next day", () => {
    const record = loadRecord("2027-01-01");
    record.trials = 3;
    addResult(record, "Moon", 500, 40);
    addResult(record, "Moon", 400, 30);
    saveRecord(record);
    expect(loadRecord("2027-01-01").best.Moon).toEqual({ score: 500, time: 30 });
    expect(loadRecord("2027-01-02")).toMatchObject({ trials: 0, best: {} });
  });
});
