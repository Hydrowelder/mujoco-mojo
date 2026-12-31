// @vitest-environment happy-dom
import { describe, expect, it } from "vitest";

import { CRAFT } from "./craft";
import { addResult, loadRecord, saveRecord } from "./record";
import { CHUTE_SPEED, course, Flight, FUEL, groundAt, HOVER, judge, type Mujoco, PER_SECOND, REST, STEP, windAt, wrapped } from "./sim";
import { WORLDS, type World } from "./worlds";

// enough of MuJoCo to build a flight, whose lander is wherever `move` puts it each step
type Data = { qpos: Float64Array; qvel: Float64Array; ctrl: Float64Array; qfrc_applied: Float64Array; sensordata: Float64Array };

function engineFor(world: World, move: (data: Data) => void = () => {}): Mujoco {
  return {
    MjModel: {
      from_xml_string: () => ({
        hfield_data: new Float32Array(2 * course(world, "2027-01-01").ground.length),
        opt: { gravity: new Float64Array(3), density: 0, wind: new Float64Array(3) },
        body_mass: new Float64Array(2),
        body_inertia: new Float64Array(6),
        body_subtreemass: new Float64Array(2),
        delete: () => {},
      }),
    },
    MjData: class {
      qpos = new Float64Array(3);
      qvel = new Float64Array(3);
      ctrl = new Float64Array(2);
      qfrc_applied = new Float64Array(3);
      sensordata = new Float64Array(3);
      delete(): void {}
    },
    mj_step: (_, data) => move(data),
  };
}

const named = (name: string): World => WORLDS.find((w) => w.name === name)!;

it("has a lander of its own for every world", () => {
  expect(Object.keys(CRAFT).sort()).toEqual(WORLDS.map((w) => w.name).sort());
  expect(new Set(Object.values(CRAFT).map((c) => c.body)).size).toBe(WORLDS.length);
});

describe("a day's course", () => {
  it.each(WORLDS)("is the same for everyone on $name, with a flat pad", (world) => {
    const a = course(world, "2027-01-01");
    expect(course(world, "2027-01-01")).toEqual(a);
    expect(course(world, "2027-01-02")).not.toEqual(a);
    const step = (2 * a.span) / (a.ground.length - 1);
    const onPad = a.ground.filter((_, i) => Math.abs(-a.span + i * step - a.pad.x) <= a.pad.half);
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

describe("a flight's start", () => {
  it.each(WORLDS)("is in orbit about $name, well short of the pad and going right", (world) => {
    const day = course(world, "2027-01-01");
    const { period, start, pad } = day;
    for (const x of [-37, 0, 512]) expect(groundAt(day, x + period)).toBeCloseTo(groundAt(day, x));
    expect(start.vx).toBe(world.orbit);
    // the way ahead to the pad
    expect(wrapped(pad.x - start.x - period / 2, period) + period / 2).toBeGreaterThanOrEqual(1600);
    // above the air
    const flight = new Flight(engineFor(world), world, day);
    expect(flight.air).toBe(0);
    expect(flight.started).toBe(false);
    expect(flight.shelled).toBe(!!world.shell);
  });
});

describe("mass", () => {
  const burn = (name: string): [before: number, after: number] => {
    const flight = new Flight(engineFor(named(name)), named(name), course(named(name), "2027-01-01"));
    flight.cover = null;
    const before = flight.mass;
    for (let i = 0; i < 250; i++) flight.step(true, 0);
    return [before, flight.mass];
  };

  it.each(["Venus", "Earth", "Moon", "Mars", "Europa"])("burns away on %s", (name) => {
    const [before, after] = burn(name);
    expect(after).toBeLessThan(before);
  });

  it("stays as it is for Dragonfly, which flies on a battery", () => {
    const [before, after] = burn("Titan");
    expect(after).toBe(before);
  });
});

describe("the air", () => {
  const mars = named("Mars");
  const day = course(mars, "2027-01-01");

  it("thins by a factor of e every scale height", () => {
    let z = day.pad.z + mars.scaleHeight!;
    const flight = new Flight(engineFor(mars, (data) => data.qpos.set([0, z, 0])), mars, day);
    flight.step(true, 0);
    expect(flight.air).toBeCloseTo(1 / Math.E);
    z = day.pad.z;
    flight.step(false, 0);
    expect(flight.air).toBeCloseTo(1);
  });
});

describe("a heat shield", () => {
  const venus = named("Venus");
  const day = course(venus, "2027-01-01");

  it("comes off with a chute once slow enough, and the chute after it", () => {
    let vx = CHUTE_SPEED + 1;
    const flight = new Flight(engineFor(venus, (data) => data.qvel.set([vx, 0, 0])), venus, day);
    flight.step(false, 0);
    expect(flight.act()).toBeNull();
    expect(flight.cover).toBe("shell");
    vx = CHUTE_SPEED - 1;
    flight.step(false, 0);
    expect(flight.act()).toBe("chute");
    expect(flight.shed!.vx).toBe(vx);
    // the heat shield is half of what it arrived in
    expect(flight.mass).toBe(venus.mass + venus.shell!.mass / 2);
    expect(flight.act()).toBe("cut");
    expect(flight.cover).toBeNull();
    expect(flight.mass).toBe(venus.mass);
  });

  it("banks with the turn keys, from lift aside to all up or all down", () => {
    const flight = new Flight(engineFor(venus), venus, day);
    expect(flight.bank).toBeCloseTo(Math.PI / 2);
    for (let i = 0; i < 2 / STEP; i++) flight.step(false, 1);
    expect(flight.bank).toBe(0);
    for (let i = 0; i < 4 / STEP; i++) flight.step(false, -1);
    expect(flight.bank).toBeCloseTo(Math.PI);
  });

  it("lifts up or down as it is banked", () => {
    const lift = (bank: number): number => {
      let pushed: Float64Array | undefined;
      const flight = new Flight(engineFor(venus, (data) => {
        data.qvel.set([100, 0, 0]);
        pushed = data.qfrc_applied;
      }), venus, day);
      flight.bank = bank;
      // the air is felt from the first burn on
      flight.step(true, 0);
      flight.step(false, 0);
      return pushed![1]!;
    };
    expect(lift(0)).toBeGreaterThan(lift(Math.PI / 2));
    expect(lift(Math.PI / 2)).toBeGreaterThan(lift(Math.PI));
  });

  it("hangs shield first, tipped by its trim toward where it lifts", () => {
    // the turning's command shows which way it is being swung
    const swung = (bank: number): number => {
      let ctrl: Float64Array | undefined;
      const flight = new Flight(engineFor(venus, (data) => {
        data.qvel.set([100, 0, 0]);
        data.qpos.set([0, 500, -Math.PI / 2]);
        ctrl = data.ctrl;
      }), venus, day);
      flight.bank = bank;
      flight.step(false, 0);
      flight.step(false, 0);
      return ctrl![1]!;
    };
    expect(swung(0)).toBeGreaterThan(0);
    expect(swung(Math.PI)).toBeLessThan(0);
  });

  it("is a crash to land under a chute", () => {
    const flight = new Flight(engineFor(venus, (data) => data.sensordata.set([0, 1, 1])), venus, day);
    flight.cover = "chute";
    flight.step(false, 0);
    expect(flight.verdict!.reason).toBe("Hit the ground still under its parachute");
  });

  it("has thrusters that run dry, and take none of the lander's fuel", () => {
    const flight = new Flight(engineFor(venus), venus, day);
    for (let i = 0; i < (venus.shell!.burn + 1) / STEP; i++) flight.step(true, 0);
    expect(flight.burn).toBe(0);
    expect(flight.thrusting).toBe(false);
    expect(flight.fuel).toBe(flight.tank);
    expect(flight.mass).toBe(venus.mass + venus.shell!.mass);
  });

  it("is a crash to land in", () => {
    const flight = new Flight(engineFor(venus, (data) => data.sensordata.set([0, 1, 1])), venus, day);
    flight.step(false, 0);
    expect(flight.verdict!.reason).toBe("Hit the ground still inside its heat shield");
  });
});

describe("going round", () => {
  const moon = named("Moon");

  it("speeds up along the ground as it falls", () => {
    let pushed: Float64Array | undefined;
    const flight = new Flight(engineFor(moon, (data) => {
      data.qvel.set([moon.orbit, -10, 0]);
      pushed = data.qfrc_applied;
    }), moon, course(moon, "2027-01-01"));
    flight.step(false, 0);
    flight.step(false, 0);
    expect(pushed![0]).toBeCloseTo((10 * moon.gravity * flight.mass) / moon.orbit);
  });
});

describe("touching down", () => {
  const moon = named("Moon");
  const day = course(moon, "2027-01-01");

  it.each([[20, "Hit the ground moving sideways too fast"], [-6, "Hit the ground moving sideways too fast"], [4, undefined]])("at %d m/s sideways", (vx, reason) => {
    let steps = 0;
    const skid = engineFor(moon, (data) => {
      data.qvel.set([vx, -1, 0]);
      // the speeds it arrives at are those going into the step that touches
      if (++steps > 1) data.sensordata.set([0, 1, 1]);
    });
    const flight = new Flight(skid, moon, day);
    flight.step(false, 0);
    flight.step(false, 0);
    expect(flight.verdict?.reason).toBe(reason);
  });
});

describe("a sky crane", () => {
  const mars = named("Mars");
  const day = course(mars, "2027-01-01");

  // held `height` m over the pad, its heat shield gone
  function crane(height: number, touching = false): Flight {
    const move = (data: { qpos: Float64Array; qvel: Float64Array; sensordata: Float64Array }): void => {
      data.qpos.set([day.pad.x, day.pad.z + REST + height, 0]);
      data.qvel.set([0, 0, 0]);
      data.sensordata.set([0, Number(touching), Number(touching)]);
    };
    const flight = new Flight(engineFor(mars, move), mars, day);
    flight.cover = null;
    return flight;
  }
  const fly = (flight: Flight, seconds: number): void => {
    for (let i = 0; i < seconds / STEP; i++) flight.step(false, 0);
  };

  it("lowers its rover only after hanging still for a while", () => {
    const flight = crane(5);
    fly(flight, HOVER / 2);
    expect(flight.holding).toBe(true);
    expect(flight.act()).toBeNull();
    fly(flight, HOVER);
    expect(flight.act()).toBe("rover");
    expect(flight.lowered!.altitude).toBeCloseTo(5);
    expect(flight.verdict!.outcome).toBe("Succeeded");
    expect(flight.verdict!.checks[0]!.name).toBe("Both ends of the rover on the pad");
  });

  it("does not take the height from farther up than its bridle reaches", () => {
    const flight = crane(mars.crane! + 2);
    fly(flight, 2);
    expect(flight.holding).toBe(false);
    expect(flight.act()).toBeNull();
  });

  it("is wrecked by touching the ground at all, however gently", () => {
    const flight = crane(0, true);
    flight.step(false, 0);
    expect(flight.verdict).toMatchObject({ outcome: "Errored", reason: "The sky crane hit the ground" });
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
          body_mass: new Float64Array(2),
          body_inertia: new Float64Array(6),
          body_subtreemass: new Float64Array(2),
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
