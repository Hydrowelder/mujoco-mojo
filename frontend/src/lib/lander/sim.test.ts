// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// @vitest-environment happy-dom
import { describe, expect, it } from "vitest";

import { area, coefficients } from "./aero";
import { goalNear } from "./arrival";
import { CRAFT } from "./craft";
import { addResult, loadRecord, saveRecord } from "./record";
import { AWAY, BURN_BONUS, CHUTE_SPEED, course, eruption, Flight, FUEL, groundAt, judge, LOWER_SPEED, type Mujoco, PER_RELIGHT, PER_SECOND, PLUME, REST, STEP, windAt, wrapped } from "./sim";
import { WORLDS, type World } from "./worlds";

// enough of MuJoCo to build a flight, whose lander is wherever `move` puts it each step
type Data = {
  qpos: Float64Array; qvel: Float64Array; ctrl: Float64Array; qfrc_applied: Float64Array; qfrc_passive: Float64Array;
  sensordata: Float64Array;
};

function engineFor(world: World, move: (data: Data) => void = () => {}): Mujoco {
  return {
    MjModel: {
      from_xml_string: () => ({
        hfield_data: new Float32Array(2 * course(world, "2027-01-01").ground.length),
        opt: { gravity: new Float64Array(3), density: 0, wind: new Float64Array(3) },
        // room for the two bodies of a sky crane and its rover
        body_mass: new Float64Array(3),
        body_inertia: new Float64Array(9),
        body_subtreemass: new Float64Array(3),
        tendon_range: new Float64Array(4),
        delete: () => {},
      }),
    },
    MjData: class {
      qpos = new Float64Array(6);
      qvel = new Float64Array(6);
      ctrl = new Float64Array(2);
      // and for a floe's three joints and its three contacts
      qfrc_applied = new Float64Array(6);
      qfrc_passive = new Float64Array(3);
      sensordata = new Float64Array(6);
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
    // a floating pad has water under it, and every other has ground up to it
    if (world.floe) expect(Math.max(...onPad)).toBeLessThan(world.liquid!);
    else expect(new Set(onPad)).toEqual(new Set([a.pad.z]));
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

  it.each(["Earth", "Moon", "Mars", "Europa"])("burns away on %s", (name) => {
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

describe("the forecast", () => {
  // flat ground at the pad's height, met from `high` m up
  const flat = (world: World, high: number) => {
    const day = course(world, "2027-01-01");
    return {
      ...day,
      ground: day.ground.map(() => 0),
      pad: { x: 0, z: 0, half: 5 },
      start: { x: 0, z: high, vx: world.orbit, pitch: 0 },
      wind: 0,
      gusts: day.gusts.map(() => 0),
    };
  };

  // the planar entry equations as written, in speed and flight path angle, down to where the soles would meet the ground.
  // `over` is density over twice the ballistic coefficient at the ground, 1/m
  const entry = (world: World, high: number, over: number, liftToDrag: number) => {
    const radius = world.orbit ** 2 / world.gravity;
    const scale = world.scaleHeight!;
    let [x, z, v, path, time] = [0, high, world.orbit, 0, 0];
    for (const dt = 0.001; z > REST; time += dt) {
      const k = over * Math.exp(-z / scale);
      const [dv, turn] = [
        -k * v * v - world.gravity * Math.sin(path),
        k * v * liftToDrag - (world.gravity / v) * Math.cos(path) + (v * Math.cos(path)) / radius,
      ];
      x += v * Math.cos(path) * dt;
      z += v * Math.sin(path) * dt;
      v += dv * dt;
      path += turn * dt;
    }
    return { x, time, speed: v };
  };

  it("follows the planar entry equations for a shell, lift and all", () => {
    const mars = named("Mars");
    const flight = new Flight(engineFor(mars), mars, flat(mars, 200));
    // the air is felt from the first burn on
    flight.step(true, 0);
    flight.bank = 0;
    const { drag, lift } = coefficients(mars.shell!.capsule);
    const beta = flight.mass / (drag * area(mars.shell!.capsule.diameter));
    // 100 is how much harder the game's air brakes than a hundredth of the real one's, and it lifts twice as much
    const found = entry(mars, 200, (100 * mars.shell!.thick * mars.density) / (2 * beta), (2 * lift) / drag);
    const { impact, path } = flight.forecast();
    expect(impact!.time).toBeCloseTo(found.time, 0);
    expect(impact!.speed).toBeCloseTo(found.speed, 0);
    expect(impact!.x / found.x).toBeCloseTo(1, 2);
    expect(path[0]).toEqual([0, 200]);
    expect(path.at(-1)).toEqual([impact!.x, 0]);
  });

  it("goes on with the drag MuJoCo last gave a bare lander", () => {
    const earth = named("Earth");
    const reach = 20; // m², its drag coefficient times its area
    const engine = engineFor(earth);
    engine.mj_step = (model, data) => {
      const { opt } = model as unknown as { opt: { density: number } };
      data.qfrc_passive[0] = -0.5 * opt.density * reach * earth.orbit ** 2;
      data.qvel[0] = earth.orbit;
    };
    const flight = new Flight(engine, earth, flat(earth, 300));
    flight.step(true, 0);
    flight.step(false, 0);
    const found = entry(earth, 300, (earth.density * earth.drag * reach) / (2 * flight.mass), 0);
    const { impact } = flight.forecast();
    expect(impact!.time).toBeCloseTo(found.time, 0);
    expect(impact!.x / found.x).toBeCloseTo(1, 2);
  });

  it("keeps the path all the way down, however far off", () => {
    const moon = named("Moon");
    const flight = new Flight(engineFor(moon), moon, { ...flat(moon, 600), start: { x: 0, z: 600, vx: moon.orbit / 2, pitch: 0 } });
    const { impact, path } = flight.forecast();
    expect(impact!.x).toBeGreaterThan(1000);
    expect(path.at(-1)).toEqual([impact!.x, 0]);
  });

  it("meets no ground while still in orbit", () => {
    const moon = named("Moon");
    const flight = new Flight(engineFor(moon), moon, flat(moon, 100));
    const { impact, path } = flight.forecast();
    expect(impact).toBeNull();
    expect(path.at(-1)![1]).toBeCloseTo(100, 0);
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
  const down = day.pad.z + REST; // the height of the middle of what stands on the pad
  // what is touching: the stage and the rover's deck the ground, each wheel, and the stage the rover
  const [WHEELS, STAGE, BETWEEN] = [[0, 0, 1, 1, 0], [1, 0, 0, 0, 0], [0, 0, 0, 0, 1]];

  // a crane 6 m over the pad with its heat shield gone, whose rover once out is at `height`, sinking at `sink`
  function crane(height = 3, sink = 0, touching = [0, 0, 0, 0, 0]): { flight: Flight; thrust: () => number; now: { aside: number; touching: number[] } } {
    let [force, out] = [0, 0];
    const now = { aside: 0, touching }; // how far the stage is to the side of the pad, and what is touching
    const flight: Flight = new Flight(engineFor(mars, (data) => {
      force = data.ctrl[0]!;
      data.qpos.set([day.pad.x + now.aside, down + 6, 0, day.pad.x, down + height, 0]);
      data.qvel.set([0, 0, 0, 0, -sink, 0]);
      // the speeds it arrives at are those going into the step that touches
      data.sensordata.set(flight.rig && ++out > 1 ? now.touching : [0, 0, 0, 0, 0]);
    }), mars, day);
    flight.cover = null;
    flight.step(false, 0);
    return { flight, thrust: () => force, now };
  }
  const fly = (flight: Flight, seconds: number, throttle = false): void => {
    for (let i = 0; i < seconds / STEP; i++) flight.step(throttle, 0);
  };

  it("parts from its rover only once slow", () => {
    const { flight } = crane();
    expect(flight.rover).toBeNull();
    expect(flight.act()).toBe("rover");
    expect(flight.rover).not.toBeNull();
    expect(flight.act()).toBeNull();

    const fast = new Flight(engineFor(mars, (data) => data.qvel.set([LOWER_SPEED + 1, 0, 0])), mars, day);
    fast.cover = null;
    fast.step(false, 0);
    expect(fast.act()).toBeNull();
  });

  it("winds its lines out as far as they go", () => {
    const { flight } = crane();
    flight.act();
    fly(flight, 1);
    expect(flight.rig!.paying).toBe(true);
    fly(flight, 12);
    expect(flight.rig!.length).toBe(mars.crane!.bridle);
    expect(flight.rig!.paying).toBe(false);
  });

  it("has half its thrust with the rover out", () => {
    const { flight, thrust } = crane();
    flight.step(true, 0);
    expect(thrust()).toBe(mars.thrust);
    flight.act();
    flight.step(true, 0);
    expect(thrust()).toBe(mars.thrust / 2);
  });

  it("counts no more burns once its rover is on the way down", () => {
    const { flight } = crane();
    fly(flight, STEP, true);
    fly(flight, STEP);
    flight.act();
    for (let i = 0; i < 3; i++) {
      fly(flight, STEP, true);
      fly(flight, STEP);
    }
    expect(flight.burns).toBe(1);
  });

  // a crane whose rover has come to rest on the pad and been cut free
  const setDown = (): ReturnType<typeof crane> => {
    const set = crane(0, 0, WHEELS);
    set.flight.act();
    fly(set.flight, 1.1);
    return set;
  };

  it("judges the rover, not itself, once that rests on the pad and the crane is clear of it", () => {
    const { flight, thrust, now } = setDown();
    expect(flight.lowered!.rover.z).toBeCloseTo(down);
    expect(flight.rig!.paying).toBe(false);
    const cut = flight.time;
    now.aside = AWAY - 1;
    fly(flight, 2, true);
    expect(flight.verdict).toBeNull();
    // still on half its engines, and flying away costs no time
    expect(thrust()).toBe(mars.thrust / 2);
    expect(flight.time).toBe(cut);

    now.aside = -AWAY - 1;
    fly(flight, STEP);
    expect(flight.verdict!.outcome).toBe("Succeeded");
    expect(flight.verdict!.checks[0]!.name).toBe("Both ends of the rover on the pad");
    expect(flight.verdict!.checks.at(-1)).toMatchObject({ name: "Sky crane flown clear", passed: true });
  });

  it.each([[STAGE, "The sky crane came down beside its rover"], [BETWEEN, "The sky crane came down on its rover"]])("is wrecked by %o before it is clear", (touching, reason) => {
    const { flight, now } = setDown();
    now.touching = touching;
    fly(flight, STEP);
    expect(flight.verdict).toMatchObject({ outcome: "Errored", reason });
    expect(flight.broke).toBe("stage");
  });

  it.each([
    [WHEELS, 12, "rover", "The rover hit the ground too hard"],
    [STAGE, 0, "stage", "The sky crane hit the ground"],
    [BETWEEN, 0, "stage", "The sky crane came down on its rover"],
  ])("is wrecked by what touches %o at %d m/s", (touching, sink, broke, reason) => {
    const { flight } = crane(0, sink, touching);
    flight.act();
    fly(flight, 2 * STEP);
    expect(flight.verdict).toMatchObject({ outcome: "Errored", reason });
    expect(flight.broke).toBe(broke);
  });

  it("is wrecked by touching the ground at all with its rover stowed", () => {
    const flight = new Flight(engineFor(mars, (data) => data.sensordata.set([0, 1, 1])), mars, day);
    flight.cover = null;
    flight.step(false, 0);
    expect(flight.verdict).toMatchObject({ outcome: "Errored", reason: "The sky crane hit the ground" });
  });
});

describe("a probe with no engine", () => {
  const venus = named("Venus");
  const day = course(venus, "2027-01-01");
  const calm = { ...day, wind: 0, aloft: 0, gusts: day.gusts.map(() => 0) };
  const up = day.pad.z + 150;

  // one out of its shell and chute, or still under the chute, falling at 10 m/s from high over the pad
  function probe(cover: "chute" | null = null, over = calm): { flight: Flight; push: () => number } {
    let pushed: Float64Array = new Float64Array(3);
    const flight = new Flight(engineFor(venus, (data) => {
      data.qpos.set([day.pad.x, up, 0]);
      data.qvel.set([0, -10, 0]);
      pushed = data.qfrc_applied;
    }), venus, over);
    flight.cover = cover;
    flight.started = true;
    flight.step(false, 0);
    flight.step(false, 0);
    return { flight, push: () => pushed[0]! };
  }

  it("has nothing to thrust with", () => {
    const { flight } = probe();
    flight.step(true, 0);
    expect(flight.thrusting).toBe(false);
  });

  it("glides to whichever side its flap is put, and holds it there", () => {
    const { flight, push } = probe();
    expect(push()).toBeCloseTo(0);
    for (let i = 0; i < 2 / STEP; i++) flight.step(false, 1);
    expect(flight.flap).toBe(1);
    expect(push()).toBeGreaterThan(0);
    flight.step(false, 0);
    expect(flight.flap).toBe(1);
    for (let i = 0; i < 4 / STEP; i++) flight.step(false, -1);
    expect(push()).toBeLessThan(0);
  });

  it("is carried by the wind aloft under its chute, which dies away toward the ground", () => {
    const windy = { ...calm, aloft: 8 };
    expect(windAt(venus, windy, 0, 0)).toBe(0);
    expect(windAt(venus, windy, 0, 200)).toBe(8);
    expect(probe("chute", windy).push()).toBeGreaterThan(0);
    expect(probe("chute").push()).toBeCloseTo(0);
  });

  it("is forecast under its chute as if cut loose now, which falls faster", () => {
    const hung = probe("chute").flight.forecast().impact!;
    const loose = probe().flight.forecast().impact!;
    expect(hung.time).toBeCloseTo(loose.time, 1);
    expect(hung.speed).toBeCloseTo(loose.speed, 1);
  });

  it.each([
    [[0, 1, 1], 9, "Succeeded", "Touchdown confirmed"],
    [[1, 0, 0], 9, "Succeeded", "Touchdown confirmed"],
    [[0, 1, 1], 12, "Failed requirements", "Down, but out of limits"],
    [[0, 1, 1], 14, "Errored", "Hit the ground too hard"],
  ])("touching by %o at %d m/s: %s", (touching, sink, outcome, reason) => {
    let steps = 0;
    const flight = new Flight(engineFor(venus, (data) => {
      // the speeds it arrives at are those going into the step that touches
      const falling = ++steps < 3;
      data.qpos.set([day.pad.x, day.pad.z + REST, 0]);
      data.qvel.set([0, falling ? -sink : 0, 0]);
      data.sensordata.set(falling && steps < 2 ? [0, 0, 0] : touching);
    }), venus, day);
    flight.cover = null;
    for (let i = 0; i < 2 / STEP; i++) flight.step(false, 0);
    expect(flight.verdict).toMatchObject({ outcome, reason });
  });

  it("is scored on where it ends up, not on how it slid or leaned", () => {
    const verdict = judge({ vertical: 8, horizontal: 4, tilt: 30, offset: 2 }, 6, 0, 30, "On the pad", true);
    expect(verdict.outcome).toBe("Succeeded");
    expect(verdict.points.map(([name]) => name)).toEqual(["Time", "Landing", "Near the middle"]);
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

  it("gives the most for a single burn, and less for each time the engine is lit again", () => {
    const burns = (count: number) => judge(good, 7, FUEL / 2, 40, "On the pad", false, count);
    expect(burns(1).points).toContainEqual(["1 burn", BURN_BONUS]);
    expect(burns(4).points).toContainEqual(["4 burns", BURN_BONUS - 3 * PER_RELIGHT]);
    expect(burns(99).points).toContainEqual(["99 burns", 0]);
  });

  it("counts each time the lander's own engine is lit, and not a shell's thrusters", () => {
    const moon = named("Moon");
    const flight = new Flight(engineFor(moon), moon, course(moon, "2027-01-01"));
    for (const held of [false, true, true, false, false, true, false, true]) flight.step(held, 0);
    expect(flight.burns).toBe(3);
    const mars = named("Mars");
    const shelled = new Flight(engineFor(mars), mars, course(mars, "2027-01-01"));
    for (const held of [true, false, true]) shelled.step(held, 0);
    expect(shelled.burns).toBe(0);
  });

  it("raises Earth's mountains only far from the pad", () => {
    for (const date of ["2027-01-01", "2027-03-05", "2027-07-19"]) {
      const day = course(WORLDS[1]!, `${date}:Earth`);
      const highest = (from: number, to: number): number =>
        Math.max(...Array.from({ length: (to - from) / 2 }, (_, i) => Math.max(groundAt(day, day.pad.x + from + 2 * i), groundAt(day, day.pad.x - from - 2 * i))));
      expect(highest(0, 700)).toBeLessThan(22);
      expect(highest(850, 1200)).toBeGreaterThan(35);
    }
  });

  it("marks the next pad to the right as a flight starts, though one may be closer behind", () => {
    for (const world of WORLDS) {
      for (const date of ["2027-01-01", "2027-03-05", "2027-07-19"]) {
        const day = course(world, `${date}:${world.name}`);
        const ahead = goalNear(day, day.start.x).x - day.start.x;
        expect(ahead).toBeGreaterThan(0);
        expect(ahead).toBeLessThan(day.period);
      }
    }
    // once past it, it is the nearest, though that is behind
    const day = course(WORLDS[2]!, "2027-01-01:Moon");
    const first = goalNear(day, day.start.x).x;
    expect(goalNear(day, first + 300).x).toBeCloseTo(first);
    expect(goalNear(day, first + 0.6 * day.period).x).toBeCloseTo(first + day.period);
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
      qfrc_passive = new Float64Array(3);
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
          tendon_range: new Float64Array(4),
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

describe("a floe and its geysers", () => {
  const europa = named("Europa");
  const day = course(europa, "2027-01-01");

  it("swings about its middle, no faster than its drift", () => {
    const flight = new Flight(engineFor(europa), europa, day);
    const at = Array.from({ length: 300 }, (_, i) => flight.padAt(i));
    expect(Math.max(...at.map((x) => Math.abs(x - day.pad.x)))).toBeCloseTo(europa.floe!.swing, 0);
    expect(Math.max(...at.slice(1).map((x, i) => Math.abs(x - at[i]!)))).toBeLessThanOrEqual(europa.floe!.drift);
    expect(flight.pad).toMatchObject({ x: flight.padAt(0), z: day.pad.z });
  });

  // a lander set on the floe `out` m from its middle, going down at 1 m/s and along at the floe's speed less `slip`
  function setDown(out: number, slip: number): Flight {
    let steps = 0;
    const flight = new Flight(engineFor(europa, (data) => {
      const down = steps++ ? 0 : 1;
      data.qpos.set([data.qpos[3]! + out, day.pad.z + REST, 0]);
      data.qvel.set([data.qvel[3]! - slip, -down, 0]);
      data.sensordata.set([0, 0, 0, 0, 1, 1]);
    }), europa, day);
    const data = (flight as unknown as { data: { qvel: Float64Array } }).data;
    data.qvel.set([data.qvel[3]! - slip, -1, 0]);
    for (let i = 0; i < 1000 && !flight.verdict; i++) flight.step(false, 0);
    return flight;
  }

  it("judges a landing by where the floe is and how the lander moves over it", () => {
    expect(setDown(0.5, 0).verdict!.checks.map((c) => c.value)).toEqual(["1.8 m out", "1.0 m/s", "0.00 m/s", "0°"]);
  });

  it("does not count a lander still on the ice the floe goes by under", () => {
    // it slides, so it never comes to rest on the deck
    expect(setDown(0, 1).verdict).toBeNull();
  });

  it("is met by the forecast where it will have drifted to", () => {
    const flight = new Flight(engineFor(europa), europa, { ...day, start: { x: day.pad.x, z: day.pad.z + 20, vx: 0, pitch: 0 } });
    const still = flight.forecast().impact!;
    const there = new Flight(engineFor(europa), europa, { ...day, start: { x: flight.padAt(still.time), z: day.pad.z + 20, vx: 0, pitch: 0 } });
    expect(there.forecast().impact!.z).toBe(day.pad.z);
  });

  it("sinks a lander that goes into the water", () => {
    const flight = new Flight(engineFor(europa, (data) => data.qpos.set([data.qpos[3]! + 12, europa.liquid! + REST - 0.5, 0])), europa, day);
    flight.step(false, 0);
    expect(flight.verdict!.reason).toBe("Went into the water");
  });

  it("erupts on a rhythm, and pushes what is over it up and to the side", () => {
    expect([0, PLUME.lasts / 2, PLUME.lasts, PLUME.period - 1].map((t) => eruption(0, t))).toEqual([0, 1, 0, 0]);
    const vent = { x: day.pad.x - 75, phase: PLUME.lasts / 2 };
    const flight = new Flight(engineFor(europa), europa, { ...day, plumes: [vent], start: { x: vent.x + 3, z: europa.liquid! + 20, vx: 0, pitch: 0 } });
    const data = (flight as unknown as { data: { qfrc_applied: Float64Array } }).data;
    flight.step(false, 0);
    const [ax, az, twist] = data.qfrc_applied;
    expect(Math.min(ax!, az!, twist!)).toBeGreaterThan(0);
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
