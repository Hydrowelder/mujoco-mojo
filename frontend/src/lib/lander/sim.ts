// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// a flight from orbit to verdict: the lander's MuJoCo model in one world, flown with a throttle and a turn command

import { area, canopy, coefficients } from "./aero";
import { type Pose, Rig } from "./crane";
import { AXLE, EDGE, FLOE, FLOE_MJCF, FOOT, HALF, MASS, MJCF, RELIEF, REST, SAMPLES, SPAN, STEP } from "./model.generated";
import type { World } from "./worlds";

export { FOOT, HALF, REST, SPAN, STEP };

// the part of MuJoCo's bindings used here
export interface MjModel {
  hfield_data: Float32Array;
  opt: { gravity: Float64Array; density: number; wind: Float64Array };
  body_mass: Float64Array;
  body_inertia: Float64Array; // three for each body
  body_subtreemass: Float64Array;
  tendon_range: Float64Array; // two for each tendon
  delete(): void;
}
export interface MjData {
  qpos: Float64Array;
  qvel: Float64Array;
  ctrl: Float64Array;
  qfrc_applied: Float64Array;
  qfrc_passive: Float64Array; // the air's, on a bare lander
  sensordata: Float64Array;
  delete(): void;
}
export interface Mujoco {
  MjModel: { from_xml_string(xml: string): MjModel };
  MjData: new (model: MjModel) => MjData;
  mj_step(model: MjModel, data: MjData): void;
}

export const FUEL = 30; // s of full thrust, which every tank counts as for a score
const TURN = 0.9; // commanded rate of turn, rad/s
const WHEEL = 3500; // most torque the turning has, N·m
const BRAKING = (75 * Math.PI) / 180; // how far back a lander lies in orbit, its engine ahead

const ENTRY = 400; // m over the pad a flight into air starts at
const LOW_ORBIT = 100; // m over the pad an orbit runs with no air under it
export const CHUTE_SPEED = 35; // m/s, the fastest a drogue chute can be opened at, and under which nothing glows
const RETRO = 2.5; // what a shell's own thrusters give, m/s²
const ROLL = 1.6; // how fast a shell banks, rad/s
const LIFT = 2; // times a capsule's real lift, and the tilt that shows it, or banking would be too faint to steer by
const SCALE = 100; // the game's heights are a hundredth of the real ones, so its air brakes this much harder per meter
const SOUND = CHUTE_SPEED / 1.7; // m/s: a chute opens at about Mach 1.7, as Curiosity's did

export const LOWER_SPEED = 3; // m/s, under which a sky crane can start to lower its rover
const BRIDLED = 0.5; // of its thrust a sky crane has with its rover out, Curiosity's having shut four of its eight engines
export const AWAY = 35; // m to the side of its rover that a sky crane has to get, once it has let it go

export const LIMITS = { vertical: 5, horizontal: 0.75, tilt: 6 }; // m/s, m/s, degrees
export const CRASH = 10; // m/s down, past which touching the ground wrecks the lander
export const SKID = 5; // and sideways
const HOP = 1; // m clear of the ground, past which coming down again is a new touchdown
export const PER_SECOND = 10; // points each second of a flight costs
export const BURN_BONUS = 300; // points for landing on a single burn
export const PER_RELIGHT = 20; // of which each further lighting of the engine takes this many
// a probe on a crush ring: the hardest it can land, what wrecks it, and what does sideways, m/s
export const PROBE = { vertical: 10, crash: 13, skid: 8 };
const FLAP = 1.5; // of its travel a probe's flap moves each second
const LEAN = 0.25; // rad a probe hangs tipped with its flap all the way out
const [LULL, CLIMB] = [10, 70]; // m over the pad with no wind aloft, and m above that over which it comes in
const FREEBOARD = 1; // m a floe's deck stands out of the water
const DEPTH = 5; // of the water around it, m
// what floats a floe: N/m and N·s/m up and down, N·m and N·m·s per radian of roll, and 1/s² holding it to its drift
const BUOYANCY = { heave: 5700, heaveDrag: 5000, roll: 24000, rollDrag: 45000, hold: 4 };
// a geyser: every `period` s it erupts for `lasts`, `height` m up and `width` m to a side at its foot, pushing up and out
// at m/s², and turning at N·m per kg
export const PLUME = { period: 11, lasts: 4, ramp: 0.6, height: 70, width: 6, lift: 3.5, shove: 1.5, twist: 2 };
const AHEAD = 600; // s a forecast looks
const DRAWN = 1000; // m to either side that a forecast's path is kept finely for, which is past any screen's edge
const [FINE, COARSE] = [3, 40]; // m between the points of a forecast's path, near and past that

export function random(seed: string): () => number {
  let a = 2166136261;
  for (const c of seed) a = Math.imul(a ^ c.charCodeAt(0), 16777619);
  // mulberry32
  return () => {
    let t = (a = (a + 0x6d2b79f5) >>> 0);
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// m over the pad a flight starts at
export const startHeight = (world: World): number => (world.density ? ENTRY : LOW_ORBIT) + 10;

export interface Course {
  ground: number[]; // heights in m, evenly spaced from -span to span
  span: number;
  period: number; // how far around the world is, m
  pad: { x: number; z: number; half: number };
  start: { x: number; z: number; vx: number; pitch: number };
  wind: number; // the day's steady wind, m/s, positive to the right
  aloft: number; // and what blows over it high up
  gusts: number[]; // noise the gusts on it follow
  tide: number; // rad a floe is through its swing as a flight starts
  plumes: { x: number; phase: number }[]; // the geysers, and s each is through its rhythm as a flight starts
}

// how hard a geyser erupts `time` s into a flight, 0 to 1
export function eruption(phase: number, time: number): number {
  const at = (((time + phase) % PLUME.period) + PLUME.period) % PLUME.period;
  return Math.max(0, Math.min(1, at / PLUME.ramp, (PLUME.lasts - at) / PLUME.ramp));
}

// `x` brought to within half a period of 0, the world being round
export const wrapped = (x: number, period: number): number => x - period * Math.round(x / period);

// a smooth curve through `repeat` of the knots, from the one at `from`. the count of knots is a power of 2
function smooth(knots: number[], at: number, repeat = knots.length, from = 0): number {
  const i = Math.floor(at);
  const f = at - i;
  const knot = (j: number): number => knots[(from + (((j % repeat) + repeat) % repeat)) & (knots.length - 1)]!;
  const [a, b] = [knot(i), knot(i + 1)];
  return a + (b - a) * f * f * (3 - 2 * f);
}

// the wind `time` seconds into a flight and `height` m over the pad: the day's steady wind with gusts of up to half the
// world's strongest, and whatever blows aloft
export function windAt(world: World, { wind, aloft, gusts }: Course, time: number, height = 0): number {
  const high = aloft * Math.max(0, Math.min(1, (height - LULL) / CLIMB));
  return wind + high + world.wind * 0.5 * (0.7 * smooth(gusts, time / 3) + 0.3 * smooth(gusts, 20 + time / 0.8));
}

// everything about a flight's surroundings comes from the seed, by arithmetic every browser does alike
export function course(world: World, seed: string): Course {
  const rand = random(seed);
  const knots = Array.from({ length: 512 }, () => rand() * 2 - 1);
  const period = 2 * SPAN;
  // whole bumps to the way around, so that the ground meets itself
  const noise = (x: number, length: number): number => {
    const bumps = Math.round(period / length);
    return smooth(knots, (x / period) * bumps, bumps, Math.round(length * 7.3));
  };
  const side = rand() < 0.5 ? -1 : 1;
  const x = side * rand() * 600;
  const z = world.floe ? world.liquid! + FREEBOARD : Math.max(world.height(x, noise, 0), (world.liquid ?? 0) + 2);
  // a floe has open water to swing in, and other pads are level ground, a sample to each side too, so their edges are not
  // slopes
  const [flat, level] = world.floe ? [world.floe.swing + FLOE.half + 8, world.liquid! - DEPTH] : [world.padHalf + 2, z];
  const ground = Array.from({ length: SAMPLES }, (_, i) => {
    const at = -EDGE + (2 * EDGE * i) / (SAMPLES - 1);
    const off = Math.abs(wrapped(at - x, period));
    return Math.min(RELIEF, Math.max(0, off <= flat ? level : world.height(at, noise, off / period)));
  });
  return {
    ground,
    span: EDGE,
    period,
    pad: { x, z, half: world.padHalf },
    // it comes around from well short of the pad, always to the right, above the air
    start: { x: wrapped(x - (1600 + rand() * 400), period), z: z + startHeight(world), vx: world.orbit, pitch: -BRAKING },
    wind: (rand() * 2 - 1) * world.wind,
    gusts: Array.from({ length: 64 }, () => rand() * 2 - 1),
    // either way, and never much under its strongest
    aloft: world.aloft ? (rand() < 0.5 ? -1 : 1) * world.aloft * (0.6 + 0.4 * rand()) : 0,
    tide: world.floe ? rand() * 2 * Math.PI : 0,
    plumes: (world.plumes ?? []).map((from) => ({ x: wrapped(x + from, period), phase: rand() * PLUME.period })),
  };
}

// a floe as it lies: its middle, the way it has rolled, positive with its right side down, and how fast it drifts
export interface Floe {
  x: number;
  z: number;
  pitch: number;
  vx: number;
}

const STILL = { vx: 0, vz: 0, spin: 0 };

// the ground's height at `x`, between the samples
export function heightAt(ground: number[], x: number, span: number): number {
  const at = Math.max(0, Math.min(ground.length - 1, ((x + span) / (2 * span)) * (ground.length - 1)));
  const i = Math.floor(at);
  const [a, b] = [ground[i]!, ground[Math.min(i + 1, ground.length - 1)]!];
  return a + (b - a) * (at - i);
}

// the same for a course, anywhere around its world
export const groundAt = ({ ground, span, period }: Course, x: number): number => heightAt(ground, wrapped(x, period), span);

export interface Check {
  name: string;
  value: string;
  passed: boolean;
}
export interface Verdict {
  outcome: "Succeeded" | "Failed requirements" | "Errored";
  reason: string;
  checks: Check[];
  points: [name: string, points: number][]; // what adds up to the score
  score: number; // 0 unless it succeeded
}

export interface Touchdown {
  vertical: number; // speeds as the feet first met the ground, m/s
  horizontal: number;
  tilt: number; // degrees, at rest
  offset: number; // of the farther foot from the middle of the pad, m
}

// a `probe` comes down on a crush ring with no engine, so how hard it may hit differs, how it slid or leaned is not
// asked, and it is scored on where it ended up. with an engine, the fewer times it was lit the better, as `burns` counts
export function judge(t: Touchdown, padHalf: number, fuel: number, time: number, onPad = "Both feet on the pad", probe = false, burns = 1): Verdict {
  const most = probe ? PROBE.vertical : LIMITS.vertical;
  const checks: Check[] = [
    { name: onPad, value: `${t.offset.toFixed(1)} m out`, passed: t.offset <= padHalf },
    { name: "Vertical speed", value: `${t.vertical.toFixed(1)} m/s`, passed: t.vertical <= most },
  ];
  if (!probe) {
    checks.push(
      // to two places, as the limit is: one would show a miss by a little as a speed that seems to pass
      { name: "Horizontal speed", value: `${t.horizontal.toFixed(2)} m/s`, passed: t.horizontal <= LIMITS.horizontal },
      { name: "Tilt", value: `${t.tilt.toFixed(0)}°`, passed: t.tilt <= LIMITS.tilt },
    );
  }
  const passed = checks.every((c) => c.passed);
  const skill: [string, number][] = probe
    ? []
    : [
        ["Fuel left", (500 * fuel) / FUEL],
        [`${burns} ${burns === 1 ? "burn" : "burns"}`, Math.max(0, BURN_BONUS - PER_RELIGHT * Math.max(0, burns - 1))],
        ["Soft touchdown", 200 * (1 - t.vertical / LIMITS.vertical)],
      ];
  const parts: [string, number][] = [
    // what is taken off comes first, so that a total only climbs as it is counted up
    ["Time", -PER_SECOND * time],
    ["Landing", 1000],
    ...skill,
    ["Near the middle", (probe ? 900 : 200) * (1 - (t.offset - FOOT) / (padHalf - FOOT))],
  ];
  // each rounded first, so that what is listed adds up to the score
  const points = passed ? parts.map(([name, value]): [string, number] => [name, Math.round(value)]) : [];
  return {
    outcome: passed ? "Succeeded" : "Failed requirements",
    reason: passed ? "Touchdown confirmed" : "Down, but out of limits",
    checks,
    points,
    score: Math.max(0, points.reduce((sum, [, value]) => sum + value, 0)),
  };
}

// where something was let go of, and how it was moving
export interface Release {
  x: number;
  z: number;
  vx: number;
  vz: number;
  pitch: number;
  time: number; // s into the flight
}

export interface Forecast {
  path: [x: number, z: number][]; // of the lander's middle
  impact: { time: number; x: number; z: number; speed: number } | null; // where it would meet the ground, and in how long
}

export class Flight {
  readonly tank: number; // s of full thrust it starts with
  fuel: number;
  time = 0;
  since = 0; // s of the world's own time, which floes and geysers go by, whether or not the clock runs
  started = false; // whether the clock runs. it waits for the first burn
  thrusting = false;
  burns = 0; // times the lander's own engine has been lit, which a shell's thrusters are not, up to any lowering
  jet = 0; // which way the side thrusters are turning the lander: -1, 0, or 1
  wind: number; // as it blows now, m/s
  verdict: Verdict | null = null;
  arrival = { vx: 0, vz: 0 }; // the speeds going into the latest step, which after a crash are those it hit at
  cover: "shell" | "chute" | null; // what it is still in: its heat shield, or the backshell hanging under a chute
  burn: number; // s its shell's thrusters can still fire
  bank = Math.PI / 2; // rad a shell is rolled from lifting straight up, which starts it lifting to the side
  flap = 0; // how far out a probe's flap is, -1 to 1, positive to glide right
  rig: Rig | null = null; // a sky crane and its rover, once they have parted
  broke: "stage" | "rover" | null = null; // which of the two a crash after that broke
  shed: Release | null = null; // where the chute opened and pulled the heat shield off
  cut: Release | null = null; // where the chute was let go
  lowered: (Release & { rover: Pose }) | null = null; // where the two were as the rover, at rest, was cut free
  private landing: Verdict | null = null; // on the rover, held until the crane is clear of it
  private readonly model: MjModel;
  private readonly data: MjData;
  private readonly loaded: { mass: Float64Array; inertia: Float64Array; subtree: Float64Array }; // as the model was built
  private readonly full: number; // what it weighs as it starts, kg
  private laps = 0; // times it has crossed the seam, to the right
  private touchdown = { vertical: 0, horizontal: 0 };
  private touching = false;
  private clear = true; // whether the next touch is a touchdown rather than a bounce
  private still = 0;
  private reach = 0; // a bare lander's drag coefficient times its area, m², as MuJoCo last had it
  private braked = 0; // m/s of its speed the air has worked on

  constructor(
    private readonly mujoco: Mujoco,
    readonly world: World,
    readonly course: Course,
  ) {
    this.cover = world.shell ? "shell" : null;
    this.burn = world.shell?.burn ?? 0;
    this.full = world.mass + (world.shell?.mass ?? 0);
    // the model is built to weigh MASS, so every geom is scaled to make it weigh what this world's lander does
    const xml = (world.floe ? FLOE_MJCF : MJCF).replace(/mass="([\d.]+)"/g, (_, mass: string) => `mass="${(Number(mass) * this.full) / MASS}"`);
    this.model = mujoco.MjModel.from_xml_string(xml);
    this.model.opt.gravity[2] = -world.gravity;
    this.loaded = {
      mass: this.model.body_mass.slice(),
      inertia: this.model.body_inertia.slice(),
      subtree: this.model.body_subtreemass.slice(),
    };
    this.tank = world.tank.seconds;
    this.fuel = this.tank;
    this.wind = windAt(world, course, 0);
    // the two rows of the height field are the same profile
    const heights = course.ground.map((h) => h / RELIEF);
    this.model.hfield_data.set([...heights, ...heights]);
    this.data = new mujoco.MjData(this.model);
    this.data.qpos.set([course.start.x, course.start.z, course.start.pitch]);
    this.data.qvel.set([course.start.vx, 0, 0]);
    if (world.floe) {
      const [x, vx] = this.drifting(0);
      this.data.qpos.set([x, course.pad.z - FLOE.height, 0], 3);
      this.data.qvel.set([vx, 0, 0], 3);
    }
  }

  // where a floe's drift has its middle `time` s into a flight, and how fast that goes
  private drifting(time: number): [x: number, vx: number] {
    const { drift, swing } = this.world.floe!;
    const at = this.course.tide + (time * drift) / swing;
    return [this.course.pad.x + swing * Math.sin(at), drift * Math.cos(at)];
  }

  // the floe as it lies now, or null where the pad is ground
  get floe(): Floe | null {
    if (!this.world.floe) return null;
    const { qpos, qvel } = this.data;
    return { x: qpos[3]!, z: qpos[4]!, pitch: qpos[5]!, vx: qvel[3]! };
  }

  // the pad where it is now
  get pad(): Course["pad"] {
    const { floe } = this;
    return floe ? { ...this.course.pad, x: floe.x, z: floe.z + FLOE.height } : this.course.pad;
  }

  // where the middle of the pad will be `after` s from now
  padAt(after: number): number {
    return this.world.floe ? this.drifting(this.since + after)[0] : this.course.pad.x;
  }

  // the height of what is under `x`: the ground, or where the pad floats, its deck or the water
  private floorAt(x: number): number {
    const { floe } = this;
    const ground = groundAt(this.course, x);
    if (!floe) return ground;
    const off = wrapped(x - floe.x, this.course.period);
    return Math.abs(off) <= FLOE.half ? floe.z + FLOE.height - off * Math.tan(floe.pitch) : Math.max(ground, this.world.liquid!);
  }

  // the ground as a wreck finds it, with a floe where it lies
  get footing(): Pick<Course, "ground" | "span" | "period"> {
    const { floe, course } = this;
    if (!floe) return course;
    const { ground, span, period } = course;
    const at = (i: number): number => -span + (2 * span * i) / (ground.length - 1);
    return { span, period, ground: ground.map((h, i) => (Math.abs(wrapped(at(i) - floe.x, period)) <= FLOE.half ? floe.z + FLOE.height : h)) };
  }

  // counted on past the seam, so that it never jumps
  get x(): number {
    return (this.rig?.stage.x ?? this.data.qpos[0]!) + this.laps * this.course.period;
  }
  get z(): number {
    return this.rig?.stage.z ?? this.data.qpos[1]!;
  }
  get pitch(): number {
    return this.rig?.stage.pitch ?? this.data.qpos[2]!;
  }
  get vx(): number {
    return this.rig?.stage.vx ?? this.data.qvel[0]!;
  }
  get vz(): number {
    return this.rig?.stage.vz ?? this.data.qvel[1]!;
  }
  get speed(): number {
    return Math.hypot(this.vx, this.vz);
  }
  // the rover once it is out on its bridle, and how high its wheels are over the ground under it
  get rover(): (Pose & { altitude: number }) | null {
    if (!this.rig) return null;
    const rover = this.rig.rover;
    const x = rover.x + this.laps * this.course.period;
    return { ...rover, x, altitude: rover.z - REST - groundAt(this.course, x) };
  }
  // whether what has to land is down and still, and about to be judged or cut free
  get settling(): boolean {
    return this.still > 0 && !this.lowered;
  }
  // the soles' height over the ground under the middle
  get altitude(): number {
    return this.z - REST - this.floorAt(this.x);
  }
  get shelled(): boolean {
    return this.cover === "shell";
  }
  // what it weighs now, kg
  get mass(): number {
    const { mass, tank, shell } = this.world;
    // the heat shield is half of a shell, and what hangs from the chute the other half
    const covered = this.cover ? shell!.mass * (this.shelled ? 1 : 0.5) : 0;
    return mass - tank.propellant * (1 - this.fuel / this.tank) + covered;
  }
  // how thick the air is here, as a share of what it is at the pad. it thins exponentially with height. the orbit a flight
  // starts in is taken to be clear of it, so that it does not decay while waiting for the first burn
  get air(): number {
    return this.airAt(this.z);
  }
  private airAt(z: number): number {
    const { scaleHeight } = this.world;
    return scaleHeight && this.started ? Math.exp((this.course.pad.z - z) / scaleHeight) : 0;
  }
  // how far into the air it is, as its glow and shock show it, 0 to 1. it comes on as the air brakes it, not at once where
  // the game's air begins, and engines have no part in it
  get immersed(): number {
    const share = Math.min(1, this.braked / (0.2 * this.world.orbit));
    return share * share * (3 - 2 * share);
  }

  // how hot the air runs on it, 0 to 1. it goes as Sutton and Graves' heating does, with the root of the air's density and
  // the cube of the speed, and has stopped glowing by the time a chute can open
  get heat(): number {
    const over = this.speed ** 3 - CHUTE_SPEED ** 3;
    return this.immersed * Math.max(0, Math.min(1, (6 * Math.sqrt(this.air) * over) / this.world.orbit ** 3));
  }

  // gives the model the lander's mass as it is now
  private weigh(): void {
    if (this.rig) return this.rig.weigh(this.mass);
    const share = this.mass / this.full;
    const { model, loaded } = this;
    // the world's body and the lander's, which leaves a floe the mass it was built with
    loaded.mass.forEach((mass, i) => i < 2 && (model.body_mass[i] = mass * share));
    loaded.inertia.forEach((inertia, i) => i < 6 && (model.body_inertia[i] = inertia * share));
    loaded.subtree.forEach((mass, i) => i < 2 && (model.body_subtreemass[i] = mass * share));
  }

  // does what comes next: opens the chute once slow enough, cuts it away, or starts to lower the rover
  act(): "chute" | "cut" | "rover" | null {
    if (this.verdict) return null;
    const release: Release = { x: this.x, z: this.z, vx: this.vx, vz: this.vz, pitch: this.pitch, time: this.time };
    if (this.cover === "shell") {
      if (this.speed > CHUTE_SPEED) return null;
      this.cover = "chute";
      this.shed = release;
      this.weigh();
      return "chute";
    }
    if (this.cover === "chute") {
      this.cover = null;
      this.cut = release;
      this.weigh();
      return "cut";
    }
    const { crane } = this.world;
    if (!crane || this.rig || this.speed > LOWER_SPEED) return null;
    const from = { x: this.data.qpos[0]!, z: this.z, pitch: this.pitch, vx: this.vx, vz: this.vz, spin: this.data.qvel[2]! };
    this.rig = new Rig(this.mujoco, this.course.ground, crane.bridle, from, crane.rover, this.mass);
    return "rover";
  }

  // how a touchdown of what stands `foot` m to either side of (x, pitch) is judged
  private judged(vertical: number, horizontal: number, { x, pitch }: { x: number; pitch: number }, foot: number, onPad?: string): Verdict {
    const { course } = this;
    const offset = Math.abs(wrapped(x - this.pad.x, course.period)) + foot * Math.cos(pitch);
    const tilt = Math.abs((pitch * 180) / Math.PI);
    // as a share of the tank, so that every lander's fuel is worth the same
    return judge({ vertical, horizontal, tilt, offset }, course.pad.half, (this.fuel / this.tank) * FUEL, this.time, onPad, !!this.world.glider, this.burns);
  }

  // what going round a world, whose radius is what makes its orbit's speed, does to a flight over flat ground: gravity is
  // eased, all of it at the orbit's speed, and falling speeds it along. m/s²
  private round(vx: number, vz: number): { pull: number; bend: number } {
    const { gravity, orbit } = this.world;
    return { pull: gravity * Math.max(0, 1 - (vx / orbit) ** 2), bend: (vx * vz * gravity) / orbit ** 2 };
  }

  // the air on a shell or a chute, as in the planar entry equations: drag against the way it goes, and on a shell lift
  // square to that, of which its bank leaves the cosine in this plane. m/s² along x and z
  private glide(z: number, vx: number, vz: number): [number, number] {
    // too heavy and fast for the wind to matter, which would otherwise keep it from ever slowing to open the chute. a
    // wind aloft is strong enough to carry a chute, though
    const along = this.shelled || !this.world.aloft ? vx : vx - this.windOver(z);
    const speed = Math.hypot(along, vz);
    const { capsule, chute, thick } = this.world.shell!;
    const { drag, lift } = coefficients(capsule);
    let reach = drag * area(capsule.diameter); // the drag coefficient times its area, m²
    if (!this.shelled) reach += canopy(speed / SOUND) * area(chute);
    // half of density times that over mass, at the game's scale
    const braking = (SCALE * thick * this.world.density * this.airAt(z) * reach) / (2 * this.mass);
    const up = this.shelled ? LIFT * (lift / drag) * Math.cos(this.bank) * (vx < 0 ? -1 : 1) : 0;
    return [braking * speed * (-along - up * vz), braking * speed * (-vz + up * along)];
  }

  private windOver(z: number): number {
    return windAt(this.world, this.course, this.time, z - this.course.pad.z);
  }

  // the air's push on the lander as it is now, were it at this height and speed, m/s² along x and z. a probe under its
  // chute is taken to be let go of it now, which is what there is to decide
  private drift(z: number, vx: number, vz: number): [number, number] {
    const { density, drag, glider, mass } = this.world;
    const dropped = !!glider && this.cover === "chute";
    if (this.cover && !dropped) return this.glide(z, vx, vz);
    const along = vx - this.windOver(z);
    const reach = glider ? glider.plate : drag * this.reach;
    const braking = (density * this.airAt(z) * reach) / (2 * (dropped ? mass : this.mass));
    const speed = Math.hypot(along, vz);
    const lift = glider ? glider.glide * this.flap : 0;
    return [braking * speed * (-along - lift * vz), braking * speed * (-vz + lift * along)];
  }

  // what the geysers do to it as it is now: m/s² along x and z, and N·m of turning per kg. they push hardest up their
  // middle and near their foot, and out and over to whichever side it is on
  private spray(): [ax: number, az: number, twist: number] {
    const sum: [number, number, number] = [0, 0, 0];
    const { course, world } = this;
    for (const { x, phase } of course.plumes) {
      const up = this.z - Math.max(groundAt(course, x), world.liquid ?? 0);
      const wide = PLUME.width * (1 + up / PLUME.height);
      const side = wrapped(this.x - x, course.period) / wide;
      if (up < 0 || up > PLUME.height || Math.abs(side) > 1) continue;
      const push = eruption(phase, this.since) * (1 - up / PLUME.height) * (1 - side * side);
      sum[0] += PLUME.shove * push * side;
      sum[1] += PLUME.lift * push;
      sum[2] += PLUME.twist * push * side;
    }
    return sum;
  }

  // the water on a floe: it holds the floe up and level, and carries it along its drift
  private float(gravity: number): void {
    const { qpos, qvel } = this.data;
    const mass = this.model.body_mass[2]!;
    const [to, speed] = this.drifting(this.since);
    const { heave, heaveDrag, roll, rollDrag, hold } = BUOYANCY;
    this.data.qfrc_applied.set(
      [
        mass * (hold * (to - qpos[3]!) + 2 * Math.sqrt(hold) * (speed - qvel[3]!)),
        mass * gravity + heave * (this.course.pad.z - FLOE.height - qpos[4]!) - heaveDrag * qvel[4]!,
        -roll * qpos[5]! - rollDrag * qvel[5]!,
      ],
      3,
    );
  }

  // how a floe's deck is moving under the lander
  private deck(): typeof STILL {
    const { floe } = this;
    if (!floe) return STILL;
    const spin = this.data.qvel[5]!;
    return { vx: floe.vx, vz: this.data.qvel[4]! - spin * wrapped(this.x - floe.x, this.course.period), spin };
  }

  // where it would go were nothing more fired, dropped, or banked: the planar entry equations, in x and z, with the drag
  // area, bank, mass, and wind it has now. geysers are not foreseen
  forecast(): Forecast {
    const { world, course } = this;
    // a floe is met where it will have drifted to by then
    const floor = (at: number, after: number): number => {
      if (world.floe && Math.abs(wrapped(at - this.padAt(after), course.period)) <= FLOE.half) return course.pad.z;
      return Math.max(groundAt(course, at), world.liquid ?? 0);
    };
    let [x, z, vx, vz, time] = [this.x, this.z, this.vx, this.vz, 0];
    let above = z - REST - floor(x, 0);
    const path: Forecast["path"] = [[x, z]];
    while (time < AHEAD) {
      const [dx, dz] = this.drift(z, vx, vz);
      // short steps where the air is thick, or the drag would overshoot, and near the ground, or a peak would be missed
      let dt = Math.max(0.02, Math.min(0.5, (0.2 * Math.max(1, Math.hypot(vx, vz))) / (Math.hypot(dx, dz) + 1e-9)));
      if (z < RELIEF + REST) dt = Math.min(dt, 2 / (Math.abs(vx) + 1e-9));
      // by the midpoint
      const { pull, bend } = this.round(vx, vz);
      const [hz, hx, hv] = [z + (vz * dt) / 2, vx + ((dx - bend) * dt) / 2, vz + ((dz - pull) * dt) / 2];
      const [mx, mz] = this.drift(hz, hx, hv);
      const half = this.round(hx, hv);
      const [fromX, fromAbove] = [x, above];
      x += hx * dt;
      z += hv * dt;
      vx += (mx - half.bend) * dt;
      vz += (mz - half.pull) * dt;
      time += dt;
      above = z - REST - floor(x, time);
      if (above <= 0) {
        const share = fromAbove / (fromAbove - above);
        const at = fromX + (x - fromX) * share;
        const impact = { time: time - (1 - share) * dt, x: at, z: floor(at, time), speed: Math.hypot(vx, vz) };
        path.push([at, impact.z]);
        return { path, impact };
      }
      const [lastX, lastZ] = path.at(-1)!;
      if (Math.hypot(x - lastX, z - lastZ) >= (Math.abs(x - this.x) <= DRAWN ? FINE : COARSE)) path.push([x, z]);
    }
    return { path, impact: null };
  }

  // the angle a shell or a lander under a chute hangs at: shield first and tipped by its trim toward its lift, or upright
  private trimmed(): number {
    if (!this.shelled) return 0;
    const tip = (LIFT * this.world.shell!.capsule.trim * Math.PI) / 180;
    return Math.atan2(-this.vx, -this.vz) + tip * Math.cos(this.bank) * (this.vx < 0 ? -1 : 1);
  }

  // advances one timestep. `turn` is -1 (left), 0, or 1 (right)
  step(throttle: boolean, turn: number): void {
    if (this.verdict) return;
    const { data, world, course } = this;
    const { pull, bend } = this.round(this.vx, this.vz);
    this.model.opt.gravity[2] = -pull;

    let force = 0; // of the engines, N
    if (this.cover) force = this.shelled && throttle && this.burn > 0 ? RETRO * this.mass : 0;
    else if (this.fuel > 0 && throttle) force = world.thrust * (this.rig ? BRIDLED : 1);
    // not once a rover is on its way down, since holding a hover takes many
    if (force > 0 && !this.thrusting && !this.shelled && !this.rig) this.burns++;
    this.thrusting = force > 0;
    if (this.thrusting) this.started = true;
    // a shell's thrusters have fuel of their own
    if (this.thrusting && this.shelled) this.burn = Math.max(0, this.burn - STEP);
    else if (this.thrusting) {
      this.fuel = Math.max(0, this.fuel - (STEP * force) / world.thrust);
      this.weigh();
    }
    // a probe let go of its chute has only its flap to steer by
    const glider = this.cover ? undefined : world.glider;
    // a shell flies shield first and is steered by banking it, and under a chute the lander hangs upright
    if (this.shelled) this.bank = Math.max(0, Math.min(Math.PI, this.bank - turn * ROLL * STEP));
    else if (glider && !this.touching) this.flap = Math.max(-1, Math.min(1, this.flap + turn * FLAP * STEP));
    // a probe's weight sits low in its ball, which rights it once it is down
    const trim = this.cover ? this.trimmed() : glider ? (this.touching ? 0 : this.flap * LEAN) : undefined;
    if (trim !== undefined) turn = 0;
    // the thrusters hold the commanded rate, and rest on the ground so the lander can settle or tip. their torque goes
    // with the mass, so that every lander turns alike
    const heft = glider && this.touching ? 1 : this.mass / MASS;
    const rate = trim === undefined ? turn * TURN : Math.max(-TURN, Math.min(TURN, 2 * (trim - this.pitch)));
    // a sky crane holds itself up whatever its rover is touching
    const spin = this.rig ? this.rig.spins[0] : data.qvel[2]!;
    const torque = this.touching && !turn && !this.rig && !glider ? 0 : 4500 * (rate - spin);
    const wheel = Math.max(-WHEEL, Math.min(WHEEL, torque)) * heft;
    // shown while a turn is held, and while they stop one
    this.jet = this.cover || glider ? 0 : turn || (Math.abs(torque) > 300 ? Math.sign(torque) : 0);

    this.wind = this.windOver(this.z);
    if (this.rig) return this.lower(this.rig, force, wheel, pull);
    data.ctrl[0] = force;
    data.ctrl[1] = wheel;
    this.since += STEP;
    this.model.opt.wind[0] = this.wind;
    // MuJoCo's air is for the bare lander. a shell's and a probe's are worked out here
    const density = this.cover || glider ? 0 : world.density * world.drag * this.air;
    this.model.opt.density = density;
    const [vx, vz] = [this.vx, this.vz];
    const [ax, az] = this.cover ? this.glide(this.z, vx, vz) : glider ? this.drift(this.z, vx, vz) : [0, 0];
    const [px, pz, twist] = this.spray();
    data.qfrc_applied.set([(ax + px - bend) * this.mass, (az + pz) * this.mass, twist * this.mass]);
    if (world.floe) this.float(pull);

    this.arrival = { vx, vz };
    const under = this.deck();
    this.mujoco.mj_step(this.model, data);
    this.braked += STEP * (Math.hypot(ax, az) + Math.hypot(data.qfrc_passive[0]!, data.qfrc_passive[1]!) / this.mass);
    // what MuJoCo's air did to a bare lander, as a drag area, for a forecast to go on with
    const along = vx - this.wind;
    const speed = Math.hypot(along, vz);
    if (density && speed > 1) {
      const drag = -(data.qfrc_passive[0]! * along + data.qfrc_passive[1]! * vz) / speed;
      this.reach = (2 * drag) / (density * speed ** 2);
    }
    if (this.started) this.time += STEP;
    if (Math.abs(data.qpos[0]!) > course.period / 2) {
      const way = Math.sign(data.qpos[0]!);
      data.qpos[0] = data.qpos[0]! - way * course.period;
      this.laps += way;
    }
    // what touches the ground, and what touches a floe
    const sensed = data.sensordata;
    const meets = (i: number): boolean => sensed[i]! > 0 || (!!world.floe && sensed[3 + i]! > 0);
    const [hull, left, right] = [meets(0), meets(1), meets(2)];
    const aboard = !!world.floe && (sensed[3]! > 0 || sensed[4]! > 0 || sensed[5]! > 0);
    // a probe's ball takes a knock as well as its feet do
    const touching = left || right || (!!glider && hull);
    // rocking onto the other foot swings the lander sideways, so the speeds are only taken as it arrives. on a floe they
    // are those it has over the deck
    this.clear ||= !touching && this.altitude > HOP;
    if (touching && this.clear) {
      this.clear = false;
      const { vx: along, vz: rising } = aboard ? under : STILL;
      this.touchdown.vertical = Math.max(this.touchdown.vertical, rising - vz);
      this.touchdown.horizontal = Math.max(this.touchdown.horizontal, Math.abs(vx - along));
    }
    this.touching = touching;

    // by a floe the water is under the ground around, and elsewhere a lake is met as ground is
    const wet = world.floe
      ? this.z - REST < world.liquid! - 0.2
      : world.liquid !== undefined && this.altitude < 0.3 && this.z - REST <= world.liquid + 0.3;
    if (wet) return this.crash(world.floe ? "Went into the water" : "Splashed into a methane lake");
    const hit = touching || hull;
    if (this.cover && hit) {
      return this.crash(`Hit the ground still ${this.shelled ? "inside its heat shield" : "under its parachute"}`);
    }
    // a sky crane never lands, so anything it touches with its rover stowed wrecks it
    if (world.crane) {
      if (hit) this.crash("The sky crane hit the ground");
      return;
    }
    if (!glider && hull) return this.crash("The hull hit the ground");
    const most = glider ? PROBE : { crash: CRASH, skid: SKID };
    if (touching && this.touchdown.vertical > most.crash) return this.crash("Hit the ground too hard");
    if (touching && this.touchdown.horizontal > most.skid) return this.crash("Hit the ground moving sideways too fast");

    // one foot is not enough: a lander teetering on it moves slowly enough to look still. a probe may rest any way up
    const down = glider ? touching : left && right;
    // on a floe it is at rest once it goes as the deck does, and the deck has stopped tipping under it
    const held = aboard ? this.deck() : STILL;
    const resting = down && !this.thrusting && Math.hypot(this.vx - held.vx, this.vz - held.vz) < 0.15
      && Math.abs(data.qvel[2]! - held.spin) < 0.05 && Math.abs(held.spin) < 0.01;
    this.still = resting ? this.still + STEP : 0;
    if (this.still < 1) return;
    this.verdict = this.judged(this.touchdown.vertical, this.touchdown.horizontal, this, FOOT, glider ? "On the pad" : undefined);
  }

  // a timestep of a sky crane and its rover apart. it is the rover that lands, and once at rest it is cut free for the
  // crane to fly clear of
  private lower(rig: Rig, force: number, torque: number, gravity: number): void {
    const { world, course } = this;
    const rover = rig.rover;
    rig.step(force, torque, { gravity, density: world.density * world.drag * this.air, wind: this.wind });
    // flying clear costs no points
    if (!this.lowered) this.time += STEP;
    if (Math.abs(rig.stage.x) > course.period / 2) {
      const way = Math.sign(rig.stage.x);
      rig.shift(-way * course.period);
      this.laps += way;
    }
    if (this.lowered) return this.depart(rig);

    const contacts = rig.contacts;
    const touching = contacts.left || contacts.right;
    this.clear ||= !touching && this.rover!.altitude > HOP;
    if (touching && this.clear) {
      this.clear = false;
      this.touchdown.vertical = Math.max(this.touchdown.vertical, -rover.vz);
      this.touchdown.horizontal = Math.max(this.touchdown.horizontal, Math.abs(rover.vx));
    }
    this.touching = touching;

    if (contacts.stage) return this.broken(rig, "stage", "The sky crane hit the ground");
    if (contacts.between) return this.broken(rig, "stage", "The sky crane came down on its rover");
    // the rover's speeds are those it had going into the step, which are what it hit at
    const hit = (reason: string): void => this.broken(rig, "rover", reason, rover);
    if (contacts.deck) return hit("The rover landed on its deck");
    if (touching && this.touchdown.vertical > CRASH) return hit("The rover hit the ground too hard");
    if (touching && this.touchdown.horizontal > SKID) return hit("The rover hit the ground moving sideways too fast");

    const now = rig.rover;
    const resting = contacts.left && contacts.right && Math.hypot(now.vx, now.vz) < 0.15 && Math.abs(rig.spins[1]) < 0.05;
    this.still = resting ? this.still + STEP : 0;
    if (this.still < 1) return;
    rig.cut();
    const down = this.rover!;
    this.lowered = { x: this.x, z: this.z, vx: this.vx, vz: this.vz, pitch: this.pitch, time: this.time, rover: down };
    this.landing = this.judged(this.touchdown.vertical, this.touchdown.horizontal, down, AXLE, "Both ends of the rover on the pad");
  }

  // a timestep after the rover has been cut free, which ends with the crane far enough to the side, or down too near
  private depart(rig: Rig): void {
    const { contacts } = rig;
    if (contacts.between) return this.broken(rig, "stage", "The sky crane came down on its rover");
    const away = Math.abs(this.x - this.rover!.x);
    if (away >= AWAY) {
      const clear: Check = { name: "Sky crane flown clear", value: `${away.toFixed(0)} m`, passed: true };
      this.verdict = { ...this.landing!, checks: [...this.landing!.checks, clear] };
    } else if (contacts.stage) {
      this.broken(rig, "stage", "The sky crane came down beside its rover");
    }
  }

  private broken(rig: Rig, part: "stage" | "rover", reason: string, arrival: Pose = rig.stage): void {
    this.broke = part;
    this.arrival = arrival;
    this.crash(reason);
  }

  private crash(reason: string): void {
    this.verdict = { outcome: "Errored", reason, checks: [], points: [], score: 0 };
  }

  free(): void {
    this.rig?.free();
    this.data.delete();
    this.model.delete();
  }
}
