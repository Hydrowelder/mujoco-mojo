// a flight from start to verdict: the lander's MuJoCo model in one world, flown with a throttle and a turn command

import { FOOT, HALF, MASS, MJCF, RELIEF, REST, SAMPLES, SPAN, STEP } from "./model.generated";
import type { World } from "./worlds";

export { FOOT, HALF, REST, SPAN, STEP };

// the part of MuJoCo's bindings used here
export interface MjModel {
  hfield_data: Float32Array;
  opt: { gravity: Float64Array; density: number; wind: Float64Array };
  delete(): void;
}
export interface MjData {
  qpos: Float64Array;
  qvel: Float64Array;
  ctrl: Float64Array;
  qfrc_applied: Float64Array;
  sensordata: Float64Array;
  delete(): void;
}
export interface Mujoco {
  MjModel: { from_xml_string(xml: string): MjModel };
  MjData: new (model: MjModel) => MjData;
  mj_step(model: MjModel, data: MjData): void;
}

export const FUEL = 30; // s of full thrust
const TURN = 0.9; // commanded rate of turn, rad/s
const WHEEL = 3500; // most torque the turning has, N·m

export const LIMITS = { vertical: 5, horizontal: 0.75, tilt: 6 }; // m/s, m/s, degrees
export const CRASH = 10; // m/s down, past which touching the ground wrecks the lander
const HOP = 1; // m clear of the ground, past which coming down again is a new touchdown
export const PER_SECOND = 10; // points each second of a flight costs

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

export interface Course {
  ground: number[]; // heights in m, evenly spaced across the world
  pad: { x: number; z: number; half: number };
  start: { x: number; z: number; vx: number };
  wind: number; // the day's steady wind, m/s, positive to the right
  gusts: number[]; // noise the gusts on it follow
}

// a smooth curve through the knots, which repeat. their count is a power of 2
function smooth(knots: number[], at: number): number {
  const i = Math.floor(at);
  const f = at - i;
  const [a, b] = [knots[i & (knots.length - 1)]!, knots[(i + 1) & (knots.length - 1)]!];
  return a + (b - a) * f * f * (3 - 2 * f);
}

// the wind `time` seconds into a flight: the day's steady wind with gusts of up to half the world's strongest
export function windAt(world: World, { wind, gusts }: Course, time: number): number {
  return wind + world.wind * 0.5 * (0.7 * smooth(gusts, time / 3) + 0.3 * smooth(gusts, 20 + time / 0.8));
}

// everything about a flight's surroundings comes from the seed, by arithmetic every browser does alike
export function course(world: World, seed: string): Course {
  const rand = random(seed);
  const knots = Array.from({ length: 512 }, () => rand() * 2 - 1);
  const noise = (x: number, length: number): number => smooth(knots, x / length + length * 7.3);
  const side = rand() < 0.5 ? -1 : 1;
  const x = side * (20 + rand() * 80);
  const z = Math.max(world.height(x, noise), (world.liquid ?? 0) + 2);
  const ground = Array.from({ length: SAMPLES }, (_, i) => {
    const at = -SPAN + (2 * SPAN * i) / (SAMPLES - 1);
    // a sample to each side of the pad is flat too, so its edges are not slopes
    return Math.min(RELIEF, Math.max(0, Math.abs(at - x) <= world.padHalf + 2 ? z : world.height(at, noise)));
  });
  return {
    ground,
    pad: { x, z, half: world.padHalf },
    start: { x: x - side * (50 + rand() * 40), z: 95, vx: side * (2 + rand() * 4) },
    wind: (rand() * 2 - 1) * world.wind,
    gusts: Array.from({ length: 64 }, () => rand() * 2 - 1),
  };
}

// the ground's height at `x`, between the samples
export function heightAt(ground: number[], x: number): number {
  const at = Math.max(0, Math.min(ground.length - 1, ((x + SPAN) / (2 * SPAN)) * (ground.length - 1)));
  const i = Math.floor(at);
  const [a, b] = [ground[i]!, ground[Math.min(i + 1, ground.length - 1)]!];
  return a + (b - a) * (at - i);
}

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

export function judge(t: Touchdown, padHalf: number, fuel: number, time: number): Verdict {
  const checks: Check[] = [
    { name: "Both feet on the pad", value: `${t.offset.toFixed(1)} m out`, passed: t.offset <= padHalf },
    { name: "Vertical speed", value: `${t.vertical.toFixed(1)} m/s`, passed: t.vertical <= LIMITS.vertical },
    // to two places, as the limit is: one would show a miss by a little as a speed that seems to pass
    { name: "Horizontal speed", value: `${t.horizontal.toFixed(2)} m/s`, passed: t.horizontal <= LIMITS.horizontal },
    { name: "Tilt", value: `${t.tilt.toFixed(0)}°`, passed: t.tilt <= LIMITS.tilt },
  ];
  const passed = checks.every((c) => c.passed);
  const parts: [string, number][] = [
    ["Landing", 1000],
    ["Fuel left", (500 * fuel) / FUEL],
    ["Soft touchdown", 200 * (1 - t.vertical / LIMITS.vertical)],
    ["Near the middle", 200 * (1 - (t.offset - FOOT) / (padHalf - FOOT))],
    ["Time", -PER_SECOND * time],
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

export class Flight {
  fuel = FUEL;
  time = 0;
  thrusting = false;
  jet = 0; // which way the side thrusters are turning the lander: -1, 0, or 1
  wind: number; // as it blows now, m/s
  verdict: Verdict | null = null;
  arrival = { vx: 0, vz: 0 }; // the speeds going into the latest step, which after a crash are those it hit at
  private readonly model: MjModel;
  private readonly data: MjData;
  private touchdown = { vertical: 0, horizontal: 0 };
  private touching = false;
  private clear = true; // whether the next touch is a touchdown rather than a bounce
  private still = 0;

  constructor(
    private readonly mujoco: Mujoco,
    readonly world: World,
    readonly course: Course,
  ) {
    // the model is built to weigh MASS, so every geom is scaled to make it weigh what this world's lander does
    const xml = MJCF.replace(/mass="([\d.]+)"/g, (_, mass: string) => `mass="${(Number(mass) * world.mass) / MASS}"`);
    this.model = mujoco.MjModel.from_xml_string(xml);
    this.model.opt.gravity[2] = -world.gravity;
    this.model.opt.density = world.density * world.drag;
    this.wind = windAt(world, course, 0);
    // the two rows of the height field are the same profile
    const heights = course.ground.map((h) => h / RELIEF);
    this.model.hfield_data.set([...heights, ...heights]);
    this.data = new mujoco.MjData(this.model);
    this.data.qpos.set([course.start.x, course.start.z, 0]);
    this.data.qvel.set([course.start.vx, 0, 0]);
  }

  get x(): number {
    return this.data.qpos[0]!;
  }
  get z(): number {
    return this.data.qpos[1]!;
  }
  get pitch(): number {
    return this.data.qpos[2]!;
  }
  get vx(): number {
    return this.data.qvel[0]!;
  }
  get vz(): number {
    return this.data.qvel[1]!;
  }
  // the soles' height over the ground under the middle
  get altitude(): number {
    return this.z - REST - heightAt(this.course.ground, this.x);
  }

  // advances one timestep. `turn` is -1 (left), 0, or 1 (right)
  step(throttle: boolean, turn: number): void {
    if (this.verdict) return;
    const { data, world } = this;
    this.thrusting = throttle && this.fuel > 0;
    if (this.thrusting) this.fuel = Math.max(0, this.fuel - STEP);
    data.ctrl[0] = this.thrusting ? world.thrust : 0;
    // the thrusters hold the commanded rate, and rest on the ground so the lander can settle or tip. their torque goes
    // with the mass, so that every lander turns alike
    const heft = world.mass / MASS;
    const torque = this.touching && !turn ? 0 : 4500 * (turn * TURN - data.qvel[2]!);
    data.ctrl[1] = Math.max(-WHEEL, Math.min(WHEEL, torque)) * heft;
    // shown while a turn is held, and while they stop one
    this.jet = turn || (Math.abs(torque) > 300 ? Math.sign(torque) : 0);

    this.wind = windAt(world, this.course, this.time);
    this.model.opt.wind[0] = this.wind;
    const [vx, vz] = [this.vx, this.vz];
    this.arrival = { vx, vz };
    this.mujoco.mj_step(this.model, data);
    this.time += STEP;
    const [hull, left, right] = data.sensordata;
    const touching = left! > 0 || right! > 0;
    // rocking onto the other foot swings the lander sideways, so the speeds are only taken as it arrives
    this.clear ||= !touching && this.altitude > HOP;
    if (touching && this.clear) {
      this.clear = false;
      this.touchdown.vertical = Math.max(this.touchdown.vertical, -vz);
      this.touchdown.horizontal = Math.max(this.touchdown.horizontal, Math.abs(vx));
    }
    this.touching = touching;

    const lake = world.liquid !== undefined && this.altitude < 0.3 && this.z - REST <= world.liquid + 0.3;
    if (lake) return this.crash("Splashed into a methane lake");
    if (hull! > 0) return this.crash("The hull hit the ground");
    if (touching && this.touchdown.vertical > CRASH) return this.crash("Hit the ground too hard");

    // one foot is not enough: a lander teetering on it moves slowly enough to look still
    const resting = left! > 0 && right! > 0 && !this.thrusting && Math.hypot(this.vx, this.vz) < 0.15 && Math.abs(data.qvel[2]!) < 0.05;
    this.still = resting ? this.still + STEP : 0;
    if (this.still < 1) return;
    const offset = Math.abs(this.x - this.course.pad.x) + FOOT * Math.cos(this.pitch);
    const tilt = Math.abs((this.pitch * 180) / Math.PI);
    this.verdict = judge({ ...this.touchdown, tilt, offset }, this.course.pad.half, this.fuel, this.time);
  }

  private crash(reason: string): void {
    this.verdict = { outcome: "Errored", reason, checks: [], points: [], score: 0 };
  }

  free(): void {
    this.data.delete();
    this.model.delete();
  }
}
