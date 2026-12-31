// a flight from orbit to verdict: the lander's MuJoCo model in one world, flown with a throttle and a turn command

import { area, canopy, coefficients } from "./aero";
import { EDGE, FOOT, HALF, MASS, MJCF, RELIEF, REST, SAMPLES, SPAN, STEP } from "./model.generated";
import type { World } from "./worlds";

export { FOOT, HALF, REST, SPAN, STEP };

// the part of MuJoCo's bindings used here
export interface MjModel {
  hfield_data: Float32Array;
  opt: { gravity: Float64Array; density: number; wind: Float64Array };
  body_mass: Float64Array;
  body_inertia: Float64Array; // three for each body
  body_subtreemass: Float64Array;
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

export const FUEL = 30; // s of full thrust, which every tank counts as for a score
const TURN = 0.9; // commanded rate of turn, rad/s
const WHEEL = 3500; // most torque the turning has, N·m
const BRAKING = (75 * Math.PI) / 180; // how far back a lander lies in orbit, its engine ahead

const ENTRY = 400; // m over the pad a flight into air starts at
const LOW_ORBIT = 100; // m over the pad an orbit runs with no air under it
export const CHUTE_SPEED = 35; // m/s, the fastest a drogue chute can be opened at, and under which nothing glows
const RETRO = 2.5; // what a shell's own thrusters give, m/s²
const ROLL = 1.6; // how fast a shell banks, rad/s
const SCALE = 100; // the game's heights are a hundredth of the real ones, so its air brakes this much harder per meter
const SOUND = CHUTE_SPEED / 1.7; // m/s: a chute opens at about Mach 1.7, as Curiosity's did

export const HOVER = 1; // s a sky crane has to hang still before it can lower its rover
const CLEAR = 2; // m over the ground a sky crane keeps its rover, m
const CLIMB = 1.5; // how fast a sky crane's computer climbs and sinks, m/s
const CATCH = 3; // m/s up or down, under which the computer can take the height

export const LIMITS = { vertical: 5, horizontal: 0.75, tilt: 6 }; // m/s, m/s, degrees
export const CRASH = 10; // m/s down, past which touching the ground wrecks the lander
export const SKID = 5; // and sideways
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
  ground: number[]; // heights in m, evenly spaced from -span to span
  span: number;
  period: number; // how far around the world is, m
  pad: { x: number; z: number; half: number };
  start: { x: number; z: number; vx: number; pitch: number };
  wind: number; // the day's steady wind, m/s, positive to the right
  gusts: number[]; // noise the gusts on it follow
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

// the wind `time` seconds into a flight: the day's steady wind with gusts of up to half the world's strongest
export function windAt(world: World, { wind, gusts }: Course, time: number): number {
  return wind + world.wind * 0.5 * (0.7 * smooth(gusts, time / 3) + 0.3 * smooth(gusts, 20 + time / 0.8));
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
  const z = Math.max(world.height(x, noise), (world.liquid ?? 0) + 2);
  const ground = Array.from({ length: SAMPLES }, (_, i) => {
    const at = -EDGE + (2 * EDGE * i) / (SAMPLES - 1);
    // a sample to each side of the pad is flat too, so its edges are not slopes
    return Math.min(RELIEF, Math.max(0, Math.abs(wrapped(at - x, period)) <= world.padHalf + 2 ? z : world.height(at, noise)));
  });
  return {
    ground,
    span: EDGE,
    period,
    pad: { x, z, half: world.padHalf },
    // it comes around from well short of the pad, always to the right, above the air
    start: { x: wrapped(x - (1600 + rand() * 400), period), z: z + (world.density ? ENTRY : LOW_ORBIT) + 10, vx: world.orbit, pitch: -BRAKING },
    wind: (rand() * 2 - 1) * world.wind,
    gusts: Array.from({ length: 64 }, () => rand() * 2 - 1),
  };
}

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

export function judge(t: Touchdown, padHalf: number, fuel: number, time: number, onPad = "Both feet on the pad"): Verdict {
  const checks: Check[] = [
    { name: onPad, value: `${t.offset.toFixed(1)} m out`, passed: t.offset <= padHalf },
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

// where something was let go of, and how it was moving
export interface Release {
  x: number;
  z: number;
  vx: number;
  vz: number;
  pitch: number;
  time: number; // s into the flight
}

export class Flight {
  readonly tank: number; // s of full thrust it starts with
  fuel: number;
  time = 0;
  started = false; // whether the clock runs. it waits for the first burn
  thrusting = false;
  jet = 0; // which way the side thrusters are turning the lander: -1, 0, or 1
  wind: number; // as it blows now, m/s
  verdict: Verdict | null = null;
  arrival = { vx: 0, vz: 0 }; // the speeds going into the latest step, which after a crash are those it hit at
  cover: "shell" | "chute" | null; // what it is still in: its heat shield, or the backshell hanging under a chute
  burn: number; // s its shell's thrusters can still fire
  bank = Math.PI / 2; // rad a shell is rolled from lifting straight up, which starts it lifting to the side
  holding = false; // whether a sky crane's computer has its height
  hover = 0; // s it has hung still enough to lower its rover
  shed: Release | null = null; // where the chute opened and pulled the heat shield off
  cut: Release | null = null; // where the chute was let go
  lowered: (Release & { altitude: number }) | null = null; // where the rover was let go
  private readonly model: MjModel;
  private readonly data: MjData;
  private readonly loaded: { mass: Float64Array; inertia: Float64Array; subtree: Float64Array }; // as the model was built
  private readonly full: number; // what it weighs as it starts, kg
  private laps = 0; // times it has crossed the seam, to the right
  private touchdown = { vertical: 0, horizontal: 0 };
  private touching = false;
  private clear = true; // whether the next touch is a touchdown rather than a bounce
  private still = 0;

  constructor(
    private readonly mujoco: Mujoco,
    readonly world: World,
    readonly course: Course,
  ) {
    this.cover = world.shell ? "shell" : null;
    this.burn = world.shell?.burn ?? 0;
    this.full = world.mass + (world.shell?.mass ?? 0);
    // the model is built to weigh MASS, so every geom is scaled to make it weigh what this world's lander does
    const xml = MJCF.replace(/mass="([\d.]+)"/g, (_, mass: string) => `mass="${(Number(mass) * this.full) / MASS}"`);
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
  }

  // counted on past the seam, so that it never jumps
  get x(): number {
    return this.data.qpos[0]! + this.laps * this.course.period;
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
  get speed(): number {
    return Math.hypot(this.vx, this.vz);
  }
  // the soles' height over the ground under the middle
  get altitude(): number {
    return this.z - REST - groundAt(this.course, this.x);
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
    const { scaleHeight } = this.world;
    return scaleHeight && this.started ? Math.exp((this.course.pad.z - this.z) / scaleHeight) : 0;
  }
  // how hot the air runs on it, 0 to 1. it goes as Sutton and Graves' heating does, with the root of the air's density and
  // the cube of the speed, and has stopped glowing by the time a chute can open
  get heat(): number {
    const over = this.speed ** 3 - CHUTE_SPEED ** 3;
    return Math.max(0, Math.min(1, (3 * Math.sqrt(this.air) * over) / this.world.orbit ** 3));
  }

  // gives the model the lander's mass as it is now
  private weigh(): void {
    const share = this.mass / this.full;
    const { model, loaded } = this;
    loaded.mass.forEach((mass, i) => (model.body_mass[i] = mass * share));
    loaded.inertia.forEach((inertia, i) => (model.body_inertia[i] = inertia * share));
    loaded.subtree.forEach((mass, i) => (model.body_subtreemass[i] = mass * share));
  }

  // does what comes next: opens the chute once slow enough, cuts it away, or lowers the rover once hanging still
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
    if (this.hover < HOVER) return null;
    this.lowered = { ...release, altitude: this.altitude };
    this.thrusting = false;
    this.jet = 0;
    const verdict = this.judged(Math.abs(this.vz), Math.abs(this.vx), "Both ends of the rover on the pad");
    this.verdict = verdict;
    return "rover";
  }

  private judged(vertical: number, horizontal: number, onPad?: string): Verdict {
    const { course } = this;
    const offset = Math.abs(wrapped(this.x - course.pad.x, course.period)) + FOOT * Math.cos(this.pitch);
    const tilt = Math.abs((this.pitch * 180) / Math.PI);
    // as a share of the tank, so that every lander's fuel is worth the same
    return judge({ vertical, horizontal, tilt, offset }, course.pad.half, (this.fuel / this.tank) * FUEL, this.time, onPad);
  }

  // the thrust a sky crane's computer gives to climb, sink, or hang, against `pull` m/s² of gravity, N
  private steady(climb: boolean, sink: boolean, pull: number): number {
    let want = climb ? CLIMB : sink ? -CLIMB : 0;
    // the rover is kept off the ground
    if (this.altitude < CLEAR) want = Math.max(want, 0.5);
    const force = (this.mass * (pull + 4 * (want - this.vz))) / Math.max(0.5, Math.cos(this.pitch));
    return Math.max(0, Math.min(this.world.thrust, force));
  }

  // the air on a shell or a chute, as in the planar entry equations: drag against the way it goes, and on a shell lift
  // square to that, of which its bank leaves the cosine in this plane. m/s² along x and z
  private glide(): [number, number] {
    // too heavy and fast for the wind to matter, which would otherwise keep it from ever slowing to open the chute
    const [vx, vz, speed] = [this.vx, this.vz, this.speed];
    const { capsule, chute, thick } = this.world.shell!;
    const { drag, lift } = coefficients(capsule);
    let reach = drag * area(capsule.diameter); // the drag coefficient times its area, m²
    if (!this.shelled) reach += canopy(speed / SOUND) * area(chute);
    // half of density times that over mass, at the game's scale
    const braking = (SCALE * thick * this.world.density * this.air * reach) / (2 * this.mass);
    const up = this.shelled ? (lift / drag) * Math.cos(this.bank) * (vx < 0 ? -1 : 1) : 0;
    return [braking * speed * (-vx - up * vz), braking * speed * (-vz + up * vx)];
  }

  // the angle a shell or a lander under a chute hangs at: shield first and tipped by its trim toward its lift, or upright
  private trimmed(): number {
    if (!this.shelled) return 0;
    const tip = (this.world.shell!.capsule.trim * Math.PI) / 180;
    return Math.atan2(-this.vx, -this.vz) + tip * Math.cos(this.bank) * (this.vx < 0 ? -1 : 1);
  }

  // advances one timestep. `turn` is -1 (left), 0, or 1 (right), and `sink` is only heard by a sky crane
  step(throttle: boolean, turn: number, sink = false): void {
    if (this.verdict) return;
    const { data, world, course } = this;
    // on flat ground, going around is taken off gravity: all of it at the orbit's speed, none when still
    const pull = world.gravity * Math.max(0, 1 - (this.vx / world.orbit) ** 2);
    this.model.opt.gravity[2] = -pull;

    let force = 0; // of the engines, N
    if (this.cover) force = this.shelled && throttle && this.burn > 0 ? RETRO * this.mass : 0;
    else if (this.fuel > 0) force = this.holding ? this.steady(throttle, sink, pull) : throttle ? world.thrust : 0;
    this.thrusting = force > 0;
    if (this.thrusting) this.started = true;
    // a shell's thrusters have fuel of their own
    if (this.thrusting && this.shelled) this.burn = Math.max(0, this.burn - STEP);
    else if (this.thrusting) {
      this.fuel = Math.max(0, this.fuel - (STEP * force) / world.thrust);
      this.weigh();
    }
    data.ctrl[0] = force;

    // a shell flies shield first and is steered by banking it, and under a chute the lander hangs upright
    if (this.shelled) this.bank = Math.max(0, Math.min(Math.PI, this.bank - turn * ROLL * STEP));
    const trim = this.cover ? this.trimmed() : undefined;
    if (this.cover) turn = 0;
    // the thrusters hold the commanded rate, and rest on the ground so the lander can settle or tip. their torque goes
    // with the mass, so that every lander turns alike
    const heft = this.mass / MASS;
    const rate = trim === undefined ? turn * TURN : Math.max(-TURN, Math.min(TURN, 2 * (trim - this.pitch)));
    const torque = this.touching && !turn ? 0 : 4500 * (rate - data.qvel[2]!);
    data.ctrl[1] = Math.max(-WHEEL, Math.min(WHEEL, torque)) * heft;
    // shown while a turn is held, and while they stop one
    this.jet = this.cover ? 0 : turn || (Math.abs(torque) > 300 ? Math.sign(torque) : 0);

    this.wind = windAt(world, course, this.time);
    this.model.opt.wind[0] = this.wind;
    // MuJoCo's air is for the bare lander. a shell's is worked out here
    this.model.opt.density = this.cover ? 0 : world.density * world.drag * this.air;
    const [ax, az] = this.cover ? this.glide() : [0, 0];
    const [vx, vz] = [this.vx, this.vz];
    // the other half of going round a world whose radius is what makes its orbit's speed: falling speeds it along
    const bend = (vx * vz * world.gravity) / world.orbit ** 2;
    data.qfrc_applied.set([(ax - bend) * this.mass, az * this.mass, 0]);

    this.arrival = { vx, vz };
    this.mujoco.mj_step(this.model, data);
    if (this.started) this.time += STEP;
    if (Math.abs(data.qpos[0]!) > course.period / 2) {
      const way = Math.sign(data.qpos[0]!);
      data.qpos[0] = data.qpos[0]! - way * course.period;
      this.laps += way;
    }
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
    const hit = touching || hull! > 0;
    if (this.cover && hit) {
      return this.crash(`Hit the ground still ${this.shelled ? "inside its heat shield" : "under its parachute"}`);
    }
    if (world.crane !== undefined) {
      // a sky crane never lands, so anything it touches wrecks it
      if (hit) return this.crash("The sky crane hit the ground");
      if (!this.cover) this.hang(world.crane);
      return;
    }
    if (hull! > 0) return this.crash("The hull hit the ground");
    if (touching && this.touchdown.vertical > CRASH) return this.crash("Hit the ground too hard");
    if (touching && this.touchdown.horizontal > SKID) return this.crash("Hit the ground moving sideways too fast");

    // one foot is not enough: a lander teetering on it moves slowly enough to look still
    const resting = left! > 0 && right! > 0 && !this.thrusting && this.speed < 0.15 && Math.abs(data.qvel[2]!) < 0.05;
    this.still = resting ? this.still + STEP : 0;
    if (this.still < 1) return;
    this.verdict = this.judged(this.touchdown.vertical, this.touchdown.horizontal);
  }

  // a sky crane within its bridle's reach of the ground takes the height, and counts how long it has hung still
  private hang(reach: number): void {
    const { altitude } = this;
    if (this.fuel <= 0 || altitude > reach + 8) this.holding = false;
    else if (altitude <= reach && altitude > 0.5 && Math.abs(this.vz) <= CATCH) this.holding = true;
    const tilt = Math.abs((this.pitch * 180) / Math.PI);
    const still =
      this.holding && altitude >= CLEAR - 0.1 && altitude <= reach && tilt <= LIMITS.tilt &&
      Math.abs(this.vx) <= LIMITS.horizontal && Math.abs(this.vz) <= LIMITS.horizontal;
    this.hover = still ? this.hover + STEP : 0;
  }

  private crash(reason: string): void {
    this.verdict = { outcome: "Errored", reason, checks: [], points: [], score: 0 };
  }

  free(): void {
    this.data.delete();
    this.model.delete();
  }
}
