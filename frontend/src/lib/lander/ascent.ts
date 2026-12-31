// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// the Saturn V's climb, flown in a plane around the Earth. the masses, thrusts, and specific impulses are the public figures
// of Wikipedia's Saturn V article. mission time runs faster than the game's, so that a climb takes about a minute and a half

const G0 = 9.80665; // m/s²
const EARTH = 6.371e6; // m
const SCALE_HEIGHT = 8500; // of the air, m
const DRAG = 40; // drag coefficient times frontal area, m²
const TURN = (8 * Math.PI) / 180; // rad per s of game time
const MOST = (110 * Math.PI) / 180; // past level, so that a climb can be flattened
const LIGHT = 3; // mission s from a stage letting go to the next one's engines
const PIECE = 0.05; // most mission s flown at once

export interface Stage {
  name: string;
  thrust: number; // N, at sea level for the first and in vacuum for the others
  isp: [sea: number, vacuum: number]; // s
  dry: number; // kg
  propellant: number; // kg
  warp: number; // mission s to each s of the game
}

export const STAGES: readonly Stage[] = [
  { name: "S-IC", thrust: 33.36e6, isp: [263, 304], dry: 137_000, propellant: 2_077_000, warp: 6 },
  { name: "S-II", thrust: 4.4e6, isp: [424, 424], dry: 43_000, propellant: 427_000, warp: 12 },
  { name: "S-IVB", thrust: 1.0e6, isp: [424, 424], dry: 15_200, propellant: 105_300, warp: 16 },
];
export const PAYLOAD = 43_500; // kg, the spacecraft sent to the Moon
export const TOWER = 4_200; // kg of the escape tower, which goes with the first stage
export const SPIN = 408; // m/s, how fast the Earth's spin already carries the pad to the east, which is to the right

// the speeds, m/s, that mark how well it went
export const ORBITAL = 7800;
export const TO_THE_MOON = 10_800;

const GM = G0 * EARTH ** 2; // the Earth's gravitational parameter, m³/s²
export const SPACE = 100_000; // m, above which the air takes next to nothing from an orbit

type Path = [around: number, altitude: number][]; // rad on around the Earth from here, and m

// the speed of sound in the standard atmosphere, as m/s at each of these altitudes
const SOUND: [altitude: number, speed: number][] =
  [[0, 340], [11_000, 295], [20_000, 295], [32_000, 303], [47_000, 330], [51_000, 330], [71_000, 294], [85_000, 274]];

// how many times the speed of sound it goes through the air, which turns with the Earth
export function mach({ h, vx, vz }: Pick<Ascent, "h" | "vx" | "vz">): number {
  const next = SOUND.findIndex(([altitude]) => altitude > h);
  const [low, slow] = SOUND.at(next < 0 ? -1 : Math.max(0, next - 1))!;
  const [high, fast] = SOUND[next] ?? [low, slow];
  const sound = high > low ? slow + ((fast - slow) * (h - low)) / (high - low) : slow;
  return Math.hypot(vx - SPIN, vz) / sound;
}

export interface Coast {
  lowest: number; // the altitude it would dip to, m, below 0 if it would hit the ground
  highest: number; // and climb to, endless if it escapes
  escapes: boolean;
  falls?: number; // mission s until it would be back on the ground
  toApogee?: number; // mission s until it would be at its highest, if it will be
  toPerigee?: number; // and at its lowest, which under the ground it never is
  path: Path; // where it would go: once around, or until it hits
  conic: Path; // the whole of the ellipse, parabola, or hyperbola that is on
}

// where it would go from here with its engines off, along Kepler's orbit, with no air
export function coast({ h, vx, vz }: Pick<Ascent, "h" | "vx" | "vz">): Coast {
  const r = EARTH + h;
  // never quite straight up or down, which has no orbit to speak of
  const across = Math.max(1, Math.abs(vx));
  const p = (r * across) ** 2 / GM;
  const [cos, sin] = [p / r - 1, (r * across * vz) / GM]; // of the angle past the low point, each times `e`
  const e = Math.hypot(cos, sin);
  const from = Math.atan2(sin, cos);
  const lowest = p / (1 + e) - EARTH;
  const inverse = 2 / r - (across ** 2 + vz ** 2) / GM; // of the orbit's half length
  const escapes = inverse <= 0;
  let turn = 2 * Math.PI;
  let falls: number | undefined;
  let toApogee: number | undefined;
  let toPerigee: number | undefined;
  // how far from the middle of its ellipse, or hyperbola, it is in the terms Kepler's equation takes
  const rising = r * vz * Math.sqrt(Math.abs(inverse) / GM);
  const rate = Math.sqrt(GM * Math.abs(inverse) ** 3);
  if (!escapes) {
    // Kepler's equation, for the time between here and there
    const mean = (radius: number, climbing: number): number => Math.atan2(climbing, 1 - radius * inverse) - climbing;
    const until = (then: number): number => ((then - mean(r, rising) + 4 * Math.PI) % (2 * Math.PI)) / rate;
    if (lowest < 0) {
      const down = -Math.acos(Math.max(-1, Math.min(1, (p / EARTH - 1) / e)));
      turn = (down - from + 4 * Math.PI) % (2 * Math.PI);
      falls = until(mean(EARTH, -Math.sqrt(Math.max(0, e ** 2 - (1 - EARTH * inverse) ** 2))));
    }
    // what would come after it is back on the ground never does
    const reached = (s: number): number | undefined => (falls === undefined || s <= falls ? s : undefined);
    [toApogee, toPerigee] = [reached(until(Math.PI)), reached(until(0))];
  } else if (vz < 0 && lowest >= 0) {
    // the hyperbola's form of it, on the way in to its one low point
    toPerigee = (Math.asinh(rising / e) - rising) / rate;
  }
  // the points from `start` rad past the low point and on for `sweep` more, as far as they are near enough to be drawn.
  // it stops at the first to go too far, so that no line is drawn across to where it comes back
  const points = (start: number, sweep: number): Path => {
    const path: Path = [];
    for (let i = 0; i <= 96; i++) {
      const at = start + (sweep * i) / 96;
      const under = 1 + e * Math.cos(at);
      if (under > 0 && p / under <= 12 * EARTH) path.push([at - from, p / under - EARTH]);
      else if (path.length) break;
    }
    return path;
  };
  // an open orbit only reaches the angle its asymptotes make
  const widest = e < 1 ? Math.PI : Math.acos(-1 / e);
  return {
    lowest,
    highest: escapes ? Infinity : p / Math.max(1e-12, 1 - e) - EARTH,
    escapes,
    falls,
    toApogee,
    toPerigee,
    path: points(from, escapes ? widest - from : turn),
    conic: points(-widest, 2 * widest),
  };
}

export class Ascent {
  stage = 0;
  propellant = STAGES[0]!.propellant;
  x = 0; // downrange, m
  h = 0; // altitude, m
  vx = SPIN; // sideways, to the right, m/s
  vz = 0;
  pitch = 0; // rad from upright, positive to the right
  time = 0; // mission s since it lifted off
  clock = 0; // game s since it lifted off
  thrust = 0; // N as it is now
  crashed = false;
  impact = { vx: 0, vz: 0 }; // m/s over the ground and up, as it hit
  readonly staged: number[] = []; // the game time each spent stage let go
  private lighting = 0; // mission s until the engines of a new stage light

  private get last(): boolean {
    return this.stage === STAGES.length - 1;
  }
  get over(): boolean {
    return this.crashed || (this.last && this.propellant <= 0);
  }
  // whether it is time for the next stage
  get spent(): boolean {
    return !this.last && this.propellant <= 0;
  }
  // kg, of everything still attached
  get mass(): number {
    const above = STAGES.slice(this.stage + 1).reduce((sum, s) => sum + s.dry + s.propellant, 0);
    return PAYLOAD + (this.stage ? 0 : TOWER) + STAGES[this.stage]!.dry + this.propellant + above;
  }

  // lets the stage go, with whatever is left in it
  separate(): boolean {
    if (this.over || this.last) return false;
    this.stage++;
    this.propellant = STAGES[this.stage]!.propellant;
    this.staged.push(this.clock);
    this.lighting = LIGHT;
    this.thrust = 0;
    return true;
  }

  // flies `dt` s of the game. `turn` is -1 (left), 0, or 1 (right)
  step(dt: number, turn: number): void {
    if (this.over) return;
    this.pitch = Math.max(-MOST, Math.min(MOST, this.pitch + turn * TURN * dt));
    this.clock += dt;
    for (let left = dt * STAGES[this.stage]!.warp; left > 1e-9 && !this.over; left -= PIECE) this.advance(Math.min(left, PIECE));
    if (this.over) this.thrust = 0;
  }

  private advance(s: number): void {
    const { thrust, isp: [sea, vacuum] } = STAGES[this.stage]!;
    const air = Math.exp(-Math.max(0, this.h) / SCALE_HEIGHT); // as a share of sea level's
    this.thrust = 0;
    if (this.lighting > 0) this.lighting -= s;
    else if (this.propellant > 0) {
      // the flow is steady, and the thrust it gives grows as the air thins
      const flow = thrust / (sea * G0);
      this.thrust = flow * G0 * (vacuum - (vacuum - sea) * air);
      this.propellant = Math.max(0, this.propellant - flow * s);
    }

    const r = EARTH + this.h;
    const push = this.thrust / this.mass;
    // the air turns with the Earth
    const through = this.vx - SPIN;
    const drag = (0.5 * 1.225 * air * Math.hypot(through, this.vz) * DRAG) / this.mass;
    // around a ball: going sideways takes from gravity, and climbing while doing so takes from the sideways speed
    const ax = push * Math.sin(this.pitch) - drag * through - (this.vx * this.vz) / r;
    const az = push * Math.cos(this.pitch) - drag * this.vz - G0 * (EARTH / r) ** 2 + this.vx ** 2 / r;
    this.vx += ax * s;
    this.vz += az * s;
    this.x += (this.vx - SPIN) * s; // over the ground
    this.h += this.vz * s;
    this.time += s;
    if (this.h > 0) return;
    // coming back down, or laid over while still on the ground
    if (this.vz < -1 || Math.abs(this.pitch) > 1) {
      this.crashed = true;
      this.impact = { vx: this.vx - SPIN, vz: this.vz };
    }
    this.h = 0;
    this.vz = Math.max(0, this.vz);
    this.vx = SPIN;
  }
}
