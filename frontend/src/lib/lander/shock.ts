// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// the angles of the shocks a body makes in air going faster than sound, as in NACA Report 1135

const GAMMA = 1.4; // of air
const SQUARE = Math.PI / 2;
const HALVINGS = 30; // to find a shock angle by
const PIECE = 0.005; // rad stepped at a time through the flow about a cone

// how far a shock at `beta` rad turns air arriving at Mach `mach`, rad
function turned(mach: number, beta: number): number {
  const [m, across] = [mach ** 2, (mach * Math.sin(beta)) ** 2 - 1];
  return Math.atan((2 * across) / (Math.tan(beta) * (m * (GAMMA + Math.cos(2 * beta)) + 2)));
}

// the shock angle that turns air the most, rad
function steepest(mach: number): number {
  const [m, g] = [mach ** 2, GAMMA + 1];
  const root = Math.sqrt(g * ((g * m ** 2) / 16 + ((GAMMA - 1) * m) / 2 + 1));
  return Math.asin(Math.sqrt(((g * m) / 4 - 1 + root) / (GAMMA * m)));
}

// the half angle of the cone whose shock lies at `beta`, rad, by stepping Taylor and Maccoll's equation in from the shock
// until the air runs along a surface
function coneUnder(mach: number, beta: number): number {
  const turn = turned(mach, beta);
  const before = (mach * Math.sin(beta)) ** 2;
  const behind = Math.sqrt((1 + ((GAMMA - 1) / 2) * before) / (GAMMA * before - (GAMMA - 1) / 2)) / Math.sin(beta - turn);
  // as a share of the speed it would reach flowing into a vacuum
  const speed = 1 / Math.sqrt(2 / ((GAMMA - 1) * behind ** 2) + 1);
  const rates = (angle: number, out: number, around: number): [number, number] => {
    const sound = ((GAMMA - 1) / 2) * (1 - out ** 2 - around ** 2);
    return [around, (around ** 2 * out - sound * (2 * out + around / Math.tan(angle))) / (sound - around ** 2)];
  };
  let [angle, out, around] = [beta, speed * Math.cos(beta - turn), -speed * Math.sin(beta - turn)];
  while (angle > PIECE) {
    const [a, b] = rates(angle, out, around);
    const [c, d] = rates(angle - PIECE / 2, out - (PIECE / 2) * a, around - (PIECE / 2) * b);
    const next = around - PIECE * d;
    if (next >= 0) return angle - (PIECE * around) / (around - next);
    [angle, out, around] = [angle - PIECE, out - PIECE * c, next];
  }
  return 0;
}

type Body = (mach: number, beta: number) => number; // the half angle that a shock at `beta` rad makes room for

// where `over` first turns true between `low` and `high`
function halving(low: number, high: number, over: (at: number) => boolean): number {
  for (let i = 0; i < HALVINGS; i++) {
    const middle = (low + high) / 2;
    if (over(middle)) high = middle;
    else low = middle;
  }
  return (low + high) / 2;
}

const holds = (mach: number, half: number, body: Body): boolean => body(mach, steepest(mach)) >= half;

const lying = (mach: number, half: number, body: Body): number =>
  halving(Math.asin(1 / mach), steepest(mach), (beta) => body(mach, beta) > half);

// the Mach a shock can first stay on a body at, and its angle there, kept since they are slow to find
const attaches = new Map<string, [mach: number, angle: number]>();

// the angle from the flow, rad, of the shock that gives `half` rad of body
function fitting(mach: number, half: number, body: Body): number {
  if (mach <= 1) return SQUARE;
  const key = `${body.name} ${half}`;
  let attach = attaches.get(key);
  if (!attach) {
    // a hair past where it first holds, so that there is an angle to find
    const first = halving(1, 50, (at) => holds(at, half, body)) + 1e-6;
    attaches.set(key, (attach = [first, lying(first, half, body)]));
  }
  const [first, angle] = attach;
  if (mach >= first) return lying(mach, half, body);
  // there is no simple relation for a shock off its body, so it goes evenly from square at Mach 1 to where it attaches
  return SQUARE - ((SQUARE - angle) * (mach - 1)) / (first - 1);
}

// how far ahead of a blunt body's nose its shock stands, `out` to a side of the way it flies, both in radii of the body,
// as Billig fitted it to tests
export function bowShock(mach: number, out: number): number {
  const m = Math.max(1.05, mach);
  const standoff = 0.143 * Math.exp(3.24 / m ** 2);
  const curve = 1.143 * Math.exp(0.54 / (m - 1) ** 1.2);
  const lean = Math.tan(Math.asin(1 / m)) ** 2;
  return standoff - out ** 2 / (curve * (1 + Math.sqrt(1 + (lean * out ** 2) / curve ** 2)));
}

// of the shock from where a body's surface turns out by `half` rad, which is flat close up
export const cornerShock = (mach: number, half: number): number => fitting(mach, half, turned);

// and from a cone's tip, `half` rad to a side
export const coneShock = (mach: number, half: number): number => fitting(mach, half, coneUnder);
