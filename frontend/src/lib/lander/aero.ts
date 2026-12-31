// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// the air's forces on an entry capsule and its parachute: Lees's modified Newtonian flow over a blunted cone, and a
// disk-gap-band canopy's drag as Viking's was measured behind its aeroshell

export interface Capsule {
  diameter: number; // m, across its heat shield
  cone: number; // half angle of the shield's cone, degrees
  nose: number; // the radius of its nose, as a share of the shield's
  trim: number; // the angle of attack it flies at, degrees, which is what gives it lift
  gamma: number; // the ratio of specific heats of the gas it enters
}

const HYPERSONIC = 25; // Mach an entry is taken at, past about 5 of which the coefficients hardly change
const SLICES = 90; // the surface is summed this finely along each way

// the pressure coefficient at the stagnation point, behind a normal shock
export function stagnation(mach: number, gamma: number): number {
  const half = (gamma - 1) / 2;
  const jump = 1 + ((2 * gamma) / (gamma + 1)) * (mach ** 2 - 1);
  const behind = (1 + half * mach ** 2) / (gamma * mach ** 2 - half);
  return (jump * (1 + half * behind) ** (gamma / (gamma - 1)) - 1) / ((gamma / 2) * mach ** 2);
}

const solved = new Map<string, { drag: number; lift: number }>();

// drag and lift coefficients over the shield's own area. each patch facing the flow feels the stagnation pressure times
// the square of the sine of the angle it meets it at, and one in the shadow feels nothing
export function coefficients({ cone, nose, trim, gamma }: Capsule): { drag: number; lift: number } {
  const key = `${cone} ${nose} ${trim} ${gamma}`;
  const known = solved.get(key);
  if (known) return known;

  const [half, attack] = [(cone * Math.PI) / 180, (trim * Math.PI) / 180];
  const peak = stagnation(HYPERSONIC, gamma);
  let [axial, side] = [0, 0]; // over a shield of radius 1
  // a ring of the surface whose normals lean `lean` rad off the axis
  const ring = (lean: number, area: number): void => {
    for (let i = 0; i < SLICES; i++) {
      const around = (2 * Math.PI * (i + 0.5)) / SLICES;
      const [along, out] = [Math.cos(lean), Math.sin(lean) * Math.cos(around)];
      const facing = Math.max(0, along * Math.cos(attack) + out * Math.sin(attack));
      const force = (peak * facing ** 2 * area) / SLICES;
      axial += force * along;
      side -= force * out;
    }
  };
  // the spherical nose, out to where the cone takes over
  const join = Math.PI / 2 - half;
  for (let i = 0; i < SLICES; i++) {
    const lean = ((i + 0.5) * join) / SLICES;
    ring(lean, 2 * Math.PI * nose ** 2 * Math.sin(lean) * (join / SLICES));
  }
  const inner = nose * Math.cos(half);
  for (let i = 0; i < SLICES; i++) {
    const [radius, width] = [inner + ((i + 0.5) * (1 - inner)) / SLICES, (1 - inner) / SLICES];
    ring(join, (2 * Math.PI * radius * width) / Math.sin(half));
  }

  const found = {
    drag: (axial * Math.cos(attack) - side * Math.sin(attack)) / Math.PI,
    lift: (axial * Math.sin(attack) + side * Math.cos(attack)) / Math.PI,
  };
  solved.set(key, found);
  return found;
}

// a canopy's drag coefficient over its nominal area, at each of these Mach numbers. its dip is at the speed of sound
const CANOPY: [mach: number, drag: number][] =
  [[0.5, 0.61], [0.7, 0.6], [0.8, 0.55], [1, 0.37], [1.1, 0.55], [1.4, 0.57], [1.6, 0.56], [2, 0.49], [2.6, 0.38]];

export function canopy(mach: number): number {
  const next = CANOPY.findIndex(([at]) => at > mach);
  if (next < 0) return CANOPY.at(-1)![1];
  if (next === 0) return CANOPY[0]![1];
  const [[low, from], [high, to]] = [CANOPY[next - 1]!, CANOPY[next]!];
  return from + ((to - from) * (mach - low)) / (high - low);
}

export const area = (diameter: number): number => (Math.PI / 4) * diameter ** 2;
