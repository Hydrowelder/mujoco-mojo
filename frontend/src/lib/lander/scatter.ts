// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// what stands on each world's ground: rocks, plants, ice, and what has been left there. it is only scenery, which nothing
// runs into

import { countryOf, type Biome } from "./biomes";
import { SPAN } from "./model.generated";
import type { View } from "./scenery";
import { random } from "./sim";

type Ctx = CanvasRenderingContext2D;
type Point = [number, number];
// draws one thing on the ground at (0, 0), in m with up positive. `size` is 0 to 1, and `odd` varies its shape
type Thing = (ctx: Ctx, size: number, odd: number) => void;

function fill(ctx: Ctx, color: string, points: Point[]): void {
  ctx.fillStyle = color;
  ctx.beginPath();
  points.forEach(([x, y]) => ctx.lineTo(x, y));
  ctx.fill();
}

// the upper half of an ellipse sitting on the ground, or all of one that lies in it
function dome(ctx: Ctx, color: string, x: number, rx: number, ry: number, whole = false, y = 0): void {
  ctx.fillStyle = color;
  ctx.beginPath();
  ctx.ellipse(x, y, rx, ry, 0, 0, (whole ? 2 : 1) * Math.PI);
  ctx.fill();
}

function box(ctx: Ctx, color: string, x: number, y: number, wide: number, tall: number): void {
  fill(ctx, color, [[x, y], [x, y + tall], [x + wide, y + tall], [x + wide, y]]);
}

// an angular stone `r` m to a side, lit from the upper left
function stone(ctx: Ctx, body: string, lit: string, r: number, odd: number): void {
  const [left, top]: Point[] = [[-0.7 * r, r * (0.5 + 0.4 * odd)], [0.1 * r, r * (1.1 - 0.4 * odd)]];
  fill(ctx, body, [[-r, -0.2], left!, top!, [0.8 * r, 0.6 * r], [r, -0.2]]);
  fill(ctx, lit, [left!, top!, [0, 0.45 * r]]);
}

const rocks = (body: string, lit: string, least: number, more: number): Thing => (ctx, size, odd) =>
  stone(ctx, body, lit, least + more * size, odd);

// a low drift of sand, steep on its lee side
const dune = (lit: string, lee: string, least: number, more: number, steep: number): Thing => (ctx, size) => {
  const r = least + more * size;
  fill(ctx, lit, [[-r, -0.1], [0.35 * r, steep * r], [r, -0.1]]);
  fill(ctx, lee, [[0.35 * r, steep * r], [0.55 * r, 0], [r, -0.1]]);
};

const pine = (leaf: string, snow?: string): Thing => (ctx, size, odd) => {
  const tall = 1.8 + 3 * size + odd;
  fill(ctx, "#5a3d24", [[-0.15, 0], [-0.1, 0.4 * tall], [0.1, 0.4 * tall], [0.15, 0]]);
  for (const [from, wide] of [[0.22, 0.24], [0.45, 0.19], [0.66, 0.14]] as const) {
    fill(ctx, leaf, [[-wide * tall, from * tall], [0, (from + 0.34) * tall], [wide * tall, from * tall]]);
    if (snow) fill(ctx, snow, [[-0.35 * wide * tall, (from + 0.22) * tall], [0, (from + 0.34) * tall], [0.35 * wide * tall, (from + 0.22) * tall]]);
  }
};

const grass: Thing = (ctx, size) => {
  for (let i = -2; i <= 2; i++) {
    fill(ctx, "#6fd07a", [[i * 0.14 - 0.08, 0], [i * 0.3, 0.55 + 0.5 * size - Math.abs(i) * 0.1], [i * 0.14 + 0.08, 0]]);
  }
};

const flowers: Thing = (ctx, size, odd) => {
  const color = ["#ff6b8a", "#ffd84a", "#c58bff"][Math.floor(odd * 3)] ?? "#ffd84a";
  for (const [x, share] of [[-0.6, 0.7], [0, 1], [0.55, 0.8]] as const) {
    const tall = share * (0.45 + 0.5 * size);
    box(ctx, "#3f9a52", x - 0.03, 0, 0.06, tall);
    dome(ctx, color, x, 0.16, 0.16, true, tall);
  }
};

const bush: Thing = (ctx, size) => {
  const r = 0.5 + 0.7 * size;
  for (const [x, wide] of [[-0.8, 0.7], [0.8, 0.6], [0, 1]] as const) dome(ctx, "#2f7d45", x * r, wide * r, 1.1 * wide * r);
  dome(ctx, "#4a9e58", -0.25 * r, 0.45 * r, 0.8 * r);
};

const oak: Thing = (ctx, size, odd) => {
  const tall = 2.4 + 3 * size;
  box(ctx, "#5a3d24", -0.2, 0, 0.4, 0.55 * tall);
  for (const [x, y, r] of [[-0.22, 0.62, 0.24], [0.24, 0.66, 0.22], [0, 0.8 + 0.06 * odd, 0.28]] as const) {
    dome(ctx, "#2f7d45", x * tall, r * tall, r * tall, true, y * tall);
  }
  dome(ctx, "#4a9e58", -0.1 * tall, 0.14 * tall, 0.14 * tall, true, 0.86 * tall);
};

const cabin: Thing = (ctx, size) => {
  const r = 1.6 + size;
  box(ctx, "#8a4b32", -r, 0, 2 * r, r);
  fill(ctx, "#c4553a", [[-1.15 * r, r], [0, 1.8 * r], [1.15 * r, r]]);
  box(ctx, "#3a2216", -0.2 * r, 0, 0.4 * r, 0.6 * r);
  box(ctx, "#ffe08a", 0.4 * r, 0.35 * r, 0.35 * r, 0.35 * r);
};

const cactus: Thing = (ctx, size, odd) => {
  const tall = 1.6 + 2.4 * size;
  box(ctx, "#3f8a4a", -0.2, 0, 0.4, tall);
  dome(ctx, "#3f8a4a", 0, 0.2, 0.2, true, tall);
  for (const [side, from] of [[-1, 0.35], [1, 0.5 + 0.2 * odd]] as const) {
    box(ctx, "#3f8a4a", side < 0 ? -0.8 : 0.2, from * tall, 0.6, 0.26);
    box(ctx, "#3f8a4a", side < 0 ? -0.8 : 0.54, from * tall, 0.26, 0.3 * tall);
  }
};

const scrub: Thing = (ctx, size) => {
  const r = 0.4 + 0.6 * size;
  for (const x of [-1, -0.5, 0, 0.45, 1]) fill(ctx, "#8a6a34", [[-0.1, 0], [x * r, r * (1.2 - 0.3 * Math.abs(x))], [0.1, 0]]);
};

// slabs of basalt, as the Venera landers photographed
const slabs: Thing = (ctx, size, odd) => {
  const [r, tall] = [0.6 + 1.8 * size, 0.2 + 0.3 * size];
  for (const [x, y, wide] of odd > 0.6 ? [[0, 0, 1], [0.3, tall, 0.55]] as const : [[0, 0, 1]] as const) {
    const at = (across: number, up: number): Point => [x * r + across * r * wide, y + up * tall];
    fill(ctx, "#5a3a18", [at(-1, -0.5), at(-0.8, 1), at(0.7, 1.15), at(1, -0.5)]);
    fill(ctx, "#eda84a", [at(-0.8, 1), at(0.7, 1.15), at(0.66, 0.85), at(-0.76, 0.72)]);
  }
};

const spatter: Thing = (ctx, size) => {
  const r = 1 + 2 * size;
  fill(ctx, "#3a1c0c", [[-r, -0.1], [-0.3 * r, 0.8 * r], [0.3 * r, 0.8 * r], [r, -0.1]]);
  fill(ctx, "#ff7a1a", [[-0.3 * r, 0.8 * r], [0, 0.62 * r], [0.3 * r, 0.8 * r], [0.1 * r, 0.95 * r], [-0.12 * r, 0.9 * r]]);
  fill(ctx, "#ffb347", [[0, 0.62 * r], [0.12 * r, 0.3 * r], [0.04 * r, 0.3 * r], [-0.1 * r, 0.7 * r]]);
};

const crack: Thing = (ctx, size) => {
  const r = 1.5 + 2.5 * size;
  dome(ctx, "#ff5a14", 0, r, 0.18, true);
  dome(ctx, "#ffd25a", 0.1 * r, 0.6 * r, 0.08, true);
};

// blocks of crumpled crust, stacked
const tessera: Thing = (ctx, size, odd) => {
  const r = 0.7 + 1.4 * size;
  stone(ctx, "#4a3020", "#b9824e", r, odd);
  fill(ctx, "#6e4a30", [[-0.2 * r, 0.7 * r], [0.1 * r, 1.7 * r], [0.7 * r, 1.4 * r], [0.6 * r, 0.6 * r]]);
  fill(ctx, "#c99058", [[-0.2 * r, 0.7 * r], [0.1 * r, 1.7 * r], [0.2 * r, 0.9 * r]]);
};

// the rims of small craters
const crater: Thing = (ctx, size) => {
  const r = 1.2 + 2 * size;
  dome(ctx, "#585d66", 0, 0.75 * r, 0.12 * r, true);
  for (const side of [-1, 1]) dome(ctx, "#b4b9c1", side * r, 0.45 * r, 0.22 * r);
};

const heap: Thing = (ctx, size, odd) => {
  const r = 0.8 + 1.2 * size;
  for (const [x, share] of [[-1.3, 0.7], [1.2, 0.55], [0, 1]] as const) {
    ctx.save();
    ctx.translate(x * r, 0);
    stone(ctx, "#70757e", "#e6e8ec", share * r, odd);
    ctx.restore();
  }
};

// the descent stage an earlier crew left, and their flag
const left: Thing = (ctx) => {
  for (const side of [-1, 1]) fill(ctx, "#9aa0a8", [[side * 1.1, 1], [side * 2.1, 0], [side * 1.8, 0], [side * 0.9, 0.9]]);
  box(ctx, "#c9a03a", -1.3, 0.7, 2.6, 1.2);
  box(ctx, "#8a6a1c", -1.3, 1.2, 2.6, 0.12);
  box(ctx, "#d8dbe0", 3.4, 0, 0.1, 2.8);
  box(ctx, "#d5464a", 3.5, 2, 1.4, 0.8);
  box(ctx, "#2b4a9a", 3.5, 2.4, 0.55, 0.4);
};

const hoodoo: Thing = (ctx, size, odd) => {
  const tall = 1.8 + 3.5 * size;
  fill(ctx, "#8f3b20", [[-0.3 * tall, -0.1], [-0.12 * tall, 0.45 * tall], [-0.17 * tall, 0.8 * tall], [0.14 * tall, 0.8 * tall], [0.1 * tall, 0.4 * tall], [0.28 * tall, -0.1]]);
  fill(ctx, "#c2643c", [[-0.24 * tall, 0.78 * tall], [-0.18 * tall, (0.98 + 0.08 * odd) * tall], [0.2 * tall, 0.95 * tall], [0.24 * tall, 0.78 * tall]]);
  box(ctx, "#e08a5c", -0.14 * tall, 0.36 * tall, 0.26 * tall, 0.07 * tall);
};

// a lander that stopped calling home long ago, its panel dusty
const relic: Thing = (ctx) => {
  for (const x of [-1.1, 0, 1.1]) fill(ctx, "#a9a29a", [[x * 0.5, 0.9], [x, 0], [x + 0.18, 0], [x * 0.5 + 0.18, 0.9]]);
  box(ctx, "#d9d2c6", -0.8, 0.8, 1.6, 0.5);
  fill(ctx, "#33456e", [[0.7, 1.2], [2.6, 1.5], [2.7, 1.3], [0.8, 1.05]]);
  box(ctx, "#a9a29a", -0.45, 1.3, 0.1, 0.9);
  dome(ctx, "#d9d2c6", -0.4, 0.28, 0.2, true, 2.25);
};

// blades of ice, leaning together
const blades = (least: number, more: number): Thing => (ctx, size, odd) => {
  for (const [x, share] of [[-0.4, 0.55], [0.35, 0.7], [0, 1]] as const) {
    const [tall, lean] = [share * (least + more * size), x * 0.8 + (odd - 0.5) * 0.5];
    fill(ctx, "#9cc6da", [[x - 0.3, -0.1], [x + lean, tall], [x + 0.3, -0.1]]);
    fill(ctx, "#f4fbff", [[x - 0.3, -0.1], [x + lean, tall], [x, -0.1]]);
  }
};

// ice stained by what has welled up through it
const stain: Thing = (ctx, size, odd) => {
  const r = 1.5 + 2 * size;
  dome(ctx, "#9a5a40", 0, r, 0.2, true);
  fill(ctx, "#8fb4c8", [[-0.5 * r, -0.1], [-0.2 * r, 0.5 + odd], [0.3 * r, 0.3], [0.4 * r, -0.1]]);
  fill(ctx, "#b4553a", [[-0.2 * r, 0.5 + odd], [0.3 * r, 0.3], [0.1 * r, 0.15]]);
};

// rounded cobbles of water ice, as Huygens found
const cobbles: Thing = (ctx, size, odd) => {
  const r = 0.3 + 0.8 * size;
  for (const [x, share] of odd > 0.4 ? [[-1.3, 0.6], [1.2, 0.45], [0, 1]] as const : [[0, 1]] as const) {
    dome(ctx, "#c9a05a", x * r, share * r, 0.75 * share * r);
    dome(ctx, "#f0d090", (x - 0.25 * share) * r, 0.45 * share * r, 0.5 * share * r);
  }
};

const spire: Thing = (ctx, size, odd) => {
  const tall = 1.5 + 3 * size;
  fill(ctx, "#8d9a94", [[-0.3 * tall, -0.1], [-0.08 * tall, 0.6 * tall], [(odd - 0.5) * 0.3, tall], [0.12 * tall, 0.5 * tall], [0.3 * tall, -0.1]]);
  fill(ctx, "#d8e6d8", [[-0.3 * tall, -0.1], [-0.08 * tall, 0.6 * tall], [(odd - 0.5) * 0.3, tall], [-0.02 * tall, 0.4 * tall]]);
};

const pool: Thing = (ctx, size) => {
  const r = 1.2 + 2.5 * size;
  dome(ctx, "#3a240c", 0, r, 0.22, true);
  dome(ctx, "#e0b060", -0.25 * r, 0.3 * r, 0.05, true);
};

// what stands in each biome, each up to its share of the things there, and none past the last
const MIXES: Record<string, [upTo: number, thing: Thing][]> = {
  plains: [[0.85, slabs], [1, rocks("#5a3a18", "#eda84a", 0.3, 0.7)]],
  lava: [[0.25, spatter], [0.55, crack], [0.8, slabs]],
  tesserae: [[0.55, tessera], [0.9, rocks("#4a3020", "#b9824e", 0.4, 1.2)]],
  meadow: [[0.42, grass], [0.62, flowers], [0.72, bush], [0.82, oak], [0.93, rocks("#6f6256", "#b4a590", 0.35, 0.8)], [0.945, cabin]],
  forest: [[0.45, pine("#1f6b45")], [0.75, oak], [0.88, bush], [1, grass]],
  desert: [[0.18, cactus], [0.4, scrub], [0.55, rocks("#9a6a3c", "#e8c08a", 0.3, 1.2)], [0.75, dune("#e3c27a", "#b08a48", 1.5, 2, 0.2)]],
  mountains: [[0.35, pine("#1d5a48", "#eef4f8")], [0.85, rocks("#5f5f6c", "#cfd2dc", 0.4, 1.6)]],
  regolith: [[0.2, crater], [0.8, rocks("#6f747d", "#dde0e5", 0.3, 1.4)]],
  mare: [[0.3, crater], [0.42, rocks("#4c515a", "#a9adb5", 0.2, 0.6)]],
  highlands: [[0.014, left], [0.3, heap], [0.9, rocks("#70757e", "#e6e8ec", 0.5, 2)]],
  flats: [[0.25, dune("#cf6b40", "#8f3b20", 1.5, 2.5, 0.22)], [0.95, rocks("#7e3219", "#e8875c", 0.3, 1.2)], [0.964, relic]],
  dunes: [[0.7, dune("#e89455", "#a04c26", 2.5, 4, 0.3)], [0.82, rocks("#7e3219", "#e8875c", 0.2, 0.6)]],
  badlands: [[0.3, hoodoo], [0.85, rocks("#6a2412", "#d8704a", 0.4, 1.6)]],
  ice: [[0.5, blades(0.7, 2.2)], [1, rocks("#8fb4c8", "#ffffff", 0.3, 1)]],
  penitentes: [[0.85, blades(2, 4)], [1, rocks("#8fb4c8", "#ffffff", 0.2, 0.5)]],
  chaos: [[0.3, stain], [0.9, rocks("#7596ab", "#f0e2d8", 0.5, 2.2)]],
  cobbles: [[1, cobbles]],
  sands: [[0.6, dune("#8a5c24", "#4a2e10", 2.5, 4, 0.26)], [0.72, cobbles]],
  cryovolcano: [[0.35, spire], [0.55, pool], [0.9, cobbles]],
};

const TILE = 400; // m before it repeats, which goes a whole number of times around a world
const rand = random("surface");
// where along, a size with most of them small, and two more draws to choose its kind and shape
const THINGS = Array.from({ length: 80 }, () => [rand() * TILE, rand() ** 2, rand(), rand()] as const);
const LEAN = 0.7; // most rad a thing leans with a slope

// `height` is the ground's anywhere along the view, the `pad` is left clear, `slid` is how far along the world the view's 0
// is, and `country` gives the biome anywhere along the world, which is the pad's all over if left out
export function drawScatter(
  ctx: Ctx, name: string, { w, scale, sx, sy }: View, height: (x: number) => number,
  pad: { x: number; half: number }, liquid?: number, slid = 0, country?: (along: number) => Biome,
): void {
  const home = countryOf(name, 0, 2 * SPAN)(0);
  // a little past each side of the screen, so that nothing pops in at an edge
  const left = -sx(0) / scale - 8 + slid;
  const right = left + w / scale + 16;
  for (let lap = Math.floor(left / TILE); lap * TILE <= right; lap++) {
    for (const [at, size, kind, odd] of THINGS) {
      const along = at + lap * TILE;
      if (along < left || along > right) continue;
      const x = along - slid;
      const z = height(x);
      if (Math.abs(x - pad.x) < pad.half + 4 || (liquid !== undefined && z <= liquid)) continue;
      const thing = MIXES[(country?.(along) ?? home).name]!.find(([upTo]) => kind < upTo)?.[1];
      if (!thing) continue;
      const slope = Math.atan(height(x + 0.5) - height(x - 0.5));
      ctx.save();
      ctx.translate(sx(x), sy(z));
      ctx.rotate(-Math.max(-LEAN, Math.min(LEAN, slope)));
      ctx.scale(scale, -scale);
      thing(ctx, size, odd);
      ctx.restore();
    }
  }
}
