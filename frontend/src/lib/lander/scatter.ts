// what stands on each world's ground: rocks, plants, and ice. it is only scenery, which nothing runs into

import type { View } from "./scenery";
import { random } from "./sim";

type Ctx = CanvasRenderingContext2D;
type Point = [number, number];
// draws one thing on the ground at (0, 0), in m with up positive. `size` and `kind` are 0 to 1, and `odd` varies its shape
type Thing = (ctx: Ctx, size: number, kind: number, odd: number) => void;

function fill(ctx: Ctx, color: string, points: Point[]): void {
  ctx.fillStyle = color;
  ctx.beginPath();
  points.forEach(([x, y]) => ctx.lineTo(x, y));
  ctx.fill();
}

// the upper half of an ellipse sitting on the ground, or all of one that lies in it
function dome(ctx: Ctx, color: string, x: number, rx: number, ry: number, whole = false): void {
  ctx.fillStyle = color;
  ctx.beginPath();
  ctx.ellipse(x, 0, rx, ry, 0, 0, (whole ? 2 : 1) * Math.PI);
  ctx.fill();
}

// an angular stone `r` m to a side, lit from the upper left
function stone(ctx: Ctx, body: string, lit: string, r: number, odd: number): void {
  const [left, top]: Point[] = [[-0.7 * r, r * (0.5 + 0.4 * odd)], [0.1 * r, r * (1.1 - 0.4 * odd)]];
  fill(ctx, body, [[-r, -0.2], left!, top!, [0.8 * r, 0.6 * r], [r, -0.2]]);
  fill(ctx, lit, [left!, top!, [0, 0.45 * r]]);
}

const THINGS_OF: Record<string, Thing> = {
  // slabs of basalt, as the Venera landers photographed
  Venus: (ctx, size, _, odd) => {
    const [r, tall] = [0.6 + 1.8 * size, 0.2 + 0.3 * size];
    for (const [x, y, wide] of odd > 0.6 ? [[0, 0, 1], [0.3, tall, 0.55]] as const : [[0, 0, 1]] as const) {
      const at = (across: number, up: number): Point => [x * r + across * r * wide, y + up * tall];
      fill(ctx, "#5a3a18", [at(-1, -0.5), at(-0.8, 1), at(0.7, 1.15), at(1, -0.5)]);
      fill(ctx, "#eda84a", [at(-0.8, 1), at(0.7, 1.15), at(0.66, 0.85), at(-0.76, 0.72)]);
    }
  },
  // grass, bushes, pines, and the odd rock
  Earth: (ctx, size, kind, odd) => {
    if (kind < 0.45) {
      for (let i = -2; i <= 2; i++) {
        fill(ctx, "#6fd07a", [[i * 0.14 - 0.08, 0], [i * 0.3, 0.55 + 0.5 * size - Math.abs(i) * 0.1], [i * 0.14 + 0.08, 0]]);
      }
    } else if (kind < 0.65) {
      const r = 0.5 + 0.7 * size;
      for (const [x, wide] of [[-0.8, 0.7], [0.8, 0.6], [0, 1]] as const) dome(ctx, "#2f7d45", x * r, wide * r, 1.1 * wide * r);
      dome(ctx, "#4a9e58", -0.25 * r, 0.45 * r, 0.8 * r);
    } else if (kind < 0.85) {
      const tall = 1.8 + 3 * size + odd;
      fill(ctx, "#5a3d24", [[-0.15, 0], [-0.1, 0.4 * tall], [0.1, 0.4 * tall], [0.15, 0]]);
      for (const [from, wide] of [[0.22, 0.24], [0.45, 0.19], [0.66, 0.14]] as const) {
        fill(ctx, "#1f6b45", [[-wide * tall, from * tall], [0, (from + 0.34) * tall], [wide * tall, from * tall]]);
      }
    } else stone(ctx, "#6f6256", "#b4a590", 0.35 + 0.8 * size, odd);
  },
  // boulders, and the rims of small craters
  Moon: (ctx, size, kind, odd) => {
    if (kind > 0.2) return stone(ctx, "#6f747d", "#dde0e5", 0.3 + 1.4 * size, odd);
    const r = 1.2 + 2 * size;
    dome(ctx, "#585d66", 0, 0.75 * r, 0.12 * r, true);
    for (const side of [-1, 1]) dome(ctx, "#b4b9c1", side * r, 0.45 * r, 0.22 * r);
  },
  // rusty rocks, and ripples of sand
  Mars: (ctx, size, kind, odd) => {
    if (kind > 0.25) return stone(ctx, "#7e3219", "#e8875c", 0.3 + 1.2 * size, odd);
    const r = 1.5 + 2.5 * size;
    fill(ctx, "#cf6b40", [[-r, -0.1], [0.35 * r, 0.22 * r], [r, -0.1]]);
    fill(ctx, "#8f3b20", [[0.35 * r, 0.22 * r], [0.55 * r, 0], [r, -0.1]]);
  },
  // blades and blocks of ice
  Europa: (ctx, size, kind, odd) => {
    if (kind > 0.5) return stone(ctx, "#8fb4c8", "#ffffff", 0.3 + size, odd);
    for (const [x, share] of [[-0.4, 0.55], [0.35, 0.7], [0, 1]] as const) {
      const [tall, lean] = [share * (0.7 + 2.2 * size), x * 0.8 + (odd - 0.5) * 0.5];
      fill(ctx, "#9cc6da", [[x - 0.3, -0.1], [x + lean, tall], [x + 0.3, -0.1]]);
      fill(ctx, "#f4fbff", [[x - 0.3, -0.1], [x + lean, tall], [x, -0.1]]);
    }
  },
  // rounded cobbles of water ice, as Huygens found
  Titan: (ctx, size, _, odd) => {
    const r = 0.3 + 0.8 * size;
    for (const [x, share] of odd > 0.4 ? [[-1.3, 0.6], [1.2, 0.45], [0, 1]] as const : [[0, 1]] as const) {
      dome(ctx, "#c9a05a", x * r, share * r, 0.75 * share * r);
      dome(ctx, "#f0d090", (x - 0.25 * share) * r, 0.45 * share * r, 0.5 * share * r);
    }
  },
};

const TILE = 400; // m before it repeats, which goes a whole number of times around a world
const rand = random("surface");
// where along, a size with most of them small, and two more draws to choose its kind and shape
const THINGS = Array.from({ length: 80 }, () => [rand() * TILE, rand() ** 2, rand(), rand()] as const);
const LEAN = 0.7; // most rad a thing leans with a slope

// `height` is the ground's anywhere along the view, the `pad` is left clear, and `slid` is how far along the world the
// view's 0 is
export function drawScatter(
  ctx: Ctx, name: string, { w, scale, sx, sy }: View, height: (x: number) => number,
  pad: { x: number; half: number }, liquid?: number, slid = 0,
): void {
  const draw = THINGS_OF[name]!;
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
      const slope = Math.atan(height(x + 0.5) - height(x - 0.5));
      ctx.save();
      ctx.translate(sx(x), sy(z));
      ctx.rotate(-Math.max(-LEAN, Math.min(LEAN, slope)));
      ctx.scale(scale, -scale);
      draw(ctx, size, kind, odd);
      ctx.restore();
    }
  }
}
