// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// what only Europa has: the floe its pad rides on, and the geysers around it

import { FLOE } from "./model.generated";
import type { View } from "./scenery";
import { type Course, eruption, type Floe, PLUME } from "./sim";

type Ctx = CanvasRenderingContext2D;

// a flat deck over a ragged keel, as shares of a floe's half width and half thickness from its middle
const OUTLINE: [along: number, up: number][] = [
  [-1, 1], [1, 1], [1.05, -0.3], [0.8, -1.5], [0.45, -1], [0.1, -1.8], [-0.35, -1.1], [-0.7, -1.7], [-1.04, -0.2],
];
const WARNING = 2; // s a geyser steams before it erupts

export function drawFloe(ctx: Ctx, { scale, sx, sy }: View, { x, z, pitch }: Floe, water: number): void {
  const [at, up] = [sx(x), sy(z)];
  ctx.save();
  ctx.translate(at, up);
  ctx.rotate(pitch);
  ctx.beginPath();
  for (const [along, over] of OUTLINE) ctx.lineTo(along * FLOE.half * scale, -over * FLOE.height * scale);
  ctx.closePath();
  ctx.fillStyle = "#cfe6f0";
  ctx.strokeStyle = "#ffffff";
  ctx.lineWidth = Math.max(1.5, scale * 0.2);
  ctx.fill();
  ctx.stroke();
  // what of it is under the water, seen through that. the path keeps its place as the turning is undone
  ctx.rotate(-pitch);
  ctx.translate(-at, -up);
  ctx.clip();
  ctx.fillStyle = "rgba(12,52,86,0.6)";
  ctx.fillRect(sx(x - 2 * FLOE.half), sy(water), 4 * FLOE.half * scale, 8 * scale);
  ctx.restore();
}

// where a floe will be as the lander meets the ground, as an empty outline of its deck
export function drawGhost(ctx: Ctx, { scale, sx, sy }: View, x: number, deck: number, color: string): void {
  ctx.save();
  ctx.strokeStyle = color;
  ctx.globalAlpha = 0.6;
  ctx.setLineDash([3, 4]);
  ctx.strokeRect(sx(x - FLOE.half), sy(deck), 2 * FLOE.half * scale, 2 * FLOE.height * scale);
  ctx.restore();
}

// geysers `time` s into the world's own: a crack in the ice always, steam before one erupts, and then the spray. `foot`
// is the height a geyser stands on
export function drawPlumes(
  ctx: Ctx, { w, scale, sx, sy }: View, { plumes, period }: Pick<Course, "plumes" | "period">, foot: (x: number) => number,
  time: number,
): void {
  ctx.save();
  for (const plume of plumes) {
    // the one of its places around the world that is nearest the middle of the screen
    const middle = (w / 2 - sx(0)) / scale;
    const x = plume.x + period * Math.round((middle - plume.x) / period);
    if (sx(x) < -3 * PLUME.width * scale || sx(x) > w + 3 * PLUME.width * scale) continue;
    const z = foot(plume.x);
    ctx.globalAlpha = 1;
    ctx.fillStyle = "#1d4466";
    ctx.beginPath();
    ctx.ellipse(sx(x), sy(z), 0.4 * PLUME.width * scale, Math.max(2, 0.3 * scale), 0, 0, 2 * Math.PI);
    ctx.fill();
    const strength = eruption(plume.phase, time) || (eruption(plume.phase, time + WARNING) ? 0.12 : 0);
    if (!strength) continue;
    ctx.fillStyle = "#e4f6ff";
    // each drop has its own place in the rise and across it, spread evenly by the golden ratio and its like
    for (let i = 0; i < 90; i++) {
      const rise = (i * 0.618034 + time * 0.9) % 1;
      const up = rise * PLUME.height * strength;
      const out = (((i * 0.754878) % 1) * 2 - 1) * PLUME.width * (1 + up / PLUME.height) * (0.3 + 0.7 * rise);
      ctx.globalAlpha = 0.7 * (1 - rise) * Math.min(1, 4 * strength);
      ctx.beginPath();
      ctx.arc(sx(x + out), sy(z + up), Math.max(1, (0.15 + 0.5 * rise) * scale), 0, 2 * Math.PI);
      ctx.fill();
    }
  }
  ctx.restore();
}
