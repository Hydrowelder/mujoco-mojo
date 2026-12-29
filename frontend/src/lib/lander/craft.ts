// the lander, drawn to the size of its model

import { FOOT, HALF, REST } from "./sim";
import { token } from "./token";

type Ctx = CanvasRenderingContext2D;

function fill(ctx: Ctx, color: string, points: [number, number][]): void {
  ctx.fillStyle = color;
  ctx.beginPath();
  points.forEach(([x, y]) => ctx.lineTo(x, y));
  ctx.fill();
}

// an exhaust from (x, y), `dx` and `dy` to its tip
function plume(ctx: Ctx, color: string, x: number, y: number, dx: number, dy: number): void {
  const wide = Math.hypot(dx, dy) / 5;
  const [ax, ay] = dx ? [0, wide] : [wide, 0];
  fill(ctx, color, [[x - ax, y - ay], [x + dx, y + dy], [x + ax, y + ay]]);
}

// an exhaust's length as it wavers with time, the same for everyone
export const waver = (time: number): number => 0.8 + 0.4 * ((time * 37) % 1);

// at the origin, in meters with y down. `jet` is which way the side thrusters are turning it
export function drawLander(ctx: Ctx, thrusting: boolean, jet: number, time: number): void {
  const { width, height } = HALF;
  const flicker = waver(time);
  if (thrusting) {
    plume(ctx, token("warning"), 0, height, 0, 1.8 * flicker);
    plume(ctx, "#fff6c2", 0, height, 0, 0.9 * flicker);
  }
  ctx.strokeStyle = "#aeb6c4";
  ctx.lineWidth = 0.16;
  ctx.beginPath();
  for (const side of [-1, 1]) {
    ctx.moveTo(side * width * 0.9, 0.2);
    ctx.lineTo(side * FOOT, REST - 0.25);
    ctx.moveTo(side * width * 0.9, height - 0.2);
    ctx.lineTo(side * FOOT * 0.9, REST - 0.6);
  }
  // antenna
  ctx.moveTo(0.3, -height);
  ctx.lineTo(0.55, -height - 0.6);
  ctx.stroke();
  for (const side of [-1, 1]) fill(ctx, "#cbd5e1", [[side * FOOT - 0.35, REST], [side * FOOT, REST - 0.45], [side * FOOT + 0.35, REST]]);
  // engine bell, the gold descent stage, and the cabin over it
  fill(ctx, "#64748b", [[-0.25, height - 0.3], [0.25, height - 0.3], [0.45, height], [-0.45, height]]);
  fill(ctx, "#d9a441", [[-width, 0], [width, 0], [width, height - 0.3], [-width, height - 0.3]]);
  fill(ctx, "#f0c56b", [[-width, 0], [width, 0], [width, 0.18], [-width, 0.18]]);
  fill(ctx, "#dbe2ec", [[-0.75, 0], [-0.75, -0.75], [-0.4, -height], [0.4, -height], [0.75, -0.75], [0.75, 0]]);
  ctx.fillStyle = token("accent-500");
  ctx.beginPath();
  ctx.arc(0, -0.55, 0.3, 0, 2 * Math.PI);
  ctx.fill();
  // a thruster block at each shoulder and hip
  ctx.fillStyle = "#475569";
  for (const side of [-1, 1]) {
    ctx.fillRect(side * 0.82 - 0.12, -0.8, 0.24, 0.24);
    ctx.fillRect(side * width - 0.12, 0.35, 0.24, 0.24);
  }
  if (jet) {
    // turning clockwise pushes the top right and the bottom left, so the exhausts leave the other ways
    plume(ctx, "#bfefff", -jet * 0.94, -0.68, -jet * 0.9 * flicker, 0);
    plume(ctx, "#bfefff", jet * (width + 0.12), 0.47, jet * 0.9 * flicker, 0);
  }
}
