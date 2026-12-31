// what a lander comes apart into on the way down: the heat shield and backshell it arrives in, and a sky crane lowering its rover and leaving

import { ease } from "./arrival";
import { drawBackshell, drawCrane, drawExhaust, drawRover, drawShell, drawShield, plume, waver } from "./craft";
import type { View } from "./scenery";
import { type Flight, random } from "./sim";

type Ctx = CanvasRenderingContext2D;

const DEBRIS = 4; // s a dropped shell is drawn for
const LOWER = 2.2; // s a rover takes to reach the ground
const LEAVE = 2.5; // s into a lowering, the crane flies off
export const LOWERING = 3.8; // s of it that is watched before the verdict shows

// draws with the origin at (x, z) in the world, turned by `turn`, in meters with y down
function placed(ctx: Ctx, { sx, sy, scale }: View, x: number, z: number, turn: number, draw: () => void): void {
  ctx.save();
  ctx.translate(sx(x), sy(z));
  ctx.rotate(turn);
  ctx.scale(scale, scale);
  draw();
  ctx.restore();
}

// a lander still in its shell
export function drawEntry(ctx: Ctx, thrusting: boolean, time: number): void {
  if (thrusting) for (const x of [-1.4, 1.4]) plume(ctx, "#bfefff", x, 1.6, 0, 1.4 * waver(time));
  drawShell(ctx);
}

const sparks = random("sparks");
const SPARKS = Array.from({ length: 36 }, () => [sparks(), sparks()] as const);

// the air torn to plasma around a shell at (x, y) on the screen, going `heading` rad there: a wake behind it, sparks, and a
// bow shock ahead. `size` is about half the shell's width in px, and `heat` is 0 to 1
export function drawPlasma(ctx: Ctx, x: number, y: number, heading: number, size: number, heat: number, time: number): void {
  if (heat < 0.02) return;
  ctx.save();
  ctx.translate(x, y);
  ctx.rotate(heading);
  // added light, so that where the layers cross they run white hot
  ctx.globalCompositeOperation = "lighter";
  const tail = size * (5 + 14 * heat);
  for (const [color, wide, long] of [["190,40,10", 1.7, 1], ["255,110,20", 1.2, 0.72], ["255,205,120", 0.75, 0.42]] as const) {
    const end = tail * long * waver(time + wide);
    const fade = ctx.createLinearGradient(size, 0, -end, 0);
    fade.addColorStop(0, `rgba(${color},${0.75 * heat})`);
    fade.addColorStop(1, `rgba(${color},0)`);
    ctx.fillStyle = fade;
    ctx.beginPath();
    ctx.moveTo(size * 1.4, 0);
    ctx.quadraticCurveTo(size, -size * wide * 1.4, -end * 0.3, -size * wide * 0.8);
    ctx.lineTo(-end, 0);
    ctx.lineTo(-end * 0.3, size * wide * 0.8);
    ctx.quadraticCurveTo(size, size * wide * 1.4, size * 1.4, 0);
    ctx.fill();
  }
  // bits of the shield burning away
  for (const [along, across] of SPARKS) {
    const gone = (along + time * (1.2 + across)) % 1;
    ctx.fillStyle = `rgba(255,${Math.round(220 - 130 * gone)},100,${heat * (1 - gone)})`;
    ctx.fillRect(-gone * tail * 1.25, (across * 2 - 1) * size * (1 + 1.6 * gone), 1 + size * 0.45 * (1 - gone), 2);
  }
  ctx.strokeStyle = `rgba(255,240,205,${heat})`;
  ctx.lineWidth = size * 0.3;
  ctx.beginPath();
  ctx.arc(-size * 0.3, 0, size * 1.6, -1.15, 1.15);
  ctx.stroke();
  ctx.restore();
}

const LINES = 9; // m from a lander up to its canopy
const GORES = 8;

// a canopy `wide` m to a side and its lines, over the backshell at (0, 0), y down
function drawCanopy(ctx: Ctx, wide: number): void {
  ctx.strokeStyle = "rgba(226,232,240,0.8)";
  ctx.lineWidth = 0.08;
  ctx.beginPath();
  for (let i = 0; i <= 4; i++) {
    ctx.moveTo(0, -2.6);
    ctx.lineTo((i / 2 - 1) * wide, -LINES);
  }
  ctx.stroke();
  // orange and white gores, as Curiosity's were
  for (let i = 0; i < GORES; i++) {
    ctx.fillStyle = i % 2 ? "#f8fafc" : "#f97316";
    ctx.beginPath();
    ctx.ellipse(0, -LINES, wide, wide * 0.75, 0, Math.PI * (1 + i / GORES), Math.PI * (1 + (i + 1) / GORES));
    ctx.lineTo(0, -LINES);
    ctx.fill();
  }
}

// the chute over a lander at (x, y) on the screen, trailing the way it came. it opens small, as a drogue, and fills out
export function drawChute(ctx: Ctx, x: number, y: number, scale: number, flight: Flight): void {
  const open = ease((flight.time - flight.shed!.time) / 1.2);
  ctx.save();
  ctx.translate(x, y);
  ctx.rotate(Math.atan2(-flight.vx, Math.max(1, -flight.vz)));
  ctx.scale(scale, scale);
  drawCanopy(ctx, 1.2 + 3.6 * open);
  ctx.restore();
}

// the heat shield dropping away from where the chute opened, and the backshell and chute from where they were let go
export function drawShed(ctx: Ctx, view: View, flight: Flight, ground: (x: number) => number): void {
  const { world, time } = flight;
  // each with the share of the speed it keeps, the speed it leaves at, how hard it falls, and its spin
  for (const [from, draw, along, up, drop, spin] of [
    [flight.shed, drawShield, 0.75, -7, 0.5, 1.7],
    [flight.cut, (c: Ctx) => (drawBackshell(c), drawCanopy(c, 4.8)), 0.3, 7, 0.15, 0.25],
  ] as const) {
    const t = from ? time - from.time : DEBRIS;
    if (!from || t >= DEBRIS) continue;
    const x = from.x + from.vx * along * t;
    const z = Math.max(ground(x) + 1, from.z + (from.vz + up) * t - drop * world.gravity * t * t);
    ctx.globalAlpha = Math.min(1, DEBRIS - t);
    placed(ctx, view, x, z, from.pitch + spin * t, () => draw(ctx));
  }
  ctx.globalAlpha = 1;
}

// `since` is how long ago the rover was let go. it goes down on its bridle, and once it stands the crane flies off
export function drawLowering(ctx: Ctx, view: View, flight: Flight, since: number): void {
  const { x, z, pitch, altitude, time } = flight.lowered!;
  const share = ease(since / LOWER);
  const down = altitude * share;
  const away = Math.max(0, since - LEAVE);
  // it tips over and climbs out to the side, clear of the rover
  const [cx, cz] = [x - 7 * away * away, z + 6 * away * away];
  placed(ctx, view, cx, cz, pitch - 0.7 * Math.min(1, away * 2), () => {
    drawExhaust(ctx, "Mars", time + since);
    drawCrane(ctx);
  });
  placed(ctx, view, x, z - down, pitch * (1 - share), () => drawRover(ctx));
  if (since >= LEAVE) return;
  const { sx, sy, scale } = view;
  ctx.strokeStyle = "#e2e8f0";
  ctx.lineWidth = Math.max(1, 0.05 * scale);
  ctx.beginPath();
  for (const side of [-1, 1]) {
    ctx.moveTo(sx(x + side * 0.5), sy(z + 0.15));
    ctx.lineTo(sx(x + side * 0.8), sy(z - down - 0.4));
  }
  ctx.stroke();
}
