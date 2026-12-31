// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// what a lander comes apart into on the way down: the heat shield and backshell it arrives in, and a sky crane and the rover on its lines

import { ease } from "./arrival";
import type { Pose } from "./crane";
import { drawBackshell, drawCrane, drawExhaust, drawLander, drawRover, drawShell, drawShield, plume, SHELL_HALF, SHIELD_NOSE, waver } from "./craft";
import { HITCH } from "./model.generated";
import { shownSpeed } from "./scale";
import type { View } from "./scenery";
import { bowShock } from "./shock";
import { type Flight, FOOT, random, REST } from "./sim";

type Ctx = CanvasRenderingContext2D;

const DEBRIS = 4; // s a dropped shell is drawn for
export const LEAVING = 2; // s a crane is watched flying off before the verdict shows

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
  if (thrusting) for (const x of [-1.4, 1.4]) plume(ctx, "#bfefff", x, 1.35, 0, 1.4 * waver(time));
  drawShell(ctx);
}

const sparks = random("sparks");
const SPARKS = Array.from({ length: 36 }, () => [sparks(), sparks()] as const);

// the air torn to plasma around a shell at (x, y) on the screen, going `heading` rad there: a wake behind it and sparks.
// `size` is about half the shell's width in px, and `heat` is 0 to 1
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
  ctx.restore();
}

// the bow shock ahead of a lander or its shell at (x, y) on the screen, wherever it outruns sound. it shows fainter in
// thinner air, and glows as the air runs hot
export function drawBowShock(ctx: Ctx, x: number, y: number, scale: number, flight: Flight, pitch: number): void {
  const { world, vx, vz, speed, air, heat, cover } = flight;
  if (!world.real.sound) return;
  const mach = shownSpeed(world, speed) / world.real.sound;
  const seen = flight.immersed * Math.min(1, (mach - 1) / 0.15) * Math.min(1, 3 * Math.sqrt(air));
  if (seen < 0.05) return;
  // px to the m, kept up so that it can still be made out from far off
  const k = Math.max(scale, 4);
  // how much of the way it flies lies along its own upright, and so how far ahead of its middle it reaches, m
  const along = Math.abs(vx * Math.sin(pitch) + vz * Math.cos(pitch)) / speed;
  const across = Math.sqrt(Math.max(0, 1 - along ** 2));
  const radius = (cover ? SHELL_HALF : FOOT) * k;
  const nose = (cover === "shell" ? SHIELD_NOSE : along * REST + across * FOOT) * k;
  const points = Array.from({ length: 41 }, (_, i): [number, number] => {
    const out = (3 * (i - 20)) / 20;
    return [nose + radius * bowShock(mach, out), out * radius];
  });

  ctx.save();
  ctx.translate(x, y);
  ctx.rotate(Math.atan2(-vz, vx));
  const color = `255,${Math.round(250 - 10 * heat)},${Math.round(252 - 55 * heat)}`;
  const paint = ctx.createLinearGradient(0, -3 * radius, 0, 3 * radius);
  for (const [at, alpha] of [[0, 0], [0.5, 0.9 * seen], [1, 0]] as const) paint.addColorStop(at, `rgba(${color},${alpha})`);
  ctx.strokeStyle = paint;
  for (const thick of [0.3, 0.08]) {
    ctx.globalAlpha = thick > 0.1 ? 0.35 : 1;
    ctx.lineWidth = Math.max(1, thick * radius);
    ctx.beginPath();
    points.forEach(([px, py]) => ctx.lineTo(px, py));
    ctx.stroke();
  }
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
  // carried by a wind aloft it hangs upright in it, so it goes by the speed through the air
  const along = flight.vx - (flight.world.aloft ? flight.wind : 0);
  ctx.rotate(Math.atan2(-along, Math.max(1, -flight.vz)));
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

// the sky crane and its rover apart: on the lines between them, or once cut free for `waving` s, with the rover waving
export function drawRig(ctx: Ctx, view: View, stage: Omit<Pose, "vx" | "vz">, rover: Pose, thrusting: boolean, jet: number, time: number, waving = 0): void {
  const { sx, sy, scale } = view;
  // where a point of a body is, `out` and `up` from its middle
  const at = ({ x, z, pitch }: typeof stage, out: number, up: number): [number, number] =>
    [sx(x + out * Math.cos(pitch) + up * Math.sin(pitch)), sy(z - out * Math.sin(pitch) + up * Math.cos(pitch))];
  ctx.strokeStyle = "#e2e8f0";
  ctx.lineWidth = Math.max(1, 0.05 * scale);
  ctx.beginPath();
  for (const side of waving ? [] : [-1, 1]) {
    ctx.moveTo(...at(stage, side * HITCH.stage[0], HITCH.stage[1]));
    ctx.lineTo(...at(rover, side * HITCH.rover[0], HITCH.rover[1]));
  }
  ctx.stroke();
  placed(ctx, view, rover.x, rover.z, rover.pitch, () => drawRover(ctx, waving));
  placed(ctx, view, stage.x, stage.z, stage.pitch, () => drawLander(ctx, "Mars", thrusting, jet, time, drawCrane));
}

// the crane, `since` s after it was seen off, carrying on the way it was going as it tips over and climbs out to `side`
function drawFlyOff(ctx: Ctx, view: View, { x, z, pitch, vx, time }: Pose & { time: number }, side: number, since: number): void {
  const tipped = pitch + (0.7 * side - pitch) * Math.min(1, since * 2);
  placed(ctx, view, x + vx * since + side * 7 * since * since, z + 6 * since * since, tipped, () => {
    drawExhaust(ctx, "Mars", time + since);
    drawCrane(ctx);
  });
}

// the rover on its own, waving, and the crane leaving for good. it got clear `since` s ago, and cut the rover free
// `waving` s ago
export function drawLowering(ctx: Ctx, view: View, flight: Flight, since: number, waving: number): void {
  const rover = flight.rover!;
  placed(ctx, view, rover.x, rover.z, rover.pitch, () => drawRover(ctx, waving));
  drawFlyOff(ctx, view, flight, Math.sign(flight.x - rover.x), since);
}

// whichever of the two a crash left whole, `since` s after it
export function drawSurvivor(ctx: Ctx, view: View, flight: Flight, since: number): void {
  if (flight.broke === "rover") return drawFlyOff(ctx, view, flight, -1, since);
  const { rover } = flight;
  if (flight.broke === "stage" && rover) placed(ctx, view, rover.x, rover.z, rover.pitch, () => drawRover(ctx));
}
