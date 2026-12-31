// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// the way into orbit about the day's Moon, which ends on the very picture its flight starts from

import { countryOf } from "./biomes";
import { drawLander } from "./craft";
import { drawHud } from "./hud";
import { drawScatter } from "./scatter";
import { drawGround, drawPadMarker, drawSky, drawStars, LOOKS, planet, tallFor, viewAt, type View } from "./scenery";
import { type Course, groundAt, REST, wrapped } from "./sim";
import { WORLDS } from "./worlds";

type Ctx = CanvasRenderingContext2D;

const RADIUS = 600; // of the Moon as drawn, m

// where the lander starts on the screen, how it is turned, and its size in pixels per meter
export interface Pose {
  x: number;
  y: number;
  turn: number;
  scale: number;
}

// 0 to 1, starting and ending gently
export function ease(share: number): number {
  const s = Math.max(0, Math.min(1, share));
  return s * s * (3 - 2 * s);
}

const between = (from: number, to: number, share: number): number => from + (to - from) * share;

// where the pad is nearest `x`, the world being round
export const padNear = ({ pad, period }: Course, x: number): Course["pad"] => ({ ...pad, x: x + wrapped(pad.x - x, period) });

// the pad to mark for a flight at `x`: the nearest, but none left of the first one to the right of the start
export function goalNear(course: Course, x: number): Course["pad"] {
  const first = padNear(course, course.start.x + course.period / 2);
  const near = padNear(course, x);
  return near.x > first.x ? near : first;
}

// the view the Moon's flight opens with, and where its sky sits for it
export function opening(w: number, h: number, { start, pad }: Course) {
  const view = viewAt(w, h, start.x, start.z, tallFor(start.z, pad.z));
  return { view, eye: { along: view.middle, up: start.z - pad.z - REST } };
}

// how much of the way there the view is, 0 to 1, and how much the ground has become the day's
function closing(share: number): { near: number; zoom: number; landed: number } {
  const near = ease(share);
  const zoom = 0.03 ** (1 - near);
  return { near, zoom, landed: ease((zoom - 0.7) / 0.3) };
}

// the sky the Moon's flight has, coming in over black space. `drift` is how far the stars have yet to go, px, and `travel`
// is how far along the flight's start the view still is, m: negative until it gets there
export function drawMoonSky(ctx: Ctx, w: number, h: number, day: Course, share: number, drift: number, travel: number): void {
  const { view, eye } = opening(w, h, day);
  const { landed } = closing(share);
  // without the Earth, which is still on its way there
  drawSky(ctx, "Moon", w, h, view.sy(day.pad.z), { ...eye, along: eye.along + travel }, 0, h * 0.4, false);
  if (landed === 1) return;
  ctx.globalAlpha = 1 - landed;
  ctx.fillStyle = "black";
  ctx.fillRect(0, 0, w, h);
  drawStars(ctx, w, h, -eye.along * 0.15 + drift, eye.up * 0.15);
  ctx.globalAlpha = 1;
}

// the Earth falling behind, from filling the sky below to its place in the Moon's. `share` is 0 to 1
export function drawEarthBehind(ctx: Ctx, w: number, h: number, day: Course, share: number): void {
  const { eye } = opening(w, h, day);
  const gone = ease(share);
  const [x, y] = [w * 0.78, h * 0.2]; // where the Moon's sky draws it
  ctx.save();
  ctx.translate(between(w * 0.3, x, gone), between(h * 2.2, y + eye.up * 0.4, gone));
  // 38 is its radius there
  const size = ((h * 0.9) / 38) ** (1 - gone);
  ctx.scale(size, size);
  ctx.translate(-x, -y);
  LOOKS.Moon!.above(ctx, w, h);
  ctx.restore();
}

// the Moon, small and ahead at first, then close enough that its edge turns into the day's ground. `travel` is as for the sky
export function drawMoonAhead(
  ctx: Ctx, w: number, h: number, day: Course, share: number, shown: number, // 0 to 1, as it comes into sight
  travel: number,
): void {
  const { view } = opening(w, h, day);
  const { start, pad } = day;
  const { near, zoom, landed } = closing(share);
  // everything closes in about where the lander will be
  const scale = view.scale * zoom;
  const [px, py] = [view.sx(start.x), view.sy(start.z)];
  const close: View = {
    w,
    h,
    scale,
    sx: (along) => px + w * 0.3 * (1 - near) + (along - start.x) * scale,
    sy: (up) => py - h * 0.05 * (1 - near) - (up - start.z) * scale,
  };

  if (landed < 1) {
    const [x, y, r] = [close.sx(view.middle), close.sy(pad.z - RADIUS), RADIUS * scale];
    ctx.globalAlpha = shown * (1 - landed);
    planet(ctx, x, y, r, ["#c3c8cf", "#7b8089"], () => {
      ctx.fillStyle = "rgba(60,64,72,0.35)";
      for (const [dx, dy, size] of [[-0.4, -0.45, 0.16], [0.25, -0.2, 0.24], [0.5, 0.35, 0.13], [-0.2, 0.4, 0.2], [0.1, -0.7, 0.09]] as const) {
        ctx.beginPath();
        ctx.arc(x + dx * r, y + dy * r, size * r, 0, 2 * Math.PI);
        ctx.fill();
      }
    });
    ctx.globalAlpha = 1;
  }

  if (landed > 0) {
    // from the curve of the Moon to the day's own heights, which are already sliding by
    const curved = (x: number): number => pad.z - (x - view.middle) ** 2 / (2 * RADIUS);
    ctx.globalAlpha = landed;
    const height = (x: number): number => between(curved(x), groundAt(day, x + travel), landed);
    const country = countryOf("Moon", pad.x, day.period);
    drawGround(ctx, "Moon", height, pad.z, undefined, close, (x) => country(x + travel));
    const goal = goalNear(day, view.middle + travel);
    const marked = { ...goal, x: goal.x - travel };
    drawScatter(ctx, "Moon", close, height, marked, undefined, travel, country);
    drawPadMarker(ctx, close, marked);
    ctx.globalAlpha = 1;
  }
}

// the lander on its way from `from` to where its flight starts, moving right as it gets there, with the instruments coming up
export function drawDescent(ctx: Ctx, w: number, h: number, day: Course, from: Pose, share: number, time: number): void {
  const { view } = opening(w, h, day);
  const { start } = day;
  const way = ease(share);
  const [endX, endY] = [view.sx(start.x), view.sy(start.z)];
  // a curve that comes in level, from behind
  const [viaX, viaY] = [endX - w * 0.25, endY];
  const curve = (a: number, b: number, c: number): number => (1 - way) ** 2 * a + 2 * (1 - way) * way * b + way ** 2 * c;
  const craft: [number, number] = [curve(from.x, viaX, endX), curve(from.y, viaY, endY)];
  const scale = between(from.scale, view.scale, way);
  ctx.save();
  ctx.translate(...craft);
  ctx.rotate(between(from.turn, start.pitch, ease(share * 1.5)));
  ctx.scale(scale, scale);
  // the engine brakes partway in, to be caught by the Moon
  drawLander(ctx, "Moon", share > 0.35 && share < 0.8, 0, time);
  ctx.restore();

  const { landed } = closing(share);
  if (!landed) return;
  ctx.globalAlpha = landed;
  const moon = WORLDS.find((world) => world.name === "Moon")!;
  drawHud(ctx, w, h, craft, {
    world: moon,
    vx: start.vx,
    vz: 0,
    altitude: Math.max(0, start.z - REST - groundAt(day, start.x)),
    rise: groundAt(day, start.x) - day.pad.z,
    tilt: (start.pitch * 180) / Math.PI,
    fuel: 1,
    time: 0,
    mass: moon.mass,
    waiting: true,
  });
  ctx.globalAlpha = 1;
}
