// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// what the Saturn V's launch looks like: its engines close up on the pad, the count, the climb with its instruments, and the
// way from its last stage into orbit about the day's Moon. ascent.ts has how it flies

import { drawDescent, drawEarthBehind, drawMoonAhead, drawMoonSky, ease, type Pose } from "./arrival";
import { type Ascent, type Coast, coast, mach, ORBITAL, SPACE, SPIN, STAGES, TO_THE_MOON } from "./ascent";
import { waver } from "./craft";
import { label, small, touchScreen } from "./hud";
import { drawScatter } from "./scatter";
import type { Vista } from "./pan";
import { drawSky, drawStars, LOOKS } from "./scenery";
import { EDGE, SAMPLES, SPAN } from "./model.generated";
import { coneShock, cornerShock } from "./shock";
import { spline } from "./spline";
import { type Course, type Mujoco, random } from "./sim";
import { token } from "./token";
import { WORLDS } from "./worlds";
import { type Cuts, drawWreck, shatter, solidOf, Wreck } from "./wreck";

type Ctx = CanvasRenderingContext2D;
type Point = [number, number];

export const COUNT = 5; // s of countdown
export const IGNITION = 3.4; // s into it, when the engines light
export const ARRIVAL = 4; // s from the last stage into orbit

// where the close-up starts, in the rocket's units: on the manifold that rings the middle engine, off its center
export const FOCUS: [across: number, up: number] = [0.09, 0.52];
const FLOOR = 2.5; // how far down the foot of the pad is

// what the rocket has let go of, as how long ago, s
export interface Stack {
  first?: number; // the first stage
  second?: number;
  apart?: number; // the last stage and the spacecraft, leaving the lander
  power: number; // how hard the engines in use burn, 0 to 1
}

function circle(ctx: Ctx, color: string | CanvasGradient, x: number, y: number, radius: number): void {
  ctx.fillStyle = color;
  ctx.beginPath();
  ctx.arc(x, y, radius, 0, 2 * Math.PI);
  ctx.fill();
}

function shape(ctx: Ctx, color: string | CanvasGradient, points: Point[]): void {
  ctx.fillStyle = color;
  ctx.beginPath();
  points.forEach(([x, y]) => ctx.lineTo(x, y));
  ctx.fill();
}

function box(ctx: Ctx, color: string, x: number, y: number, width: number, height: number): void {
  ctx.fillStyle = color;
  ctx.fillRect(x, y, width, height);
}

// shading from one side to the other, which makes a flat shape look round
function curved(ctx: Ctx, half: number, lit: string, mid: string, shade: string): CanvasGradient {
  const paint = ctx.createLinearGradient(-half, 0, half, 0);
  paint.addColorStop(0, mid);
  paint.addColorStop(0.35, lit);
  paint.addColorStop(1, shade);
  return paint;
}

// a round section of the rocket, `low` half wide at its bottom and `high` at its top
function section(ctx: Ctx, bottom: number, top: number, low: number, high = low, silver = false): void {
  const paint = silver ? curved(ctx, low, "#e2e8f0", "#94a3b8", "#475569") : curved(ctx, low, "#ffffff", "#e2e8f0", "#64748b");
  shape(ctx, paint, [[-low, bottom], [low, bottom], [high, top], [-high, top]]);
}

// an engine's bell below (x, top)
function bell(ctx: Ctx, x: number, top: number, half: number, length: number): void {
  const paint = curved(ctx, 1, "#94a3b8", "#475569", "#1e293b");
  shape(ctx, paint, [[x - half * 0.5, top], [x + half * 0.5, top], [x + half, top + length], [x - half, top + length]]);
}

// an F-1, which is what is looked at close up: its plumbing and chamber, and a bell wrapped in cooling tubes, with the
// manifold that rings it and the lip at its mouth. one at the back is darker
function f1(ctx: Ctx, x: number, top: number, half: number, length: number, back = false): void {
  const waist = half * 0.34;
  const [neck, bend, mouth] = [top + length * 0.14, top + length * 0.36, top + length];
  ctx.save();
  ctx.translate(x, 0);
  // pumps and pipes
  box(ctx, "#334155", -waist * 1.7, top - 0.24, waist * 3.4, 0.14);
  for (const at of [-1.3, -0.45, 0.4, 1.15]) box(ctx, back ? "#475569" : "#94a3b8", waist * at, top - 0.34, waist * 0.22, 0.36);
  ctx.fillStyle = back ? curved(ctx, half, "#475569", "#1e293b", "#0f172a") : curved(ctx, half, "#cbd5e1", "#64748b", "#1e293b");
  ctx.beginPath();
  ctx.moveTo(-waist, neck);
  ctx.quadraticCurveTo(-half * 0.55, bend, -half, mouth);
  ctx.lineTo(half, mouth);
  ctx.quadraticCurveTo(half * 0.55, bend, waist, neck);
  ctx.fill();
  box(ctx, "#475569", -waist, top - 0.04, 2 * waist, neck - top + 0.05);
  ctx.strokeStyle = "rgba(15,23,42,0.45)";
  ctx.lineWidth = 0.008;
  ctx.beginPath();
  for (let k = -5; k <= 5; k++) {
    const at = k / 5.6;
    ctx.moveTo(at * waist, neck);
    ctx.quadraticCurveTo(at * half * 0.55, bend, at * half, mouth);
  }
  ctx.stroke();
  // how far out the bell's side is at height `y`, solved from its curve
  const flank = (y: number): number => {
    const [a, b] = [neck - 2 * bend + mouth, 2 * (bend - neck)];
    const t = (Math.sqrt(b * b - 4 * a * (neck - y)) - b) / (2 * a);
    return waist * (1 - t) ** 2 + 1.1 * half * t * (1 - t) + half * t ** 2;
  };
  // a ring around the bell, its sides sloping with the bell's
  const collar = (color: string, from: number, tall: number): void => {
    const [high, low] = [flank(from), flank(from + tall)];
    shape(ctx, color, [[-high, from], [high, from], [low, from + tall], [-low, from + tall]]);
  };
  const ring = top + length * 0.56;
  collar("#0f172a", ring, 0.075);
  collar("#94a3b8", ring + 0.012, 0.014);
  // the bolts around it, which are all there is to see at first
  const wide = flank(ring + 0.05);
  ctx.fillStyle = back ? "#475569" : "#94a3b8";
  ctx.beginPath();
  for (let at = -wide + 0.02; at < wide - 0.009; at += 0.035) {
    ctx.moveTo(at + 0.009, ring + 0.05);
    ctx.arc(at, ring + 0.05, 0.009, 0, 2 * Math.PI);
  }
  ctx.fill();
  collar(back ? "#64748b" : "#e2e8f0", mouth - 0.03, 0.03);
  ctx.restore();
}

// the parts of the Saturn V, each in units of the first stage's half width, with 0 at its bottom

function firstStage(ctx: Ctx): void {
  // two of its five engines are behind the other three
  for (const x of [-0.34, 0.34]) f1(ctx, x, -0.12, 0.29, 0.92, true);
  for (const x of [-0.66, 0, 0.66]) f1(ctx, x, 0, 0.32, 0.9);
  for (const side of [-1, 1]) shape(ctx, "#334155", [[side * 0.95, -2], [side * 1.8, 0.5], [side * 0.95, 0.3]]);
  section(ctx, 0, -8.4, 1);
  // engine fairings
  for (const side of [-1, 1]) shape(ctx, "#cbd5e1", [[side * 0.75, -1.6], [side * 1.25, 0.2], [side * 0.75, 0.2]]);
  // the black roll patterns it was tracked by
  for (const x of [-1, 0]) {
    box(ctx, "#1e293b", x, -1.9, 0.45, 1.9);
    box(ctx, "#1e293b", x, -8.4, 0.45, 1.5);
  }
  box(ctx, "#1e293b", -1, -4.2, 2, 0.12);
  // rows of rivets on the thrust structure
  for (const y of [-0.14, -1.98, -2.12]) for (let x = -0.95; x < 1; x += 0.1) box(ctx, "rgba(71,85,105,0.55)", x, y, 0.022, 0.022);
  // drawn a tenth the size, since a font under a pixel is not to be relied on
  ctx.save();
  ctx.scale(0.1, 0.1);
  ctx.fillStyle = "#dc2626";
  ctx.font = "900 8px sans-serif";
  ctx.textAlign = "center";
  [..."USA"].forEach((letter, i) => ctx.fillText(letter, 6, -58 + i * 8));
  ctx.restore();
}

// the ring between the first two stages, which drops on its own
function interstage(ctx: Ctx): void {
  section(ctx, -8.4, -9.4, 1);
  box(ctx, "#475569", -1, -8.55, 2, 0.15);
}

function secondStage(ctx: Ctx): void {
  for (const x of [-0.55, 0, 0.55]) bell(ctx, x, -9.4, 0.25, 0.8);
  section(ctx, -9.4, -14.2, 1);
  section(ctx, -14.2, -15.2, 1, 0.65);
  box(ctx, "#1e293b", -1, -9.65, 2, 0.25);
}

function thirdStage(ctx: Ctx): void {
  section(ctx, -15.2, -18.3, 0.65);
  box(ctx, "#1e293b", -0.65, -16.1, 0.3, 0.9);
  box(ctx, "#1e293b", 0, -16.1, 0.3, 0.9);
}

// the service and command modules, which leave the lunar module behind
function mothership(ctx: Ctx): void {
  bell(ctx, 0, -20.2, 0.22, 0.5);
  section(ctx, -20, -21.4, 0.39, 0.39, true);
  section(ctx, -21.4, -22.1, 0.39, 0.1, true);
}

// the cone around the lunar module, which opens into petals once it is time to take it out
function adapter(ctx: Ctx, open: number): void {
  if (!open) return section(ctx, -18.3, -20, 0.65, 0.39);
  for (const side of [-1, 1]) {
    ctx.save();
    ctx.translate(side * (0.65 + 3.5 * open * open), -18.3 + 2 * open * open);
    ctx.rotate(side * 1.8 * open);
    shape(ctx, "#e2e8f0", [[0, 0], [-side * 0.65, 0], [-side * 0.65, -1.7], [-side * 0.26, -1.7]]);
    ctx.restore();
  }
}

// the tower that would have pulled the crew clear of a failing rocket
function escapeTower(ctx: Ctx): void {
  ctx.strokeStyle = "#cbd5e1";
  ctx.lineWidth = 0.07;
  ctx.beginPath();
  ctx.moveTo(-0.2, -22);
  for (const [x, y] of [[0.14, -22.5], [-0.11, -23], [0.09, -23.5]] as const) ctx.lineTo(x, y);
  ctx.moveTo(0.2, -22);
  for (const [x, y] of [[-0.14, -22.5], [0.11, -23], [-0.09, -23.5]] as const) ctx.lineTo(x, y);
  ctx.stroke();
  section(ctx, -23.5, -24.9, 0.14);
  shape(ctx, "#1e293b", [[-0.14, -24.9], [0.14, -24.9], [0, -25.4]]);
}

// the launch platform and the red tower beside it. `arm` runs from 1, reaching the rocket, to 0, swung away
function drawPad(ctx: Ctx, x: number, floor: number, r: number, arm: number, t: number): void {
  const [near, far, top] = [x + 3 * r, x + 5.4 * r, floor - 29 * r];
  ctx.strokeStyle = "#b91c1c";
  ctx.lineWidth = r * 0.18;
  ctx.beginPath();
  // braces zigzag up between the two posts
  ctx.moveTo(near, floor);
  for (let i = 1; i <= 12; i++) ctx.lineTo(i % 2 ? far : near, floor - (i * (floor - top)) / 12);
  ctx.stroke();
  for (const post of [near, far]) box(ctx, "#dc2626", post - r * 0.18, top, r * 0.36, floor - top);
  // the crane on top
  box(ctx, "#dc2626", x + r, top - r * 0.5, 5.6 * r, r * 0.5);
  // swing arms, up the rocket
  for (const up of [7, 13.5, 20, 24]) {
    const reach = (near - x - (up > 17 ? 0.6 : 1.1) * r) * arm;
    box(ctx, "#dc2626", near - reach, floor - (up + FLOOR) * r, reach, r * 0.35);
  }
  // warning light
  circle(ctx, (t * 2) % 1 < 0.5 ? "#ef4444" : "#7f1d1d", far, top - r * 0.8, r * 0.3);
  // the platform, and the posts that hold the rocket down
  box(ctx, "#64748b", x - 4 * r, floor - 1.6 * r, 10 * r, 0.8 * r);
  for (const at of [-3.6, -1.8, 1.8, 5]) box(ctx, "#475569", x + at * r, floor - 0.8 * r, 0.6 * r, 0.8 * r);
  for (const side of [-1, 1]) box(ctx, "#475569", x + (side * 1.3 - 0.15) * r, floor - 2.6 * r, 0.3 * r, r);
}

// a flame from a nozzle at (x, y)
function flame(ctx: Ctx, color: string, x: number, y: number, width: number, length: number): void {
  ctx.fillStyle = color;
  ctx.beginPath();
  ctx.moveTo(x - width, y);
  ctx.bezierCurveTo(x - width * 1.6, y + length * 0.35, x - width * 0.35, y + length * 0.7, x, y + length);
  ctx.bezierCurveTo(x + width * 0.35, y + length * 0.7, x + width * 1.6, y + length * 0.35, x + width, y);
  ctx.fill();
}

// the countryside about the launch pad, on ground that is `floor` px down the screen under `x`, with the rocket `r` px in
// half width, which is 5 m
function drawCountry(ctx: Ctx, w: number, h: number, x: number, floor: number, r: number): void {
  const scale = r / 5;
  if (floor - 6 * scale > h) return;
  const view = { w, h, scale, sx: (along: number) => x + along * scale, sy: (up: number) => floor - up * scale };
  // the platform and tower reach farther to the left of the rocket
  drawScatter(ctx, "Earth", view, () => 0, { x: -5, half: 31 });
}

// the rocket as it stands, about (0, 0) at the bottom of where the first stage is or was. what it has let go of drifts off
export function drawRocket(ctx: Ctx, { first, second, apart, power }: Stack, time: number): void {
  // a part that, once let go, drifts off and turns about its middle
  const part = (draw: (ctx: Ctx) => void, gone: number, middle: number, [dx, dy]: Point, turn: number): void => {
    ctx.save();
    ctx.translate(dx * gone * gone, middle + dy * gone * gone);
    ctx.rotate(turn * gone);
    ctx.translate(0, -middle);
    draw(ctx);
    ctx.restore();
  };
  // the upper stages burn hydrogen, whose flame is pale
  const hydrogen = (xs: number[], nozzle: number, long: number): void => {
    for (const x of xs) {
      flame(ctx, "rgba(147,197,253,0.6)", x, nozzle, 0.24, long * waver(time));
      flame(ctx, "#e0f2fe", x, nozzle, 0.13, long * 0.5 * waver(time));
    }
  };

  if (power && second !== undefined) hydrogen([0], -14.4, 3.5);
  else if (power && first !== undefined) hydrogen([-0.55, 0, 0.55], -8.6, 4);
  else if (power) {
    const long = 9 * power * waver(time);
    const glow = ctx.createRadialGradient(0, 2, 0, 0, 2, 7);
    glow.addColorStop(0, `rgba(251,191,36,${0.5 * power})`);
    glow.addColorStop(1, "rgba(251,191,36,0)");
    circle(ctx, glow, 0, 2, 7);
    for (const at of [-0.66, 0, 0.66]) flame(ctx, token("warning"), at, 0.9, 0.55, long);
    for (const at of [-0.66, 0, 0.66]) flame(ctx, "#fb923c", at, 0.9, 0.36, long * 0.7);
    for (const at of [-0.66, 0, 0.66]) flame(ctx, "#fff6c2", at, 0.9, 0.2, long * 0.4);
  }

  part((c) => {
    // its engine is hidden in the stage below until that one goes
    if (second !== undefined) bell(c, 0, -15.2, 0.35, 0.8);
    thirdStage(c);
  }, apart ?? 0, -16.7, [0, 5], 0.08);
  part(mothership, apart ?? 0, -21, [0.2, -5], 0.05);
  adapter(ctx, apart ?? 0);
  part(secondStage, second ?? 0, -12, [0.3, 6], 0.1);
  part(interstage, Math.max(0, (first ?? 0) - 0.9), -8.9, [-0.2, 8], -0.1);
  part(firstStage, first ?? 0, -4.5, [-0.4, 6], -0.12);
  // the escape tower leaves under its own rocket
  const pulled = Math.max(0, (first ?? 0) - 1.5);
  if (pulled) {
    ctx.save();
    ctx.translate(4 * pulled ** 2, -9 * pulled ** 2);
    flame(ctx, token("warning"), 0, -23.5, 0.2, 2.5 * waver(time));
    ctx.restore();
  }
  part(escapeTower, pulled, -23.5, [4, -9], 0.4);

  // the flash of the charges that cut a part loose
  for (const [since, joint] of [[first, -8.4], [second, -15.2], [apart, -18.3]] as const) {
    if (since !== undefined && since < 0.4) circle(ctx, `rgba(255,237,170,${0.9 * (1 - since / 0.4)})`, 0, joint, 1 + 5 * since);
  }
}

// where the rocket is on the screen: (x, center) is where `middle`, up its axis, is drawn, `scale` px to a unit of it
export interface Framing {
  r: number; // half its width on the pad, px
  x: number;
  center: number;
  middle: number;
  scale: number;
}

// the view follows what is left of it, closing in as it gets shorter. `climb` is 0 on the pad and 1 once it is away
export function framing(w: number, h: number, { first, second }: Pick<Stack, "first" | "second">, climb: number): Framing {
  const r = Math.min(h * 0.018, w * 0.03);
  const [two, three] = [ease((first ?? 0) / 1.4), ease((second ?? 0) / 1.4)];
  const onPad = h * 0.86 - 15 * r;
  return {
    r,
    x: w / 2,
    center: onPad + (h * 0.54 - onPad) * ease(climb),
    middle: -12.5 - 4 * two - 2 * three,
    scale: r * (1 + 0.25 * two + 0.55 * three),
  };
}

// the camera on the pad: so close in on an engine that it takes a moment to tell what it is, pulling back to the whole
// rocket as the count goes
export function padFraming(w: number, h: number, count: number): Framing & { out: number } {
  const whole = framing(w, h, {}, 0);
  const out = ease(count / COUNT);
  const [across, up] = FOCUS;
  const scale = (h * 3.5) ** (1 - out) * whole.r ** out;
  const y = h * 0.5 * (1 - out) + (whole.center + (up - whole.middle) * whole.scale) * out;
  return { ...whole, x: whole.x - across * scale * (1 - out), center: y - (up - whole.middle) * scale, scale, out };
}

const MIST = (() => {
  const rand = random("mist");
  return Array.from({ length: 460 }, () => [rand(), rand(), rand(), rand()] as const);
})();
const BANKS = 14; // how many of them are soft banks, which cost far more to paint than motes do

// the cold that boils off the propellant, sinking about the engines: a few soft banks, and many fine motes
function drawMist(ctx: Ctx, w: number, h: number, { center, middle, scale }: Framing, time: number, strength: number): void {
  if (strength <= 0) return;
  // close in, the mist keeps to the screen's size and not the engine's, so that there is still mist to see
  const spread = Math.min(scale, h * 0.3);
  const size = Math.min(4, Math.max(1, scale * 0.01));
  const up = FOCUS[1];
  const about = center + (up - middle) * scale;
  MIST.forEach(([a, b, c, d], i) => {
    const soft = i < BANKS;
    const fallen = (b + time * (0.025 + 0.05 * c)) % 1;
    const u = (a * 2 - 1) * (soft ? 2.6 : 3.4) + 0.35 * Math.sin(time * (0.3 + d) + 6 * d) * (1 + fallen);
    const px = w / 2 + u * spread;
    const py = about + (fallen * 4.6 - 2 - up) * spread;
    const radius = spread * (0.35 + 0.6 * d);
    const reach = soft ? radius : 10;
    if (px < -reach || px > w + reach || py < -reach || py > h + reach) return;
    // fades in and out over its fall
    const seen = strength * Math.sin(Math.PI * fallen);
    if (soft) {
      const paint = ctx.createRadialGradient(px, py, 0, px, py, radius);
      paint.addColorStop(0, `rgba(226,232,240,${0.24 * seen})`);
      paint.addColorStop(1, "rgba(226,232,240,0)");
      circle(ctx, paint, px, py, radius);
    } else {
      box(ctx, `rgba(241,245,249,${0.55 * seen * d})`, px, py, size * (0.6 + c), size * (0.6 + c));
    }
  });
}

// clouds of smoke roll out along the ground, `burning` s after the engines light
function drawSmoke(ctx: Ctx, x: number, floor: number, r: number, burning: number): void {
  if (burning <= 0) return;
  const smoke = random("smoke");
  for (let i = 0; i < 56; i++) {
    const [phase, out, lift] = [smoke(), smoke() * 2 - 1, smoke()];
    const age = (burning * 1.1 + phase) % 1;
    const radius = r * (0.9 + age * 3.3) * Math.min(1, burning);
    circle(ctx, `rgba(226,232,240,${0.6 * (1 - age)})`, x + out * (3 + age * 24) * r, floor - r * (0.5 + 4 * age * lift), radius);
  }
}

// the game's name, which drops in as the screen opens
function drawTitle(ctx: Ctx, w: number, h: number, time: number): void {
  const size = Math.min(112, w * 0.14, h * 0.12);
  const y = h * 0.2 - Math.max(0, 1 - time / 0.7) ** 3 * h * 0.3;
  const x = w / 2;
  ctx.font = `900 ${size}px "Roboto Variable", sans-serif`;
  // offset copies read as depth
  for (const [color, offset] of [["#0f172a", 0.1], [token("accent-500"), 0.05], ["#ffffff", 0]] as const) {
    ctx.fillStyle = color;
    ctx.fillText("GRAVITY", x + size * offset, y + size * offset);
  }
}

// on the pad, `count` s into the countdown. `time` is how long the screen has been up
// the Earth's ground about the launch, which is flat, along whatever surface it is given
const launchLand = (w: number, h: number): Vista["land"] => (ctx, surface, shift) => {
  ctx.fillStyle = LOOKS.Earth!.soil[0];
  ctx.beginPath();
  ctx.moveTo(0, h);
  for (let x = 0; x <= w + 8; x += 8) ctx.lineTo(x, surface(x + shift));
  ctx.lineTo(w + 8, h);
  ctx.fill();
};

// `bare` leaves out the sky, the ground, and the words, which are for what it gives back to draw
export function drawPadScene(ctx: Ctx, w: number, h: number, count: number, time: number, bare = false): Vista {
  const view = padFraming(w, h, count);
  const { x, center, middle, scale, out } = view;
  const floor = center + (FLOOR - middle) * scale;
  const burning = Math.max(0, count - IGNITION);

  const sky: Vista["sky"] = (c, along, across) => {
    drawSky(c, "Earth", w, h, h * 0.86, { along, up: 0 }, 0, h * 0.86, across);
    // dim before dawn close in, brightening as the view pulls back
    c.fillStyle = `rgba(2,6,23,${0.5 * (1 - out)})`;
    c.fillRect(0, 0, w, h);
  };
  if (!bare) {
    sky(ctx, 0, 0);
    ctx.fillStyle = LOOKS.Earth!.soil[0];
    ctx.fillRect(0, floor, w, h);
  }
  drawCountry(ctx, w, h, x, floor, scale);
  // the tower stands on the side it leans away from
  ctx.save();
  ctx.translate(x, 0);
  ctx.scale(-1, 1);
  drawPad(ctx, 0, floor, scale, Math.max(0, Math.min(1, (IGNITION + 0.9 - count) / 0.6)), time);
  ctx.restore();

  const shake = burning ? (((time * 53) % 1) - 0.5) * scale * 0.08 : 0;
  ctx.save();
  ctx.translate(x + shake, center);
  ctx.scale(scale, scale);
  ctx.translate(0, -middle);
  drawRocket(ctx, { power: burning ? 0.2 + (0.8 * burning) / (COUNT - IGNITION) : 0 }, time);
  ctx.restore();
  drawMist(ctx, w, h, view, time, 1 - ease((count - IGNITION + 0.6) / 1.2));
  drawSmoke(ctx, x, floor, scale, burning);
  const vista: Vista = { sky, surface: () => floor, land: launchLand(w, h) };
  if (bare) return vista;

  ctx.textAlign = "center";
  drawTitle(ctx, w, h, time);
  ctx.fillStyle = "white";
  ctx.font = "900 56px sans-serif";
  if (count > 0) ctx.fillText(String(Math.ceil(COUNT - count)), w / 2, h * 0.34);
  ctx.font = "bold 16px ui-monospace, monospace";
  const thumbs = touchScreen();
  // clear of the buttons for thumbs, which fill a tall screen's width
  const foot = h - (!thumbs ? 48 : h > w ? 164 : 24);
  label(ctx, count >= IGNITION ? "IGNITION" : "HOLD ↑ TO START THE COUNT", w / 2, foot);
  ctx.font = "12px ui-monospace, monospace";
  if (!thumbs) label(ctx, "Enter skips to the Moon", w / 2, h - 24);
  ctx.textAlign = "left";
  return vista;
}

const wrap = (value: number, length: number): number => ((value % length) + length) % length;

const CLOUDS = (() => {
  const rand = random("climb");
  return Array.from({ length: 40 }, () => [rand(), 900 + rand() * 13_000, 0.5 + rand()] as const);
})();

// the Earth, as round as it looks from where the rocket has got to, its land and weather going by
function drawLimb(ctx: Ctx, w: number, h: number, { h: altitude, x }: Ascent): void {
  const risen = ease((altitude - 5_000) / 80_000);
  if (!risen) return;
  // far rounder than the real one, so that the ground is seen to curve away
  const radius = w * (4 - 2.8 * risen);
  const top = h * (1.1 - 0.34 * risen);
  const middle = top + radius;
  circle(ctx, "rgba(125,190,255,0.22)", w / 2, middle, radius + h * 0.025);
  const sea = ctx.createLinearGradient(0, top, 0, h);
  sea.addColorStop(0, "#3f8fd6");
  sea.addColorStop(1, "#0c2f66");
  circle(ctx, sea, w / 2, middle, radius);
  // patches come around from the right, each a step of `gap` apart
  const gap = 0.05;
  const turned = x / 4e6;
  for (let k = -10; k <= 10; k++) {
    const i = k + Math.floor(turned / gap);
    const [a, b, c] = MIST[wrap(i, 64)]!;
    const angle = (k - wrap(turned, gap) / gap + a * 0.6) * gap;
    ctx.save();
    ctx.translate(w / 2 + radius * Math.sin(angle), middle - radius * Math.cos(angle) + (0.03 + 0.16 * b) * h);
    ctx.rotate(angle);
    ctx.fillStyle = c < 0.5 ? "rgba(79,154,91,0.7)" : "rgba(255,255,255,0.5)";
    ctx.beginPath();
    ctx.ellipse(0, 0, w * (0.03 + 0.05 * c), h * 0.012 * (1 + a), 0, 0, 2 * Math.PI);
    ctx.fill();
    ctx.restore();
  }
}

// a number with its name over it
function reading(ctx: Ctx, x: number, y: number, name: string, value: string, color = "white", tight = false): void {
  ctx.fillStyle = "#cbd5e1";
  ctx.font = "11px ui-monospace, monospace";
  label(ctx, name, x, y);
  ctx.fillStyle = color;
  ctx.font = `bold ${tight ? 14 : 18}px ui-monospace, monospace`;
  label(ctx, value, x, y + (tight ? 15 : 20));
}

const amount = (value: number): string => Math.round(value).toLocaleString("en-US");

// mission time as minutes and seconds, with hours once there are any
function timed(seconds: number): string {
  const whole = Math.floor(seconds);
  const two = (n: number): string => String(n).padStart(2, "0");
  const [hours, minutes] = [Math.floor(whole / 3600), Math.floor(whole / 60) % 60];
  return `${hours ? `${hours}:` : ""}${two(minutes)}:${two(whole % 60)}`;
}

// the highest and lowest of the path with the engines off, and how long until each
export function apsides({ highest, lowest, escapes, toApogee, toPerigee }: Coast): [name: string, value: string][] {
  const when = (s: number | undefined, never: string): string => (s === undefined ? never : ` IN ${timed(s)}`);
  return [
    [`APOGEE${when(toApogee, escapes ? "" : " PASSED")}`, escapes ? "none" : `${amount(highest / 1000)} km`],
    [`PERIGEE${when(toPerigee, lowest < 0 ? " BELOW GROUND" : " PASSED")}`, `${amount(lowest / 1000)} km`],
  ];
}

const EARTH = 6.371e6; // m, its radius
const SOON = 25; // s of the game until the ground, under which falling is urgent

// s of the game until it would be back on the ground with its engines off, if it would at all
function downIn({ stage }: Ascent, falls: number | undefined): number | undefined {
  return falls === undefined ? undefined : falls / STAGES[stage]!.warp;
}

// how far from the Earth's middle an altitude is drawn, in its radii. it is to scale, so that the path keeps its shape,
// but for the lowest of space being lifted clear of the globe, or a low orbit would hug it
const drawn = (altitude: number): number => 1 + altitude / EARTH + 0.12 * Math.max(0, Math.min(1, altitude / 200_000));

// the Earth and the path it would coast along, which says whether it is in danger of falling. it is where it is now at the
// right, going down the screen, and the view draws back to take in as much of the path as it can
function drawOrbit(ctx: Ctx, w: number, h: number, ascent: Ascent, { lowest, escapes, falls, path, conic }: Coast): void {
  const down = downIn(ascent, falls);
  const tight = small(w, h);
  const [wide, tall] = tight ? [Math.min(150, w * 0.26), 70] : [Math.min(240, w * 0.3), Math.min(150, h * 0.18)];
  // a small wide screen has the stage's readings at its edge, which the diagram stands inside of
  const [left, top] = tight ? [w - wide - (w > h ? 112 : 8), 56] : [w - wide - 12, 60];

  // only the path's color says how safe it is
  let color = token("success");
  if (down !== undefined) color = token(ascent.vz < 0 && down < SOON ? "danger" : "warning");
  else if (escapes) color = token("accent-500");
  else if (lowest < SPACE) color = token("warning");

  // what has to fit: the globe, and the path as far as a few of its radii
  const spots = conic.map(([around, altitude]): Point => [drawn(altitude) * Math.cos(around), drawn(altitude) * Math.sin(around)]);
  const fit = (axis: 0 | 1): [number, number] => {
    const values = [-1.15, 1.15, ...spots.map((s) => Math.max(-4.5, Math.min(4.5, s[axis])))];
    return [Math.min(...values), Math.max(...values)];
  };
  const [[x0, x1], [y0, y1]] = [fit(0), fit(1)];
  const scale = 0.92 * Math.min(wide / (x1 - x0), tall / (y1 - y0));
  const [x, y] = [left + wide / 2 - (scale * (x0 + x1)) / 2, top + tall / 2 - (scale * (y0 + y1)) / 2];
  const at = (around: number, altitude: number): Point => {
    const far = scale * drawn(altitude);
    return [x + far * Math.cos(around), y + far * Math.sin(around)];
  };
  const trace = (points: [number, number][], alpha: number, thick: number): void => {
    ctx.globalAlpha = alpha;
    ctx.lineWidth = thick;
    ctx.beginPath();
    spline(ctx, points.map(([around, altitude]) => at(around, altitude)));
    ctx.stroke();
    ctx.globalAlpha = 1;
  };

  ctx.save();
  ctx.beginPath();
  ctx.rect(left, top, wide, tall);
  ctx.fillStyle = "rgba(2,6,23,0.6)";
  ctx.fill();
  ctx.clip();
  circle(ctx, "rgba(125,190,255,0.25)", x, y, scale * drawn(SPACE));
  circle(ctx, "#1d4f91", x, y, scale);
  ctx.strokeStyle = color;
  // the shape it is on, faintly, and the way ahead along it
  trace(conic, 0.4, 1);
  trace(path, 1, 2);
  circle(ctx, "white", ...at(0, ascent.h), 3);
  ctx.restore();
}

// where the rocket widens going back from its nose, in its units: how far up, its half width there, and the half angle
// it widens at. the escape tower's tip, the command module, the lunar module's adapter, the interstage, and the fins
const WIDENINGS = [
  [-25.4, 0, Math.atan(0.14 / 0.5)],
  [-22.1, 0.1, Math.atan(0.29 / 0.7)],
  [-20, 0.39, Math.atan(0.26 / 1.7)],
  [-15.2, 0.65, Math.atan(0.35 / 1)],
  [-2, 1, Math.atan(0.85 / 2.5)],
] as const;

// the air showing the rocket near and pass the speed of sound. a collar of cloud forms where it stops widening, and the air
// expands and cools, while the air is still damp. then a shock leaves each widening, at the angle the air there gives it,
// and leans back to the Mach angle farther out. each is worked out from the speed ahead of the rocket
function drawShock(ctx: Ctx, speed: number, altitude: number, whole: boolean, time: number): void {
  const damp = Math.max(0, Math.min(1, (14_000 - altitude) / 4000));
  const vapor = damp * Math.max(0, 1 - ((speed - 1.02) / 0.25) ** 2);
  if (vapor > 0) {
    for (const [from, body, half, long] of [[-18.3, 0.65, 4.5, 4.5], [-14.2, 1, 5.5, 5.5]] as const) {
      // it swells slowly, not flickering as a flame does
      const [wide, to] = [half * (1 + 0.04 * Math.sin(time * 6 + from)), from + long];
      const paint = ctx.createLinearGradient(0, from, 0, to + 1);
      paint.addColorStop(0, `rgba(255,255,255,${0.85 * vapor})`);
      paint.addColorStop(1, "rgba(255,255,255,0)");
      ctx.fillStyle = paint;
      ctx.beginPath();
      ctx.moveTo(-body, from);
      ctx.lineTo(-wide, to);
      ctx.quadraticCurveTo(0, to + 1.6, wide, to);
      ctx.lineTo(body, from);
      ctx.fill();
    }
  }

  // thinner air carries a fainter one
  const air = Math.exp(-altitude / 8500);
  const seen = Math.min(1, (speed - 1) / 0.1) * Math.min(1, 1.6 * Math.sqrt(air));
  // too faint to see is too faint to be worth solving for
  if (seen < 0.05) return;
  const far = Math.asin(1 / speed); // the Mach angle
  WIDENINGS.forEach(([from, body, half], i) => {
    // the fins go with the first stage
    if (!whole && from > -9) return;
    // only the tip of the nose is a cone to the air. the rest turn it as corners do
    const near = i ? cornerShock(speed, half) : coneShock(speed, half);
    // one near square to the flow stands a little ahead of its widening
    const ahead = 1.5 * Math.max(0, near - 1.3);
    for (const side of [-1, 1]) {
      let [x, y] = [side * body, from - ahead];
      const points: Point[] = [[x, y]];
      for (let gone = 0, piece = 0.4; gone < 30; gone += piece, piece *= 1.2) {
        const angle = far + (near - far) * Math.exp(-gone / 4);
        [x, y] = [x + side * piece * Math.sin(angle), y + piece * Math.cos(angle)];
        points.push([x, y]);
      }
      const paint = ctx.createLinearGradient(side * body, from - ahead, x, y);
      paint.addColorStop(0, `rgba(241,245,249,${(i ? 0.6 : 0.85) * seen})`);
      paint.addColorStop(1, "rgba(241,245,249,0)");
      ctx.strokeStyle = paint;
      for (const thick of [0.9, 0.22]) {
        ctx.globalAlpha = thick > 0.5 ? 0.35 : 1;
        ctx.lineWidth = thick;
        ctx.beginPath();
        points.forEach(([px, py]) => ctx.lineTo(px, py));
        ctx.stroke();
      }
    }
  });
  ctx.globalAlpha = 1;
}

function drawAscentHud(ctx: Ctx, w: number, h: number, ascent: Ascent, best: number | undefined): void {
  const stage = STAGES[ascent.stage]!;
  const falling = ascent.vz < 0;
  ctx.save();
  const path = coast(ascent);
  // the pad and the first moments have nothing to coast along
  const coasting = ascent.h > 1000 && !ascent.crashed;
  if (coasting) drawOrbit(ctx, w, h, ascent, path);

  const tight = small(w, h);
  const [thumbs, upright] = [touchScreen(), h > w];
  // down the sides, from under the top bar and the diagram on a small screen
  const [top, step] = tight ? [upright ? 160 : 64, 35] : [h * 0.34, 48];
  const margin = tight ? 8 : 16;
  ctx.textAlign = "left";
  [
    ["ALTITUDE", `${amount(ascent.h / 1000)} km`],
    ["CLIMB", `${amount(ascent.vz)} m/s`],
    ["PITCH", `${Math.round((ascent.pitch * 180) / Math.PI)}°`],
    ["MISSION TIME", `T+${timed(ascent.time)}`],
    ...(coasting ? apsides(path) : []),
  ].forEach(([name, value], i) => reading(ctx, margin, top + i * step, name!, value!, falling && name === "CLIMB" ? token("danger") : "white", tight));

  ctx.textAlign = "right";
  [
    [`STAGE ${ascent.stage + 1} OF ${STAGES.length}`, stage.name],
    ["MASS", `${amount(ascent.mass / 1000)} t`],
    ["THRUST", `${(ascent.thrust / 1e6).toFixed(1)} MN`],
  ].forEach(([name, value], i) => reading(ctx, w - margin, top + i * step, name!, value!, "white", tight));
  const left = ascent.propellant / stage.propellant;
  box(ctx, "rgba(2,6,23,0.6)", w - margin - 96, top + 3 * step + 4, 96, 9);
  box(ctx, left < 0.1 ? token("danger") : token("success"), w - margin - 96, top + 3 * step + 4, 96 * left, 9);

  // sideways speed, which is what counts, against what it takes to get anywhere. it is over the buttons for thumbs on a
  // tall screen, and between them on a wide one
  const wide = Math.min(thumbs && !upright ? w - 340 : w * 0.7, 460);
  const rise = !thumbs ? 66 : upright ? 180 : tight ? 50 : 66;
  const [from, y, most] = [w / 2 - wide / 2, h - rise, 12_000];
  const along = (speed: number): number => from + wide * Math.max(0, Math.min(1, speed / most));
  ctx.textAlign = "center";
  ctx.fillStyle = "white";
  ctx.font = `900 ${tight ? 24 : 34}px ui-monospace, monospace`;
  label(ctx, `${amount(ascent.vx)} m/s`, w / 2, y - 16);
  box(ctx, "rgba(2,6,23,0.6)", from, y, wide, 10);
  box(ctx, token("accent-500"), from, y, along(ascent.vx) - from, 10);
  ctx.font = "11px ui-monospace, monospace";
  for (const [speed, name] of [[ORBITAL, "ORBIT"], [TO_THE_MOON, "MOON"]] as const) {
    box(ctx, "white", along(speed) - 1, y - 3, 2, 16);
    ctx.fillStyle = "white";
    label(ctx, name, along(speed), y + 26);
  }
  if (best !== undefined) box(ctx, token("warning"), along(best) - 1, y - 6, 2, 22);
  ctx.fillStyle = "#cbd5e1";
  if (!thumbs) label(ctx, "SIDEWAYS SPEED · ← → STEER · SPACE DROPS A STAGE", w / 2, h - 16);

  const down = falling ? downIn(ascent, path.falls) : undefined;
  const sinking = down !== undefined && down < SOON && !ascent.over;
  const spent = thumbs ? "PRESS STAGE" : "PRESS SPACE TO STAGE";
  const warning = ascent.spent ? spent : sinking ? "FALLING · NOSE UP" : "";
  if (warning && (ascent.clock * 3) % 1 < 0.65) {
    ctx.fillStyle = token("warning");
    ctx.font = `900 ${tight ? 18 : 24}px ui-monospace, monospace`;
    label(ctx, warning, w / 2, h * 0.24);
  }
  ctx.restore();
}

// what is left of a rocket that hit the ground `since` s ago
function drawBlast(ctx: Ctx, x: number, y: number, r: number, since: number): void {
  const bits = random("blast");
  for (let i = 0; i < 60; i++) {
    const [way, speed, size] = [bits() * Math.PI, 3 + bits() * 16, 0.3 + bits()];
    const far = r * speed * Math.min(since, 1.5);
    box(ctx, i % 3 ? "#cbd5e1" : "#475569", x + Math.cos(way) * far, y - Math.sin(way) * far + r * 9 * since * since, r * size, r * size);
  }
  for (const [color, size] of [[token("warning"), 9], ["#fb923c", 6], ["#fff6c2", 3]] as const) {
    ctx.globalAlpha = Math.max(0, 1 - since / 1.2);
    circle(ctx, color, x, y, r * size * (0.4 + since));
  }
  ctx.globalAlpha = 1;
}

// cuts around all of the rocket, at its joints and between them
const CUTS: Cuts = { across: [-2, 0, 2], down: [-25.6, -23.5, -20, -18.3, -15.2, -12.2, -9.4, -6.3, -3.2, 1.2] };
const BOTTOM = [0, 9.4, 15.2]; // how far up the rocket what is left of it starts, by stage

// what is still on the rocket with `stage` burning, about (0, 0) where the first stage's bottom is or was
export function drawRemains(ctx: Ctx, stage: number): void {
  if (stage < 1) {
    firstStage(ctx);
    interstage(ctx);
    escapeTower(ctx);
  }
  if (stage < 2) secondStage(ctx);
  else bell(ctx, 0, -15.2, 0.35, 0.8);
  thirdStage(ctx);
  adapter(ctx, 0);
  mothership(ctx);
}

// the rocket as it hit the ground, broken into pieces, a meter of which is a unit of its drawing. it may have hit far
// faster than could be watched, so its speeds are cut down
export function breakUp(mujoco: Mujoco, { stage, pitch, impact }: Ascent, seed: string): Wreck {
  const paint = (ctx: Ctx): void => drawRemains(ctx, stage);
  const bottom = BOTTOM[stage]!;
  const at = {
    x: -bottom * Math.sin(pitch), z: 0.5 - bottom * Math.cos(pitch), pitch, mass: 3000, paint,
    arrival: { vx: Math.max(-12, Math.min(12, impact.vx / 10)), vz: Math.max(-30, Math.min(0, impact.vz / 10)) },
  };
  const ground = { ground: Array<number>(SAMPLES).fill(0), span: EDGE, period: 2 * SPAN };
  return new Wreck(mujoco, WORLDS.find((world) => world.name === "Earth")!, ground, shatter(seed, solidOf(paint, CUTS), CUTS), at, seed);
}

// the pieces of a crashed rocket, `ended` s on, over the country where it came down
function drawCrash(
  ctx: Ctx, w: number, h: number, ascent: Ascent, wreck: Wreck, time: number, ended: number, bare: boolean,
): Vista {
  const { x, scale } = framing(w, h, {}, 1);
  const floor = h * 0.86;
  const from = { w, h, scale, sx: (along: number) => x + along * scale, sy: (up: number) => floor - up * scale };
  // the camera keeps it between the top of the screen and where the report sits
  const view = wreck.view(from, { left: 0, top: 70, right: w, bottom: h - 12 - Math.min(0.45 * h, 336) });
  const [horizon, along] = [view.sy(0), ascent.x / 40 + view.middle];
  const sky: Vista["sky"] = (c, more, across) =>
    drawSky(c, "Earth", w, h, horizon, { along: along + more, up: 0 }, 0, floor, across);
  if (!bare) {
    sky(ctx, 0, 0);
    ctx.fillStyle = LOOKS.Earth!.soil[0];
    ctx.fillRect(0, horizon, w, h);
  }
  drawScatter(ctx, "Earth", view, () => 0, { x: 0, half: 8 });
  drawWreck(ctx, view, wreck, time);
  if (ended < 1.5) drawBlast(ctx, view.sx(0), view.sy(1), view.scale, ended);
  return { sky, surface: () => horizon, land: launchLand(w, h) };
}

// the climb as `ascent` has it. `best` is the speed to beat, and `ended` how long since it was over, s. `wreck` is what
// is left of a rocket that hit the ground, and `bare` is as for the pad
export function drawAscent(
  ctx: Ctx, w: number, h: number, ascent: Ascent, time: number, best?: number, ended = 0, wreck?: Wreck | null, bare = false,
): Vista {
  if (wreck) {
    const vista = drawCrash(ctx, w, h, ascent, wreck, time, ended, bare);
    if (!bare) drawAscentHud(ctx, w, h, ascent, best);
    return vista;
  }
  const since = (i: number): number | undefined => (ascent.staged[i] === undefined ? undefined : ascent.clock + ended - ascent.staged[i]);
  const stack: Stack = { first: since(0), second: since(1), power: ascent.thrust > 0 ? 1 : 0 };
  const view = framing(w, h, stack, ascent.clock / 1.5);
  const { r, x, center, middle, scale } = view;
  const lean = ascent.pitch;
  const floor = h * 0.86 + (ascent.h / 700) * h;
  const space = ease(ascent.h / 60_000);

  // the hills fall away more slowly than the ground does, and slide by
  const sky: Vista["sky"] = (c, along, across) => {
    drawSky(c, "Earth", w, h, Math.min(floor, 3 * h), { along: ascent.x / 40 + along, up: 0 }, 0, h * 0.86, across);
    c.globalAlpha = space;
    c.fillStyle = "black";
    c.fillRect(0, 0, w, h);
    drawStars(c, w, h, -ascent.x / 2500, ascent.h / 1500);
    c.globalAlpha = 1;
    drawLimb(c, w, h, ascent);
  };
  if (!bare) sky(ctx, 0, 0);
  const padX = x - (ascent.x / 700) * h;
  if (floor < h) {
    if (!bare) {
      ctx.fillStyle = LOOKS.Earth!.soil[0];
      ctx.fillRect(0, floor, w, h);
    }
    drawCountry(ctx, w, h, padX, floor, r);
  }
  if (floor - 30 * r < h) {
    ctx.save();
    ctx.translate(padX, 0);
    ctx.scale(-1, 1);
    drawPad(ctx, 0, floor, r, 0, time);
    ctx.restore();
  }
  for (const [across, altitude, size] of CLOUDS) {
    const y = h * 0.6 + ((ascent.h - altitude) / 1500) * h;
    if (y < -40 || y > h + 40) continue;
    const half = w * 0.06 * size;
    ctx.fillStyle = "rgba(255,255,255,0.3)";
    ctx.beginPath();
    ctx.ellipse(wrap(across * w - ascent.x / 20, w + 4 * half) - 2 * half, y, half, half * 0.24, 0, 0, 2 * Math.PI);
    ctx.fill();
  }
  drawSmoke(ctx, padX, floor, r, ascent.clock < 6 ? COUNT - IGNITION + ascent.clock : 0);

  // where a point of the rocket `up` its axis is on the screen
  const along = (up: number): Point => [x - (up - middle) * scale * Math.sin(lean), center + (up - middle) * scale * Math.cos(lean)];
  if (ascent.crashed) {
    drawBlast(ctx, x, Math.min(floor, h * 0.75), r, ended);
  } else {
    // smoke behind, while there is air to hold it
    if (ascent.thrust > 0 && space < 1) {
      const [nozzleX, nozzleY] = along([0.9, -8.6, -14.4][ascent.stage]!);
      for (let k = 0; k < 40; k++) {
        const behind = (9 + k) * scale * 0.9;
        const jitter = (((k * 0.618 + time * 3) % 1) - 0.5) * r * (1 + k * 0.2);
        const px = nozzleX - behind * Math.sin(lean) + jitter * Math.cos(lean);
        const py = nozzleY + behind * Math.cos(lean) + jitter * Math.sin(lean);
        if (py < floor) circle(ctx, `rgba(226,232,240,${0.3 * (1 - k / 40) * (1 - space)})`, px, py, r * (0.8 + k * 0.1));
      }
    }
    const shake = stack.power && ascent.stage === 0 ? (((time * 53) % 1) - 0.5) * r * 0.12 : 0;
    ctx.save();
    ctx.translate(x + shake, center);
    ctx.rotate(lean);
    ctx.scale(scale, scale);
    ctx.translate(0, -middle);
    drawRocket(ctx, stack, time);
    // only going nose first, as its shape assumes
    const forward = (ascent.vx - SPIN) * Math.sin(lean) + ascent.vz * Math.cos(lean);
    if (forward > 0) drawShock(ctx, mach(ascent), ascent.h, stack.first === undefined, time);
    ctx.restore();
  }
  if (!bare) drawAscentHud(ctx, w, h, ascent, best);
  // high up, the ground is taken to be just off the screen
  return { sky, surface: () => Math.min(floor, 1.2 * h), land: launchLand(w, h) };
}

// `t` s into the way from the last stage, which was leaning `lean`, into orbit for the flight `day`
export function drawArrival(ctx: Ctx, w: number, h: number, t: number, day: Course, lean: number): void {
  const share = Math.max(0, Math.min(1, (t - 0.6) / (ARRIVAL - 0.6)));
  // the ground is already sliding by at the speed the flight starts at, so that nothing lurches when it takes over
  const travel = -day.start.vx * (ARRIVAL - t);
  drawMoonSky(ctx, w, h, day, share, 12 * (ARRIVAL - t) ** 2, travel);
  drawEarthBehind(ctx, w, h, day, t / ARRIVAL);
  ctx.save();
  drawMoonAhead(ctx, w, h, day, share, ease(t / 0.8), travel);
  ctx.restore();

  // the two stages long gone, so that only the third and what it carries are left
  const stack: Stack = { first: 99, second: 99, apart: t, power: 0 };
  const { x, center, middle, scale } = framing(w, h, stack, 1);
  // the lander rides inside the adapter until it opens, then makes its own way
  const [ridingX, ridingY] = [x + (19.1 + middle) * scale * Math.sin(lean), center - (19.1 + middle) * scale * Math.cos(lean)];
  const from: Pose = { x: ridingX, y: ridingY, turn: lean, scale: 0.3 * scale };
  const lander = (): void => drawDescent(ctx, w, h, day, from, share, t);
  if (t < 0.6) lander();
  ctx.save();
  ctx.translate(x, center);
  ctx.rotate(lean);
  ctx.scale(scale, scale);
  ctx.translate(0, -middle);
  drawRocket(ctx, stack, t);
  ctx.restore();
  if (t >= 0.6) lander();

  ctx.textAlign = "center";
  ctx.fillStyle = "white";
  ctx.globalAlpha = 1 - ease(t - ARRIVAL + 1.5);
  ctx.font = "13px ui-monospace, monospace";
  ctx.fillText(touchScreen() ? "Tap to skip" : "Press Enter to skip", w / 2, h - 24);
  // out of black
  ctx.globalAlpha = 1 - ease(t / 0.4);
  ctx.fillStyle = "black";
  ctx.fillRect(0, 0, w, h);
  ctx.globalAlpha = 1;
  ctx.textAlign = "left";
}
