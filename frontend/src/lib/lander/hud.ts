// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// flight instruments as an airplane's head-up display has them: moving tapes for the speeds and the height, and an arc for tilt

import { shownHeight, shownSpeed } from "./scale";
import { LOOKS, METHANE } from "./scenery";
import { LIMITS, PROBE } from "./sim";
import { spline } from "./spline";
import { token } from "./token";
import type { World } from "./worlds";

type Ctx = CanvasRenderingContext2D;

// the game's own speeds and heights, which `world` says how to show
export interface Readout {
  world: World;
  vx: number;
  deck?: number; // m/s a floating pad drifts, which the drift tape is then measured from
  vz: number;
  altitude: number;
  rise?: number; // m the ground below stands over the pad
  tilt: number; // degrees, positive to the right
  bank?: number; // degrees a shell is rolled from lifting straight up, shown in place of the tilt
  fuel?: number; // 0 to 1, left out for a lander with no engine
  flap?: number; // -1 to 1, a probe's, shown in place of the tilt
  probe?: boolean; // whether what has to land is on a crush ring
  time: number; // s into the flight
  best?: number; // the fastest landing to beat, s
  mass: number; // kg
  gauge?: string; // what the fuel gauge shows, if not the lander's fuel
  waiting?: boolean; // whether the clock has yet to start
  burns?: number; // times the engine has been lit
  prompt?: string; // what there is to drop, and whether it can be yet
  dropAt?: number; // the speed to get under before something can be dropped, m/s
  // the forecast's meeting with the ground: s from now, m/s then, and where that is from the pad
  impact?: { time: number; speed: number; where: string };
}

// text with a dark edge, so that it reads over any sky. a canvas's shadow blur does the same at many times the cost
export function label(ctx: Ctx, text: string, x: number, y: number): void {
  ctx.save();
  ctx.strokeStyle = "rgba(2,6,23,0.75)";
  ctx.lineWidth = 3;
  ctx.lineJoin = "round";
  ctx.strokeText(text, x, y);
  ctx.restore();
  ctx.fillText(text, x, y);
}

// a screen too small for the instruments to stand where they do on a desktop
export const small = (w: number, h: number): boolean => w < 640 || h < 520;

// whether it is flown by the buttons for thumbs, which stand in its bottom corners
export const touchScreen = (): boolean => !!globalThis.window?.matchMedia?.("(pointer: coarse)").matches;

// how far down a small screen's prompt is: near the bottom, and over the buttons for thumbs where those fill its width
export const promptLine = (w: number, h: number): number => h - (touchScreen() && h > w ? 164 : 82);

// where the upright tapes stand: how far to each side of the middle, how long they are, and how far down their centers
// are. a small screen has them at its edges and higher up, clear of the lander and the thumbs
export function tapes(w: number, h: number): { side: number; length: number; middle: number } {
  if (!small(w, h)) return { side: Math.min(w * 0.36, 330), length: Math.min(h * 0.45, 300), middle: h * 0.48 };
  const length = Math.min(h * 0.36, 220);
  // on a tall screen they start below the map, on a wide one below the top bar
  return { side: w / 2 - 40, length, middle: (h > w ? 180 : 74) + length / 2 };
}

interface Tape {
  label: string;
  value: number;
  step: number; // between numbered marks
  unit: number; // pixels per unit of the value
  across?: boolean; // runs left to right, else bottom to top
  limit?: [number, number]; // the values that would pass a landing
  least?: number;
}

const clamp = (value: number, most: number): number => Math.max(-most, Math.min(most, value));

// to a tenth while that says something
const figure = (value: number): string => (Math.abs(value) < 100 ? value.toFixed(1) : Math.round(value).toLocaleString("en-US"));

// the next of 1, 2, or 5 times a power of 10
function rounded(size: number): number {
  const power = 10 ** Math.floor(Math.log10(size));
  return power * [1, 2, 5, 10].find((times) => times * power >= size)!;
}

// centered on (x, y), `length` long. the value stands still in a box and the marks move past it
function tape(ctx: Ctx, x: number, y: number, length: number, t: Tape): void {
  const { value, across, limit, least = -Infinity } = t;
  // marks count by more as the value grows, and stay as far apart, or farther where long numbers lie side by side
  const step = rounded(Math.max(t.step, Math.abs(value) / 10));
  const unit = (across && Math.abs(value) >= 100 ? 56 : t.step * t.unit) / step;
  const [w, h] = across ? [length, 34] : [64, length];
  const at = (v: number): [number, number] => (across ? [x + (v - value) * unit, y] : [x, y - (v - value) * unit]);
  const good = token("success");
  const color = !limit || (value >= limit[0] && value <= limit[1]) ? good : token("danger");

  ctx.save();
  ctx.fillStyle = "rgba(2,6,23,0.45)";
  ctx.fillRect(x - w / 2, y - h / 2, w, h);
  ctx.beginPath();
  ctx.rect(x - w / 2, y - h / 2, w, h);
  ctx.clip();
  if (limit) {
    const [[ax, ay], [bx, by]] = [at(limit[0]), at(limit[1])];
    ctx.fillStyle = `${good}40`;
    if (across) ctx.fillRect(ax, y - h / 2, bx - ax, h);
    else ctx.fillRect(x - w / 2, by, w, ay - by);
  }
  ctx.fillStyle = ctx.strokeStyle = good;
  const half = length / 2 / unit;
  for (let v = Math.ceil(Math.max(least, value - half) / step) * step; v <= value + half; v += step) {
    const [mx, my] = at(v);
    ctx.fillRect(across ? mx : mx + 20, across ? y + 10 : my, across ? 1 : 10, across ? 7 : 1);
    ctx.fillText(v.toLocaleString("en-US"), across ? mx : mx - 6, across ? y - 5 : my);
  }
  ctx.restore();

  ctx.fillStyle = "#020617";
  ctx.strokeStyle = color;
  ctx.lineWidth = 1.5;
  ctx.fillRect(x - 32, y - 11, 64, 22);
  ctx.strokeRect(x - 32, y - 11, 64, 22);
  ctx.fillStyle = color;
  ctx.fillText(figure(value), x, y);
  ctx.fillStyle = good;
  label(ctx, t.label, x, y - h / 2 - 11);
}

function tiltArc(ctx: Ctx, x: number, y: number, tilt: number, radius: number): void {
  // the arc is drawn twice as wide as the tilt it shows
  const angle = (degrees: number) => ((degrees * 2 - 90) * Math.PI) / 180;
  const good = token("success");
  const color = Math.abs(tilt) <= LIMITS.tilt ? good : token("danger");
  const spoke = (degrees: number, from: number, to: number) => {
    const [c, s] = [Math.cos(angle(degrees)), Math.sin(angle(degrees))];
    ctx.moveTo(x + c * from, y + radius + s * from);
    ctx.lineTo(x + c * to, y + radius + s * to);
  };
  ctx.strokeStyle = good;
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.arc(x, y + radius, radius, angle(-30), angle(30));
  for (let d = -30; d <= 30; d += 10) spoke(d, radius, radius + 7);
  ctx.stroke();
  ctx.lineWidth = 4;
  ctx.beginPath();
  ctx.arc(x, y + radius, radius, angle(-LIMITS.tilt), angle(LIMITS.tilt));
  ctx.stroke();
  ctx.strokeStyle = ctx.fillStyle = color;
  ctx.lineWidth = 3;
  ctx.beginPath();
  spoke(clamp(tilt, 30), radius - 16, radius - 3);
  ctx.stroke();
  label(ctx, `TILT ${Math.abs(tilt).toFixed(0)}°`, x, y + Math.max(22, 0.36 * radius));
}

// how far to a side a probe's flap is, on a bar centered on (x, y)
function flapBar(ctx: Ctx, x: number, y: number, flap: number, half: number): void {
  const good = token("success");
  ctx.strokeStyle = ctx.fillStyle = good;
  ctx.lineWidth = 1;
  ctx.strokeRect(x - half, y, 2 * half, 9);
  ctx.fillRect(x, y, half * flap, 9);
  ctx.fillRect(x - 1, y - 4, 2, 17);
  const way = !flap ? "CENTERED" : `${Math.round(100 * Math.abs(flap))}% ${flap < 0 ? "LEFT" : "RIGHT"}`;
  label(ctx, `FLAP ${way}`, x, y + 24);
}

// a shell seen from behind, with an arrow the way its lift points. centered on (x, y)
function bankDial(ctx: Ctx, x: number, y: number, bank: number, radius: number): void {
  const angle = (bank * Math.PI) / 180;
  const good = token("success");
  const [tipX, tipY] = [x + radius * Math.sin(angle), y - radius * Math.cos(angle)];
  ctx.strokeStyle = ctx.fillStyle = good;
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.arc(x, y, radius, 0, 2 * Math.PI);
  ctx.stroke();
  ctx.lineWidth = 3;
  ctx.beginPath();
  ctx.moveTo(x, y);
  ctx.lineTo(tipX, tipY);
  ctx.stroke();
  ctx.beginPath();
  ctx.arc(tipX, tipY, 5, 0, 2 * Math.PI);
  ctx.arc(x, y, 3, 0, 2 * Math.PI);
  ctx.fill();
  const way = bank < 60 ? "LIFT UP" : bank > 120 ? "LIFT DOWN" : "LIFT ASIDE";
  label(ctx, `BANK ${bank.toFixed(0)}° · ${way}`, x, y + radius + 14);
}

// what a map of the way ahead shows, in the game's own meters
export interface Chart {
  ground: (x: number) => number;
  liquid?: number; // the level a sea stands at
  pad: { x: number; z: number; half: number };
  craft: [x: number, z: number];
  path: [x: number, z: number][];
  impact: { x: number; z: number } | null;
  onPad: boolean; // whether the forecast comes down on the pad
}

const FARTHEST = 5000; // m off that a map still draws back to take in where the path comes down

// a side view of the whole way ahead, at the top right as the launch's orbit is: the ground, the pad, the lander, and its
// forecast. it spans the lander, the pad, and the impact, with heights stretched to be seen
export function drawMap(ctx: Ctx, w: number, h: number, name: string, chart: Chart): void {
  const { ground, liquid, pad, craft, path, impact } = chart;
  const tight = small(w, h);
  const wide = tight ? Math.min(150, w * 0.26) : Math.min(240, w * 0.3);
  // it ends above the height tape's name
  const tall = tight ? 70 : Math.max(40, Math.min(150, h * 0.48 - tapes(w, h).length / 2 - 84));
  // a small wide screen has the height tape at its edge, which the map stands inside of
  const [left, top] = [w - wide - (tight && w > h ? 84 : 12), tight ? 56 : 60];
  const along = [craft[0], pad.x, ...(impact && Math.abs(impact.x - craft[0]) < FARTHEST ? [impact.x] : [])];
  const [from, to] = [Math.min(...along), Math.max(...along)];
  const span = Math.max(200, 1.2 * (to - from));
  const start = (from + to - span) / 2;
  const kx = wide / span;
  // sampled on a fixed grid, so that peaks do not shimmer as it scrolls
  const step = 2 ** Math.ceil(Math.log2(2 / kx));
  const land: [number, number][] = [];
  for (let x = Math.floor(start / step) * step; x < start + span + step; x += step) land.push([x, ground(x)]);
  const low = Math.min(...land.map(([, z]) => z));
  const seen = path.filter(([x]) => x >= start && x <= start + span);
  const high = Math.max(craft[1], ...land.map(([, z]) => z), ...seen.map(([, z]) => z));
  // no more than three times as tall as it is wide, or flat ground would look like mountains
  const kz = Math.min((0.75 * tall) / Math.max(high - low, 1), 3 * kx);
  const at = (x: number, z: number): [number, number] => [left + (x - start) * kx, top + tall - 10 - (z - low) * kz];
  const look = LOOKS[name]!;

  ctx.save();
  ctx.beginPath();
  ctx.rect(left, top, wide, tall);
  ctx.fillStyle = "rgba(2,6,23,0.6)";
  ctx.fill();
  ctx.clip();
  if (liquid !== undefined) {
    ctx.fillStyle = (look.lake ?? METHANE)[0];
    const [, level] = at(start, liquid);
    ctx.fillRect(left, level, wide, top + tall - level);
  }
  ctx.fillStyle = look.soil[0];
  ctx.beginPath();
  ctx.moveTo(left, top + tall);
  for (const [x, z] of land) ctx.lineTo(...at(x, z));
  ctx.lineTo(left + wide, top + tall);
  ctx.fill();
  const [padX, padY] = at(pad.x, pad.z);
  const half = Math.max(4, pad.half * kx);
  ctx.fillStyle = token("success");
  ctx.fillRect(padX - half, padY - 3, 2 * half, 3);

  ctx.strokeStyle = token(chart.onPad ? "success" : "warning");
  ctx.lineWidth = 2;
  ctx.beginPath();
  spline(ctx, path.map(([x, z]) => at(x, z)));
  if (impact) {
    const [x, y] = at(impact.x, impact.z);
    for (const side of [-1, 1]) {
      ctx.moveTo(x - 4, y - 4 * side);
      ctx.lineTo(x + 4, y + 4 * side);
    }
  }
  ctx.stroke();
  ctx.fillStyle = "white";
  ctx.beginPath();
  ctx.arc(...at(...craft), 3, 0, 2 * Math.PI);
  ctx.fill();
  ctx.restore();
}

// `craft` is where the lander is on screen, which the flight path marker leads from
export function drawHud(ctx: Ctx, w: number, h: number, craft: [number, number], r: Readout): void {
  ctx.save();
  ctx.font = "12px ui-monospace, monospace";
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  const tight = small(w, h);
  const { side, length, middle } = tapes(w, h);
  const fall = r.probe ? PROBE.vertical : LIMITS.vertical;
  const shown = (speed: number): number => shownSpeed(r.world, speed);
  const height = shownHeight(r.world, r.altitude, r.rise);
  const high = height >= 10_000;
  tape(ctx, w / 2 - side, middle, length, { label: "V/S m/s", value: shown(r.vz), step: 2, unit: 12, limit: [-fall, fall] });
  tape(ctx, w / 2 + side, middle, length, {
    label: high ? "ALT km" : "ALT m", value: high ? height / 1000 : height, step: 10, unit: 3, least: 0,
  });
  tape(ctx, w / 2, h - 34, Math.min(w * 0.4, 340), {
    label: r.deck === undefined ? "DRIFT m/s" : "DRIFT ON PAD m/s", value: shown(r.vx - (r.deck ?? 0)), step: 2, unit: 14,
    across: true, limit: r.probe ? undefined : [-LIMITS.horizontal, LIMITS.horizontal],
  });
  // a small screen has the clock on top, so that nothing lies over the lander. a tall one's starts under the top bar
  const top = h > w ? 56 : 0;
  const instrument = tight ? top + 56 : 78;
  if (r.bank !== undefined) bankDial(ctx, w / 2, instrument + (tight ? 20 : 0), r.bank, tight ? 20 : 26);
  else if (r.flap !== undefined) flapBar(ctx, w / 2, instrument - (tight ? 0 : 4), r.flap, tight ? 60 : 90);
  else tiltArc(ctx, w / 2, instrument, r.tilt, tight ? 50 : 90);

  const good = token("success");
  ctx.strokeStyle = ctx.fillStyle = good;
  // the clock, under the tilt, and the time to beat under that
  ctx.save();
  ctx.font = `bold ${tight ? 22 : 30}px ui-monospace, monospace`;
  label(ctx, `${r.time.toFixed(1)} s`, w / 2, tight ? top + 22 : 146);
  ctx.font = "12px ui-monospace, monospace";
  if (r.best !== undefined) label(ctx, `BEST ${r.best.toFixed(1)} s`, w / 2, tight ? top + 42 : 168);
  if (r.waiting && !tight) label(ctx, "CLOCK STARTS WITH YOUR FIRST BURN", w / 2, r.best === undefined ? 168 : 184);
  if (r.prompt) label(ctx, r.prompt, w / 2, tight ? promptLine(w, h) : 208);
  ctx.restore();

  // the readouts under each tape, which on a small screen are flush with its edges
  ctx.save();
  if (tight) ctx.font = "11px ui-monospace, monospace";
  const under = middle + length / 2;
  const [left, right] = tight ? [8, w - 8] : [w / 2 - side, w / 2 + side];
  const rows = tight ? { gauge: 12, bar: 20, mass: 40, burns: 54, value: 29, impact: 47, where: 60 }
    : { gauge: 16, bar: 26, mass: 48, burns: 64, value: 38, impact: 62, where: 78 };
  if (tight) ctx.textAlign = "right";
  label(ctx, `MASS ${Math.round(r.mass).toLocaleString("en-US")} kg`, right, under + rows.mass);
  if (r.burns !== undefined) label(ctx, `BURNS ${r.burns}`, right, under + rows.burns);
  if (r.fuel !== undefined) {
    label(ctx, r.gauge ?? "FUEL", right, under + rows.gauge);
    const bar = tight ? right - 64 : right - 32;
    ctx.strokeRect(bar, under + rows.bar, 64, 9);
    if (r.fuel < 0.2) ctx.fillStyle = token("danger");
    ctx.fillRect(bar, under + rows.bar, 64 * r.fuel, 9);
  }

  // how fast it is going, under the vertical speed
  const speed = Math.hypot(r.vx, r.vz);
  ctx.fillStyle = good;
  if (tight) ctx.textAlign = "left";
  label(ctx, "SPEED", left, under + rows.gauge);
  ctx.save();
  ctx.font = `bold ${tight ? 18 : 24}px ui-monospace, monospace`;
  if (r.dropAt !== undefined && speed > r.dropAt) ctx.fillStyle = token("warning");
  const read = speed < 10 ? speed.toFixed(1) : Math.round(shown(speed)).toLocaleString("en-US");
  label(ctx, `${read} m/s`, left, under + rows.value);
  ctx.restore();
  if (r.impact) {
    const { time, speed: at, where } = r.impact;
    const hit = Math.round(shown(at)).toLocaleString("en-US");
    label(ctx, `IMPACT ${time.toFixed(0)} s · ${hit} m/s`, left, under + rows.impact);
    label(ctx, where, left, under + rows.where);
  }
  ctx.restore();

  // flight path marker: where the lander is headed
  if (speed > 1) {
    const [x, y] = [craft[0] + clamp(r.vx * 7, 120), craft[1] - clamp(r.vz * 7, 120)];
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.arc(x, y, 6, 0, 2 * Math.PI);
    for (const [dx, dy] of [[-1, 0], [1, 0], [0, -1]] as const) {
      ctx.moveTo(x + dx * 6, y + dy * 6);
      ctx.lineTo(x + dx * 14, y + dy * 14);
    }
    ctx.stroke();
  }
  ctx.restore();
}
