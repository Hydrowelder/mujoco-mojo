// the Saturn V launch that opens the game: it stages, leans toward where the day's Moon flight is headed, and sends its lander down there

import { drawDescent, drawEarthBehind, drawMoonAhead, drawMoonSky, ease, opening, type Pose } from "./arrival";
import { waver } from "./craft";
import { drawSky, drawStars, LOOKS } from "./scenery";
import { type Course, random } from "./sim";
import { token } from "./token";

type Ctx = CanvasRenderingContext2D;
type Point = [number, number];

const COUNT = 2.1; // s of countdown
export const IGNITION = 1.5; // s, the engines light just before the count ends
const PITCH = 3; // s, when it starts to lean
const FIRST_SEPARATION = 4.6;
const RING = 5.5;
const TOWER = 6.1;
const SECOND_SEPARATION = 7.3;
export const CUTOFF = 9.2; // s, the last engine stops and the spacecraft comes apart
const ARRIVE = 9.8; // s, the lander leaves for the surface
export const LAUNCH = 13.2; // s from the start of the countdown to the first flight

// how far it leans from upright, rad
const leanAt = (t: number): number => 1.35 * ease((t - PITCH) / (CUTOFF - PITCH));

// where it has got to every TICK, in screen heights downrange and up
const TICK = 0.02;
const PATH: Point[] = (() => {
  let [along, up] = [0, 0];
  return Array.from({ length: Math.ceil(LAUNCH / TICK) + 1 }, (_, i): Point => {
    const speed = 0.32 * Math.max(0, Math.min(i * TICK - COUNT, 3.5));
    along += speed * Math.sin(leanAt(i * TICK)) * TICK;
    up += speed * Math.cos(leanAt(i * TICK)) * TICK;
    return [along, up];
  });
})();
const whereAt = (t: number): Point => PATH[Math.round(Math.max(0, Math.min(LAUNCH, t)) / TICK)]!;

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

// the parts of the Saturn V, each in units of the first stage's half width, with 0 at its bottom

function firstStage(ctx: Ctx): void {
  for (const x of [-0.65, 0, 0.65]) bell(ctx, x, 0, 0.33, 0.9);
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
    ctx.translate(side * (0.65 + 2.5 * open * open), -18.3 + 2 * open * open);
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
    box(ctx, "#dc2626", near - reach, floor - (up + 2.5) * r, reach, r * 0.35);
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

// the game's name, which drops in as the count starts and fades on the way to the Moon
function drawTitle(ctx: Ctx, w: number, h: number, t: number): void {
  const size = Math.min(112, w * 0.14, h * 0.12);
  const y = h * 0.18 - Math.max(0, 1 - t / 0.7) ** 3 * h * 0.3;
  const x = w / 2;
  ctx.globalAlpha = 1 - ease((t - 8.4) / 1.2);
  ctx.font = `900 ${size}px "Roboto Variable", sans-serif`;
  // offset copies read as depth
  for (const [color, offset] of [["#0f172a", 0.1], [token("accent-500"), 0.05], ["#ffffff", 0]] as const) {
    ctx.fillStyle = color;
    ctx.fillText("GRAVITY", x + size * offset, y + size * offset);
  }
  ctx.globalAlpha = 1;
}

// where the rocket is on the screen: (x, center) is where `middle`, up its axis, is drawn, `scale` px to a unit of it
export function framing(w: number, h: number, t: number, heading: number) {
  const r = Math.min(h * 0.018, w * 0.03); // half its width on the pad
  // the view follows what is left of it, closing in as it gets shorter
  const [second, third] = [ease((t - FIRST_SEPARATION) / 1.4), ease((t - SECOND_SEPARATION) / 1.4)];
  const onPad = h * 0.86 - 15 * r;
  return {
    r,
    x: w / 2,
    center: onPad + (h * 0.54 - onPad) * ease(Math.max(0, t - COUNT) / 1.5),
    middle: -12.5 - 4 * second - 2 * third,
    scale: r * (1 + 0.25 * second + 0.55 * third),
    lean: heading * leanAt(t),
  };
}

// the rocket as it is `t` seconds in, about (0, 0) at the bottom of where the first stage is or was. what it lets go of
// is drawn from then on, and leaves the screen before the launch is over
export function drawRocket(ctx: Ctx, t: number): void {
  const age = (from: number): number => Math.max(0, t - from);
  // a part that, once let go, drifts off and turns about its middle
  const part = (draw: (ctx: Ctx) => void, from: number, middle: number, [dx, dy]: Point, turn: number): void => {
    const gone = age(from);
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
      flame(ctx, "rgba(147,197,253,0.6)", x, nozzle, 0.24, long * waver(t));
      flame(ctx, "#e0f2fe", x, nozzle, 0.13, long * 0.5 * waver(t));
    }
  };

  // each engine lights a moment after the stage under it lets go
  if (t > SECOND_SEPARATION + 0.3 && t < CUTOFF) hydrogen([0], -14.4, 3.5);
  part((c) => {
    // its engine is hidden in the stage below until that one goes
    if (t > SECOND_SEPARATION) bell(c, 0, -15.2, 0.35, 0.8);
    thirdStage(c);
  }, CUTOFF, -16.7, [0, 5], 0.08);
  part(mothership, CUTOFF, -21, [0.2, -5], 0.05);
  adapter(ctx, age(CUTOFF));
  if (t > FIRST_SEPARATION + 0.3 && t < SECOND_SEPARATION) hydrogen([-0.55, 0, 0.55], -8.6, 4);
  part(secondStage, SECOND_SEPARATION, -12, [0.3, 6], 0.1);
  part(interstage, RING, -8.9, [-0.2, 8], -0.1);
  part(firstStage, FIRST_SEPARATION, -4.5, [-0.4, 6], -0.12);
  // the escape tower leaves under its own rocket
  if (t > TOWER) {
    ctx.save();
    ctx.translate(4 * age(TOWER) ** 2, -9 * age(TOWER) ** 2);
    flame(ctx, token("warning"), 0, -23.5, 0.2, 2.5 * waver(t));
    ctx.restore();
  }
  part(escapeTower, TOWER, -23.5, [4, -9], 0.4);

  // the flash of the charges that cut a stage loose
  for (const [at, joint] of [[FIRST_SEPARATION, -8.4], [SECOND_SEPARATION, -15.2], [CUTOFF, -18.3]] as const) {
    const since = t - at;
    if (since >= 0 && since < 0.4) circle(ctx, `rgba(255,237,170,${0.9 * (1 - since / 0.4)})`, 0, joint, 1 + 5 * since);
  }
}

// `t` seconds into the launch. `day` is the Moon flight it ends at the start of
export function drawLaunch(ctx: Ctx, w: number, h: number, t: number, day: Course): void {
  const heading = Math.sign(day.start.vx) || 1; // the way it leans, and the lander drifts
  const flying = Math.max(0, t - COUNT);
  const burning = Math.max(0, t - IGNITION);
  const boosting = burning > 0 && t < FIRST_SEPARATION;
  const [downrange, height] = whereAt(t);
  const floor = h * 0.86 + height * h;
  const { r, x, center, middle, scale, lean } = framing(w, h, t, heading);
  const padX = x - heading * downrange * h;
  // the Moon's share of the way: none until the lander leaves for it
  const share = Math.max(0, Math.min(1, (t - ARRIVE) / (LAUNCH - ARRIVE)));
  const drift = heading * 12 * (LAUNCH - t) ** 2; // of the stars, px
  const space = Math.min(1, height / 1.4); // how far the sky has thinned

  ctx.textAlign = "center";
  if (t < ARRIVE) {
    // the hills fall away more slowly than the ground does
    drawSky(ctx, "Earth", w, h, floor, { along: (heading * downrange * h) / 4, up: 0 }, 0, h * 0.86);
    const { eye } = opening(w, h, day);
    ctx.globalAlpha = space;
    ctx.fillStyle = "black";
    ctx.fillRect(0, 0, w, h);
    drawStars(ctx, w, h, -eye.along * 0.15 + drift, eye.up * 0.15);
    ctx.globalAlpha = 1;
    ctx.fillStyle = LOOKS.Earth!.soil[0];
    ctx.fillRect(0, floor, w, h);
    // the tower stands on the side it leans away from
    ctx.save();
    ctx.translate(padX, 0);
    ctx.scale(-heading, 1);
    drawPad(ctx, 0, floor, r, Math.max(0, Math.min(1, (IGNITION + 0.6 - t) / 0.6)), t);
    ctx.restore();
  } else {
    drawMoonSky(ctx, w, h, day, share, drift);
  }
  if (t > 6) drawEarthBehind(ctx, w, h, day, heading, (t - 6) / 6);
  // fades in ahead as the last stage finishes
  const sighted = ease((t - CUTOFF + 1.5) / 1.5);
  if (sighted > 0) {
    ctx.save();
    drawMoonAhead(ctx, w, h, day, heading, share, sighted);
    ctx.restore();
  }

  // where a point of the rocket `up` its axis is on the screen
  const along = (up: number): Point => [x - (up - middle) * scale * Math.sin(lean), center + (up - middle) * scale * Math.cos(lean)];
  const [nozzleX, nozzleY] = along(0.9);

  const puff = (px: number, py: number, radius: number, alpha: number): void => {
    circle(ctx, `rgba(226,232,240,${Math.max(0, alpha)})`, px, py, radius);
  };
  // a trail, left where the first stage has been, which shows the curve it flew
  if (flying && t < FIRST_SEPARATION + 2.5) {
    for (let k = Math.floor(Math.min(t, FIRST_SEPARATION) * 16); k >= COUNT * 16; k--) {
      const ago = t - k / 16;
      if (ago > 2.5) break;
      const [then, was] = whereAt(k / 16);
      const [off, down] = [heading * (then - downrange) * h, (height - was) * h];
      // the flame covers the newest of it
      if (Math.hypot(off, down) < 7 * r) continue;
      const side = ((k * 0.618) % 1) - 0.5;
      puff(nozzleX + off + side * r * (1 + ago * 3), Math.min(floor, nozzleY + down), r * (0.7 + ago * 1.4), 0.5 * (1 - ago / 2.5) * (1 - space * 0.6));
    }
  }

  // it shakes while the first stage burns
  const shake = boosting ? (((t * 53) % 1) - 0.5) * r * 0.12 : 0;
  ctx.save();
  ctx.translate(x + shake, center);
  ctx.rotate(lean);
  ctx.scale(scale, scale);
  ctx.translate(0, -middle);
  if (boosting) {
    const power = flying ? 1 : burning / (COUNT - IGNITION) / 2;
    const long = 9 * power * waver(t);
    const glow = ctx.createRadialGradient(0, 2, 0, 0, 2, 7);
    glow.addColorStop(0, `rgba(251,191,36,${0.5 * power})`);
    glow.addColorStop(1, "rgba(251,191,36,0)");
    circle(ctx, glow, 0, 2, 7);
    for (const at of [-0.65, 0, 0.65]) flame(ctx, token("warning"), at, 0.9, 0.55, long);
    for (const at of [-0.65, 0, 0.65]) flame(ctx, "#fb923c", at, 0.9, 0.36, long * 0.7);
    for (const at of [-0.65, 0, 0.65]) flame(ctx, "#fff6c2", at, 0.9, 0.2, long * 0.4);
  }
  ctx.restore();

  // the lander rides inside the adapter until the last engine stops, then makes its own way
  const [ridingX, ridingY] = along(-19.1);
  const from: Pose = { x: ridingX, y: ridingY, turn: lean, scale: 0.3 * scale };
  const lander = (): void => drawDescent(ctx, w, h, day, heading, from, share, t);
  if (t >= CUTOFF && t < ARRIVE) lander();
  ctx.save();
  ctx.translate(x + shake, center);
  ctx.rotate(lean);
  ctx.scale(scale, scale);
  ctx.translate(0, -middle);
  drawRocket(ctx, t);
  ctx.restore();
  if (t >= ARRIVE) lander();

  // clouds of smoke roll out along the ground
  const smoke = random("smoke");
  for (let i = 0; boosting && i < 90; i++) {
    const [phase, out, lift] = [smoke(), smoke() * 2 - 1, smoke()];
    const age = (burning * 1.1 + phase) % 1;
    const radius = r * (0.7 + age * 2.8) * Math.min(1, burning);
    puff(padX + out * (3 + age * 24) * r, floor - r * (0.5 + 4 * age * lift), radius, 0.6 * (1 - age));
  }

  drawTitle(ctx, w, h, t);
  ctx.fillStyle = "white";
  ctx.font = "900 48px sans-serif";
  if (t < COUNT) ctx.fillText(String(3 - Math.floor((t / COUNT) * 3)), x, h * 0.28);
  ctx.globalAlpha = 1 - ease(t - LAUNCH + 1.5);
  ctx.font = "13px ui-monospace, monospace";
  ctx.fillText("Press any key to skip", x, h - 24);
  ctx.globalAlpha = 1;
  ctx.textAlign = "left";
}
