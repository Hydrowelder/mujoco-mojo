// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// how each world looks: its sky and what hangs in it, the hills far off, and the ground

import type { Biome } from "./biomes";
import { SPAN } from "./model.generated";
import { random } from "./sim";
import { spline } from "./spline";
import { token } from "./token";

type Ctx = CanvasRenderingContext2D;

interface Clouds {
  color: string;
  count: number;
  size: (w: number) => number; // half the width of the smallest, for a screen `w` wide
}

// where the view is, m: `along` the world, and `up` from where it sits for a landing
export interface Eye {
  along: number;
  up: number;
}
const LEVEL: Eye = { along: 0, up: 0 };

export interface Look {
  sky: [string, string]; // top, horizon
  soil: [string, string]; // at the surface, deep down
  rim: string; // the surface's edge
  far: string;
  ball: [string, string]; // lit and shaded, for the world's button
  ridge: (u: number) => number; // the far hills' height, 0 to 1
  peaks?: (u: number) => number; // snowy mountains in place of the farthest of them, 0 to about 1
  // one great mountain beyond them, once around the world: across from -1 to 1, and up from 0 to 1
  landmark?: [across: number, up: number][];
  snow?: number; // m over the pad that snow lies above
  above(ctx: Ctx, w: number, h: number): void;
  clouds?: Clouds;
  dust?: string; // what the wind carries, on a world that has wind
  lake?: [surface: string, deep: string, glint: string, edge: string]; // its open liquid, if not Titan's methane
  detail(ctx: Ctx, x: number, y: number, r: number): void; // one thing in the ground
}

function ellipse(ctx: Ctx, color: string, x: number, y: number, rx: number, ry = rx): void {
  ctx.fillStyle = color;
  ctx.beginPath();
  ctx.ellipse(x, y, rx, ry, 0, 0, 2 * Math.PI);
  ctx.fill();
}

function shape(ctx: Ctx, color: string, points: [number, number][]): void {
  ctx.strokeStyle = color;
  ctx.beginPath();
  points.forEach(([x, y]) => ctx.lineTo(x, y));
  ctx.stroke();
}

// a sphere lit from the upper left, with `face` painted on it
export function planet(ctx: Ctx, x: number, y: number, r: number, [lit, shade]: [string, string], face?: () => void): void {
  const light = ctx.createRadialGradient(x - r / 3, y - r / 3, r / 8, x, y, r);
  light.addColorStop(0, lit);
  light.addColorStop(1, shade);
  ctx.save();
  ctx.fillStyle = light;
  ctx.beginPath();
  ctx.arc(x, y, r, 0, 2 * Math.PI);
  ctx.fill();
  ctx.clip();
  face?.();
  ctx.restore();
}

// `value` brought into 0 to `length`, coming in one end as it leaves the other
const wrap = (value: number, length: number): number => ((value % length) + length) % length;

// `along` and `down` are how far they have shifted across the screen, px
function drawClouds(ctx: Ctx, w: number, h: number, { color, count, size }: Clouds, along: number, down: number): void {
  const at = random("clouds");
  const half = size(w);
  for (let i = 0; i < count; i++) {
    const x = wrap(at() * w + along + 2 * half, w + 4 * half) - 2 * half;
    ellipse(ctx, color, x, h * (0.1 + at() * 0.45) + down, half * (1 + at()), half * 0.22);
  }
}

const waves = (u: number): number => 0.5 + 0.3 * Math.sin(u) + 0.2 * Math.sin(u * 2.7 + 1);

// hills that do not visibly repeat: seeded heights from 0 to 1, a unit of `u` apart, joined by the curve `ease` gives
function uneven(seed: string, ease: (f: number) => number): (u: number) => number {
  const rand = random(seed);
  const knots = Array.from({ length: 256 }, rand);
  return (u) => {
    const i = Math.floor(u);
    const f = ease(u - i);
    return knots[i & 255]! * (1 - f) + knots[(i + 1) & 255]! * f;
  };
}

const domes = uneven("venus", (f) => f * f * (3 - 2 * f));
const crags = uneven("europa", (f) => f);
const alps = uneven("earth", (f) => f);

export const LOOKS: Record<string, Look> = {
  Venus: {
    sky: ["#6b4408", "#e0a035"], soil: ["#a86a25", "#3d2208"], rim: "#d9963d", far: "#8a5a1c", ball: ["#ffe0a3", "#a8691c"],
    // broad volcanoes of all heights
    ridge: (u) => 0.15 + 0.65 * domes(u * 0.35) ** 2 + 0.15 * domes(u * 1.1 + 90),
    above: (ctx, w, h) => ellipse(ctx, "rgba(255,240,190,0.35)", w * 0.75, h * 0.18, 50),
    clouds: { color: "rgba(255,214,130,0.22)", count: 26, size: (w) => w * 0.09 },
    dust: "#ffe3a8",
    detail: (ctx, x, y, r) => shape(ctx, "#ff8a1f", [[x - r, y], [x - r / 3, y + r / 3], [x + r / 4, y - r / 5], [x + r, y + r / 4]]),
  },
  Earth: {
    sky: ["#123a6b", "#8cc4ee"], soil: ["#6b5136", "#1e150d"], rim: "#4cb05a", far: "#2f6b57", ball: ["#8fd0ff", "#1b5fa8"],
    ridge: waves,
    peaks: (u) => 0.2 + 0.8 * alps(u * 1.2) ** 2 + 0.12 * alps(u * 4 + 7),
    snow: 24,
    above: (ctx, w, h) => planet(ctx, w * 0.8, h * 0.16, 16, ["#f4f4f0", "#8c8f96"]),
    clouds: { color: "rgba(255,255,255,0.45)", count: 12, size: () => 40 },
    dust: "#ffffff",
    detail: (ctx, x, y, r) => ellipse(ctx, "#8d7a62", x, y, r / 3, r / 4),
  },
  Moon: {
    sky: ["#000000", "#0d1018"], soil: ["#9aa0a8", "#33363d"], rim: "#c3c8cf", far: "#3d414a", ball: ["#e8e9ec", "#6b6f77"],
    ridge: (u) => 0.6 * waves(u * 1.3),
    above: (ctx, w, h) => {
      const [x, y] = [w * 0.78, h * 0.2];
      planet(ctx, x, y, 38, ["#6fb6ff", "#0c3b78"], () => {
        ellipse(ctx, "#4f9a5b", x - 12, y - 6, 14, 20);
        ellipse(ctx, "#4f9a5b", x + 18, y + 14, 12, 9);
        ellipse(ctx, "rgba(255,255,255,0.7)", x + 4, y - 22, 26, 6);
        ellipse(ctx, "rgba(255,255,255,0.6)", x - 4, y + 24, 30, 5);
      });
    },
    detail: (ctx, x, y, r) => {
      ellipse(ctx, "#c3c8cf", x, y + r / 6, r, r / 2.5);
      ellipse(ctx, "#5c6068", x, y, r * 0.9, r / 3);
    },
  },
  Mars: {
    sky: ["#5a2a1a", "#d98a5f"], soil: ["#b4532e", "#4a1e10"], rim: "#e0764a", far: "#8a3d24", ball: ["#ff9b6a", "#8f2f14"],
    ridge: (u) => 0.08 + 0.3 * domes(u * 0.9 + 30),
    // Olympus Mons: a broad shield with a cliff about its foot and a caldera at its top
    landmark: [
      [-1, 0], [-0.93, 0.2], [-0.66, 0.46], [-0.36, 0.76], [-0.14, 0.97], [-0.07, 1], [-0.03, 0.93], [0.05, 0.93], [0.09, 0.99],
      [0.16, 0.96], [0.38, 0.75], [0.68, 0.45], [0.94, 0.18], [1, 0],
    ],
    above: (ctx, w, h) => {
      ellipse(ctx, "#fff1dc", w * 0.2, h * 0.18, 12);
      ellipse(ctx, "#b59c8c", w * 0.68, h * 0.14, 9, 6);
      ellipse(ctx, "#a58d80", w * 0.82, h * 0.27, 5, 4);
    },
    dust: "#ffc59a",
    detail: (ctx, x, y, r) => {
      ellipse(ctx, "#6e2a15", x, y, r / 2, r / 3);
      shape(ctx, "rgba(255,170,120,0.25)", [[x - 3 * r, y + r], [x + 3 * r, y + r]]);
    },
  },
  Europa: {
    sky: ["#01040a", "#0c1826"], soil: ["#d5e8f0", "#3f657c"], rim: "#ffffff", far: "#54798f", ball: ["#f2f8fb", "#8aa6b8"],
    lake: ["#1f5f86", "#04182b", "rgba(190,235,255,0.35)", "#9fd4ee"],
    ridge: (u) => 0.1 + 0.7 * crags(u * 1.3) ** 3 + 0.2 * crags(u * 3.1 + 40),
    above: (ctx, w, h) => {
      const [x, y, r] = [w * 0.72, h * 0.16, h * 0.2];
      planet(ctx, x, y, r, ["#f0d9b5", "#6b4a32"], () => {
        ctx.fillStyle = "rgba(150,85,45,0.5)";
        for (const [at, thick] of [[-0.6, 0.14], [-0.25, 0.2], [0.2, 0.16], [0.55, 0.1]] as const) {
          ctx.fillRect(x - r, y + at * r, 2 * r, thick * r);
        }
        ellipse(ctx, "#b4553a", x + r * 0.3, y + r * 0.36, r * 0.2, r * 0.11);
      });
    },
    detail: (ctx, x, y, r) => shape(ctx, "#96624a", [[x - 4 * r, y - r], [x - r, y + r / 2], [x + 2 * r, y], [x + 5 * r, y + r]]),
  },
  Titan: {
    sky: ["#4a3410", "#c98f35"], soil: ["#7a5a26", "#2e2008"], rim: "#b38a3e", far: "#8f6a28", ball: ["#f2c568", "#8a5b16"],
    ridge: (u) => 0.6 * waves(u * 0.8),
    dust: "#ffe0a0",
    clouds: { color: "rgba(230,170,80,0.18)", count: 14, size: (w) => w * 0.1 },
    above: (ctx, w, h) => {
      // Saturn and its rings, faint through the haze
      const [x, y] = [w * 0.24, h * 0.2];
      ctx.globalAlpha = 0.45;
      planet(ctx, x, y, 40, ["#fbe8ae", "#a9822f"]);
      ctx.strokeStyle = "#fbe8ae";
      ctx.lineWidth = 7;
      ctx.beginPath();
      ctx.ellipse(x, y, 76, 15, -0.3, -0.25, Math.PI + 0.25);
      ctx.stroke();
      ctx.globalAlpha = 1;
    },
    detail: (ctx, x, y, r) => ellipse(ctx, "#a8864a", x, y, r / 2, r / 2.6),
  },
};

const stars = random("stars");
const STARS = Array.from({ length: 140 }, () => [stars(), stars(), stars()] as const);

export function drawStars(ctx: Ctx, w: number, h: number, along = 0, down = 0): void {
  ctx.fillStyle = "white";
  for (const [x, y, r] of STARS) ctx.fillRect(wrap(x * w + along, w), wrap(y * h + down, h), 0.5 + r * 2, 0.5 + r * 2);
}

const motes = random("motes");
// where each starts, as shares of the screen, and how fast it is for one
const MOTES = Array.from({ length: 160 }, () => [motes(), motes(), 0.6 + motes() * 0.8] as const);

// square pixels carried by the wind, `wind` m/s: the harder it blows, the more there are, the faster they go, and the longer their rows. the faster of them are nearer, so larger and shifted more by the view
export function drawWind(ctx: Ctx, name: string, w: number, h: number, wind: number, blown: number, eye: Eye): void {
  const speed = Math.abs(wind);
  const count = Math.min(MOTES.length, speed * 7);
  const row = Math.min(5, 1 + speed / 4);
  ctx.fillStyle = LOOKS[name]!.dust ?? "white";
  for (let i = 0; i < count; i++) {
    const [at, down, fast] = MOTES[i]!;
    const x = Math.round(wrap(at * w + (blown * 28 - eye.along * 6) * fast, w + 40) - 40);
    const y = Math.round(wrap(down * h + eye.up * 6 * fast, h));
    const size = Math.round(fast * 2.5);
    // the last mote, and the last pixel of each, fade in, so a gust does not make them pop
    const strength = Math.min(1, count - i) * Math.min(0.75, 0.3 + speed * 0.03);
    for (let j = 0; j < row; j++) {
      ctx.globalAlpha = strength * Math.min(1, row - j);
      ctx.fillRect(x + j * (size + 4), y, size, size);
    }
  }
  ctx.globalAlpha = 1;
}

// the sky, what is in it, and two ranges of hills. each layer shifts with the view by less the farther off it is. `horizon` is where the ground is on the screen and `settled` where it is for a landing, `blown` how far the air has traveled, m
export function drawSky(
  ctx: Ctx, name: string, w: number, h: number, horizon: number, eye = LEVEL, blown = 0, settled = horizon,
  hung: number | false = 0, // px to the right that what hangs in the sky is drawn, or false to leave it out
): void {
  const look = LOOKS[name]!;
  const fade = ctx.createLinearGradient(0, 0, 0, h);
  fade.addColorStop(0, look.sky[0]);
  fade.addColorStop(1, look.sky[1]);
  ctx.fillStyle = fade;
  ctx.fillRect(0, 0, w, h);
  if (name === "Moon" || name === "Europa") drawStars(ctx, w, h, -eye.along * 0.15, eye.up * 0.15);
  ctx.save();
  // the world is round, so what hangs in the sky does not slide off it as the view goes along
  ctx.translate(hung || 0, eye.up * 0.4);
  if (hung !== false) look.above(ctx, w, h);
  ctx.restore();
  if (look.clouds) drawClouds(ctx, w, h, look.clouds, blown * 5 - eye.along * 2, eye.up * 1.2);
  // `depth` is how much of the ground's movement a range shares, and `shift` moves along the ridge for a different one
  const range = (color: string, depth: number, tall: number, shift: number, ridge = look.ridge): void => {
    const base = settled + (horizon - settled) * depth;
    const slid = eye.along * depth * 4 + shift + 9000;
    ctx.fillStyle = color;
    ctx.beginPath();
    ctx.moveTo(-8, h);
    // the points keep their places in the hills as those slide by, so that a sharp peak does not change its height
    for (let x = -wrap(slid, 8); x <= w + 8; x += 8) ctx.lineTo(x, base - ridge((x + slid) / 110) * h * tall);
    ctx.lineTo(w + 8, h);
    ctx.fill();
  };
  // the farthest things are their color half faded into the sky's, drawn as two coats so that no stars show through
  const faded = (draw: (color: string) => void): void => {
    draw(look.sky[1]);
    ctx.globalAlpha = 0.5;
    draw(look.far);
    ctx.globalAlpha = 1;
  };
  const { landmark, peaks } = look;
  if (landmark) {
    // it slides with the far range, and comes around once as the world does
    const [half, base] = [Math.min(560, w * 0.45), settled + (horizon - settled) * 0.4];
    const mid = wrap(w * 0.65 - eye.along * 1.6 + half, Math.max(2 * SPAN * 1.6, w + 2 * half)) - half;
    faded((color) => {
      ctx.fillStyle = color;
      ctx.beginPath();
      spline(ctx, landmark.map(([across, up]) => [mid + across * half, base - up * h * 0.3]));
      ctx.lineTo(mid + half, h);
      ctx.lineTo(mid - half, h);
      ctx.fill();
    });
  }
  faded((color) => range(color, 0.4, 0.28, 370, peaks));
  if (peaks) {
    // snow on what stands over its line, which is ragged and keeps its place in the mountains
    const line = settled + (horizon - settled) * 0.4 - 0.55 * 0.28 * h;
    const slid = eye.along * 1.6 + 370 + 9000;
    ctx.save();
    ctx.clip();
    ctx.fillStyle = "rgba(255,255,255,0.65)";
    ctx.beginPath();
    ctx.moveTo(-16, 0);
    for (let x = -wrap(slid, 32); x <= w + 16; x += 16) ctx.lineTo(x, line + (wrap(x + slid, 32) < 16 ? -5 : 7));
    ctx.lineTo(w + 16, 0);
    ctx.fill();
    ctx.restore();
  }
  range(look.far, 0.7, 0.2, 0);
}

// the black of space coming over a sky, and the world curving away below. `share` is 0 to 1 of the way up out of the air
export function drawSpace(ctx: Ctx, name: string, w: number, h: number, share: number, along: number): void {
  if (share <= 0) return;
  const look = LOOKS[name]!;
  ctx.globalAlpha = 0.92 * share;
  ctx.fillStyle = "black";
  ctx.fillRect(0, 0, w, h);
  ctx.globalAlpha = share;
  drawStars(ctx, w, h, -along * 0.1);
  const radius = w * 1.3;
  const top = h * (1.2 - 0.34 * share);
  // a band of air around its edge
  ellipse(ctx, `${look.sky[1]}66`, w / 2, top + radius, radius + h * 0.03);
  const fade = ctx.createLinearGradient(0, top, 0, h);
  fade.addColorStop(0, look.soil[0]);
  fade.addColorStop(1, look.soil[1]);
  ctx.fillStyle = fade;
  ctx.beginPath();
  ctx.arc(w / 2, top + radius, radius, 0, 2 * Math.PI);
  ctx.fill();
  ctx.globalAlpha = 1;
}

const TILE = 400; // m of ground before what is in it repeats
const scatter = random("ground");
// along, and down from the surface, in m, then size
const SCATTER = Array.from({ length: 260 }, () => [scatter() * TILE, 1 + scatter() ** 2 * 18, 0.4 + scatter()] as const);

export interface View {
  w: number;
  h: number;
  scale: number; // pixels per meter
  sx: (x: number) => number;
  sy: (z: number) => number;
}

// how tall the view is for a lander at height `z`, m: it pulls back with height
export const tallFor = (z: number, padZ: number): number => Math.min(200, 45 + Math.max(0, z - padZ) * 1.6);

// the view of a lander at (x, z) that is `tall` m high. `middle` is where it is along the world
export function viewAt(w: number, h: number, x: number, z: number, tall: number): View & { middle: number } {
  const scale = h / tall;
  return {
    w,
    h,
    scale,
    middle: x,
    sx: (along) => w / 2 + (along - x) * scale,
    sy: (up) => h / 2 - (up - z + 0.15 * tall) * scale,
  };
}

// the pad and the post at each end of it, each with a flag where there is wind: `blowing` is how hard, -1.5 to 1.5
export function drawPadMarker(
  ctx: Ctx, { scale, sx, sy }: View, pad: { x: number; z: number; half: number }, blowing?: number,
): void {
  ctx.fillStyle = token("success");
  ctx.fillRect(sx(pad.x - pad.half), sy(pad.z) - 3, 2 * pad.half * scale, 6);
  for (const side of [-1, 1]) {
    const [post, top] = [sx(pad.x + side * pad.half), sy(pad.z) - 26];
    ctx.fillRect(post - 1, top, 3, 26);
    if (blowing === undefined) continue;
    ctx.beginPath();
    ctx.moveTo(post, top);
    ctx.lineTo(post + 24 * blowing, top + 5);
    ctx.lineTo(post, top + 10);
    ctx.fill();
  }
}

// a dashed line along where the lander is headed, with a cross where it would meet the ground
export function drawForecast(ctx: Ctx, { sx, sy }: View, path: [number, number][], landed: [number, number] | undefined): void {
  ctx.save();
  ctx.strokeStyle = token("success");
  ctx.globalAlpha = 0.65;
  ctx.lineWidth = 1.5;
  ctx.setLineDash([6, 6]);
  ctx.beginPath();
  spline(ctx, path.map(([x, z]) => [sx(x), sy(z)]));
  ctx.stroke();
  if (landed) {
    const [x, y] = [sx(landed[0]), sy(landed[1])];
    ctx.setLineDash([]);
    ctx.globalAlpha = 1;
    ctx.lineWidth = 2.5;
    ctx.beginPath();
    for (const side of [-1, 1]) {
      ctx.moveTo(x - 7, y - 7 * side);
      ctx.lineTo(x + 7, y + 7 * side);
    }
    ctx.stroke();
  }
  ctx.restore();
}

// whether something in the ground at `x` could reach the screen. the widest is 8 m to a side
const shows = ({ w, scale, sx }: View, x: number): boolean => sx(x) > -8 * scale && sx(x) < w + 8 * scale;

// calls `draw` for each thing in the ground from `left` to `right`, the same things over and over along the world
function scattered(left: number, right: number, draw: (x: number, depth: number, size: number) => void): void {
  for (let lap = Math.floor(left / TILE) - 1; lap * TILE <= right; lap++) {
    for (const [at, depth, size] of SCATTER) draw(at + lap * TILE, depth, size);
  }
}

export const METHANE: NonNullable<Look["lake"]> = ["#d09a45", "#6b4616", "rgba(255,232,180,0.45)", "#ffe2a8"];

// open liquid up to `level`, which the ground drawn after it covers wherever it stands higher
function drawLake(ctx: Ctx, level: number, view: View, left: number, right: number, colors = METHANE): void {
  const { w, h, scale, sx, sy } = view;
  const [surface, deep, glint, edge] = colors;
  const top = sy(level);
  // bright where it mirrors the sky, darker with depth
  const fade = ctx.createLinearGradient(0, top, 0, top + 14 * scale);
  fade.addColorStop(0, surface);
  fade.addColorStop(1, deep);
  ctx.fillStyle = fade;
  ctx.fillRect(0, top, w, h);
  // glints lie flat on it, which tells it from ground
  ctx.fillStyle = glint;
  scattered(left, right, (x, depth, r) => {
    if (shows(view, x)) ctx.fillRect(sx(x), top + ((depth - 1) / 3) * scale, 3 * r * scale, 1.5);
  });
  ctx.fillStyle = edge;
  ctx.fillRect(0, top, w, 2);
}

const SPACING = 2; // m between the points the surface is drawn through, which is how far apart its samples are

const WASH = 25; // m over which one biome's ground turns into the next

// `height` is the ground's anywhere along the world, `level` is the height its soil is shaded from, and `country` gives
// the biome anywhere along the view
export function drawGround(
  ctx: Ctx, name: string, height: (x: number) => number, level: number, liquid: number | undefined, view: View,
  country?: (x: number) => Biome,
): void {
  const { w, h, scale, sx, sy } = view;
  const look = LOOKS[name]!;
  // only what is on the screen, from the sample before it to the one after
  const left = Math.floor(-sx(0) / scale / SPACING) * SPACING;
  const right = left + Math.ceil(w / scale / SPACING + 2) * SPACING;
  if (liquid !== undefined) drawLake(ctx, liquid, view, left, right, look.lake);
  const points: [number, number][] = [];
  for (let x = left; x <= right; x += SPACING) points.push([x, height(x)]);
  const surface = () => points.forEach(([x, z]) => ctx.lineTo(sx(x), sy(z)));
  // from a fixed height, not the tallest in sight, which would change the colors as peaks come and go
  const top = sy(level + 6);
  const fade = ctx.createLinearGradient(0, top, 0, top + 45 * scale);
  fade.addColorStop(0, look.soil[0]);
  fade.addColorStop(1, look.soil[1]);
  ctx.save();
  ctx.fillStyle = fade;
  ctx.beginPath();
  ctx.moveTo(sx(points[0]![0]), h);
  surface();
  ctx.lineTo(sx(points.at(-1)![0]), h);
  ctx.fill();
  ctx.clip();
  if (country) {
    // the stops keep their places in the world, so that a border does not shimmer
    const from = Math.floor(left / WASH) * WASH;
    const to = Math.ceil(right / WASH) * WASH;
    const wash = ctx.createLinearGradient(sx(from), 0, sx(to), 0);
    for (let x = from; x <= to; x += WASH) wash.addColorStop((x - from) / (to - from), country(x).tint);
    ctx.fillStyle = wash;
    ctx.fillRect(0, 0, w, h);
  }
  ctx.lineWidth = Math.max(1, scale * 0.15);
  scattered(left, right, (x, depth, r) => {
    if (shows(view, x)) look.detail(ctx, sx(x), sy(height(x) - depth), r * scale);
  });
  if (look.snow !== undefined) {
    ctx.fillStyle = "#eef4f8";
    ctx.beginPath();
    ctx.moveTo(sx(left), 0);
    for (let x = left; x <= right; x += 2 * SPACING) ctx.lineTo(sx(x), sy(level + look.snow + (x % (4 * SPACING) ? -1.2 : 1.2)));
    ctx.lineTo(sx(right), 0);
    ctx.fill();
  }
  ctx.restore();
  ctx.save();
  ctx.lineWidth = Math.max(1.5, scale * 0.3);
  // mitred corners would stick spikes out of sharp peaks
  ctx.lineJoin = "round";
  // a stroke for each stretch of one color
  const rim = ([x, z]: [number, number]): string =>
    look.snow !== undefined && z > level + look.snow ? "#ffffff" : (country?.(x).rim ?? look.rim);
  for (let i = 0; i < points.length - 1;) {
    const color = rim(points[i]!);
    ctx.strokeStyle = color;
    ctx.beginPath();
    ctx.lineTo(sx(points[i]![0]), sy(points[i]![1]));
    do {
      i++;
      ctx.lineTo(sx(points[i]![0]), sy(points[i]![1]));
    } while (i < points.length - 1 && rim(points[i]!) === color);
    ctx.stroke();
  }
  ctx.restore();
}
