// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// each world's lander, after a NASA craft that went or is meant to go there. all fly the same model, so each is drawn over its hull and feet

import { FOOT, HALF, REST } from "./sim";
import { token } from "./token";
import { CAPSULE } from "./worlds";

type Ctx = CanvasRenderingContext2D;
type Point = [number, number];

export interface Craft {
  name: string;
  wiki: string; // its article on the English Wikipedia
  nozzles: number[]; // where each main engine is along the bottom of the hull
  mouth?: number; // how far down the nozzles end, if not at the bottom of the hull
  splay?: number; // how far out an exhaust leans for each m it runs down
  jets?: { top: Point; low: Point }; // the side thrusters on the right, mirrored for the left
  body: (ctx: Ctx, time: number, thrusting: boolean, jet: number) => void;
}

function fill(ctx: Ctx, color: string | CanvasGradient, points: Point[]): void {
  ctx.fillStyle = color;
  ctx.beginPath();
  points.forEach(([x, y]) => ctx.lineTo(x, y));
  ctx.fill();
}

// a line through the points, `wide` m thick
function line(ctx: Ctx, color: string, wide: number, points: Point[]): void {
  ctx.strokeStyle = color;
  ctx.lineWidth = wide;
  ctx.beginPath();
  points.forEach(([x, y]) => ctx.lineTo(x, y));
  ctx.stroke();
}

function box(ctx: Ctx, color: string, x: number, y: number, width: number, height: number): void {
  ctx.fillStyle = color;
  ctx.fillRect(x, y, width, height);
}

function oval(ctx: Ctx, color: string | CanvasGradient, x: number, y: number, rx: number, ry = rx, turn = 0): void {
  ctx.fillStyle = color;
  ctx.beginPath();
  ctx.ellipse(x, y, rx, ry, turn, 0, 2 * Math.PI);
  ctx.fill();
}

// an engine's bell, its mouth at the bottom of the hull
function bell(ctx: Ctx, x: number, half: number): void {
  const mouth = HALF.height;
  fill(ctx, "#64748b", [[x - half * 0.55, mouth - 0.3], [x + half * 0.55, mouth - 0.3], [x + half, mouth], [x - half, mouth]]);
}

// an exhaust from (x, y), `dx` and `dy` to its tip
export function plume(ctx: Ctx, color: string, x: number, y: number, dx: number, dy: number): void {
  const wide = Math.hypot(dx, dy) / 5;
  const [ax, ay] = dx ? [0, wide] : [wide, 0];
  fill(ctx, color, [[x - ax, y - ay], [x + dx, y + dy], [x + ax, y + ay]]);
}

// an exhaust's length as it wavers with time, the same for everyone
export const waver = (time: number): number => 0.8 + 0.4 * ((time * 37) % 1);

// the descent sphere: a metal ball banded at its middle, with vanes to spin it, plates to slow it, and an antenna on top. it
// has no legs of its own, so it stands on a crush ring as Venera's landers did
function davinci(ctx: Ctx): void {
  for (const side of [-1, 1]) {
    line(ctx, "#94a3b8", 0.14, [[side * 0.6, 0.65], [side * FOOT, REST - 0.2]]);
    line(ctx, "#64748b", 0.08, [[side * 0.95, 0.1], [side * (FOOT - 0.15), REST - 0.5]]);
  }
  oval(ctx, "#cbd5e1", 0, REST - 0.17, FOOT + 0.32, 0.17);
  oval(ctx, "#64748b", 0, REST - 0.22, FOOT - 0.15, 0.07);
  // drag plates, out past the ball
  for (const side of [-1, 1]) fill(ctx, "#64748b", [[side * 0.75, -0.45], [side * 1.45, -0.7], [side * 1.55, -0.5], [side * 0.9, -0.2]]);
  const shine = ctx.createRadialGradient(-0.35, -0.35, 0.1, 0, -0.05, 1.05);
  shine.addColorStop(0, "#f8fafc");
  shine.addColorStop(1, "#64748b");
  oval(ctx, shine, 0, -0.05, 0.95);
  box(ctx, "#475569", -1.02, -0.02, 2.04, 0.22);
  for (const x of [-0.75, -0.25, 0.25, 0.75]) fill(ctx, "#cbd5e1", [[x - 0.08, 0.2], [x + 0.08, -0.02], [x + 0.2, -0.02], [x + 0.04, 0.2]]);
  // camera window, looking down
  oval(ctx, "#1e293b", 0.25, 0.55, 0.22);
  oval(ctx, token("accent-500"), 0.25, 0.55, 0.13);
  // antenna at the crown
  line(ctx, "#94a3b8", 0.1, [[0, -0.95], [0, -1.55]]);
  box(ctx, "#e2e8f0", -0.22, -1.2, 0.44, 0.22);
  oval(ctx, "#f1f5f9", 0, -1.6, 0.14);
}

// the paddle over a probe, swung over to `flap`, -1 to 1: leaning left, it sends the air that way and the probe right
export function drawFlap(ctx: Ctx, flap: number): void {
  const [sin, cos] = [Math.sin(-flap * 0.9), Math.cos(flap * 0.9)];
  const out = (along: number, across: number): Point => [along * sin + across * cos, -1.55 - along * cos + across * sin];
  line(ctx, "#94a3b8", 0.1, [[0, -1.55], out(0.5, 0)]);
  fill(ctx, token("accent-500"), [out(0.35, -0.16), out(1.35, -0.3), out(1.35, 0.3), out(0.35, 0.16)]);
}

// the DC-XA: a white cone that took off and landed on its tail, with a flap on each side of its base
function clipper(ctx: Ctx): void {
  for (const side of [-1, 1]) {
    line(ctx, "#475569", 0.18, [[side * 0.85, 0.3], [side * FOOT, REST - 0.2]]);
    line(ctx, "#94a3b8", 0.09, [[side * 0.6, 0.85], [side * (FOOT - 0.2), REST - 0.55]]);
    fill(ctx, "#cbd5e1", [[side * FOOT - 0.3, REST], [side * FOOT, REST - 0.35], [side * FOOT + 0.3, REST]]);
    bell(ctx, side * 0.4, 0.25);
  }
  const shade = ctx.createLinearGradient(-1, 0, 1, 0);
  shade.addColorStop(0, "#cbd5e1");
  shade.addColorStop(0.35, "#ffffff");
  shade.addColorStop(1, "#64748b");
  ctx.fillStyle = shade;
  ctx.beginPath();
  ctx.moveTo(-1, 0.85);
  ctx.lineTo(-0.45, -1.7);
  ctx.quadraticCurveTo(-0.3, -2.5, 0, -2.5);
  ctx.quadraticCurveTo(0.3, -2.5, 0.45, -1.7);
  ctx.lineTo(1, 0.85);
  ctx.fill();
  // the edge between two faces, the black base, and its flaps
  line(ctx, "#94a3b8", 0.05, [[0.12, -2.4], [0.4, 0.55]]);
  fill(ctx, "#1e293b", [[-0.94, 0.55], [0.94, 0.55], [1, 0.85], [-1, 0.85]]);
  for (const side of [-1, 1]) fill(ctx, "#334155", [[side * 0.88, 0.25], [side * 1.2, 0.55], [side * 1.17, 0.85], [side * 0.99, 0.8]]);
  oval(ctx, token("accent-500"), -0.15, -0.6, 0.26);
  oval(ctx, "#1e293b", 0, -1.8, 0.1);
}

// the gold descent stage, and the cabin over it
function apollo(ctx: Ctx): void {
  const { width, height } = HALF;
  for (const side of [-1, 1]) {
    line(ctx, "#aeb6c4", 0.16, [[side * width * 0.9, 0.2], [side * FOOT, REST - 0.25]]);
    line(ctx, "#aeb6c4", 0.16, [[side * width * 0.9, height - 0.2], [side * FOOT * 0.9, REST - 0.6]]);
    fill(ctx, "#cbd5e1", [[side * FOOT - 0.35, REST], [side * FOOT, REST - 0.45], [side * FOOT + 0.35, REST]]);
  }
  // antenna
  line(ctx, "#aeb6c4", 0.16, [[0.3, -height], [0.55, -height - 0.6]]);
  bell(ctx, 0, 0.45);
  fill(ctx, "#d9a441", [[-width, 0], [width, 0], [width, height - 0.3], [-width, height - 0.3]]);
  box(ctx, "#f0c56b", -width, 0, 2 * width, 0.18);
  fill(ctx, "#dbe2ec", [[-0.75, 0], [-0.75, -0.75], [-0.4, -height], [0.4, -height], [0.75, -0.75], [0.75, 0]]);
  oval(ctx, token("accent-500"), 0, -0.55, 0.3);
  // a thruster block at each shoulder and hip
  for (const side of [-1, 1]) {
    box(ctx, "#475569", side * 0.82 - 0.12, -0.8, 0.24, 0.24);
    box(ctx, "#475569", side * width - 0.12, 0.35, 0.24, 0.24);
  }
}

// Curiosity's descent stage: a flat frame around its round tanks, with a pair of engines splayed out at each corner
export function drawCrane(ctx: Ctx): void {
  for (const side of [-1, 1]) {
    line(ctx, "#94a3b8", 0.14, [[side * 0.9, -0.55], [side * 1.55, -0.35]]);
    for (const x of [1.45, 1.75]) {
      fill(ctx, "#64748b", [[side * (x - 0.12), -0.35], [side * (x + 0.12), -0.35], [side * (x + 0.28), 0.05], [side * (x - 0.02), 0.05]]);
    }
  }
  for (const x of [-0.75, 0, 0.75]) oval(ctx, "#e2e8f0", x, -0.75, 0.42);
  fill(ctx, "#d9a441", [[-1.25, -0.6], [1.25, -0.6], [1, -0.15], [-1, -0.15]]);
  box(ctx, "#f0c56b", -1.25, -0.6, 2.5, 0.1);
  // the radar that finds the ground, and the winch
  box(ctx, "#475569", -0.3, -0.15, 0.6, 0.16);
  line(ctx, "#94a3b8", 0.08, [[0.6, -0.75], [0.9, -1.45]]);
  oval(ctx, token("accent-500"), 0, -0.38, 0.14);
}

// Curiosity: six wheels on rocking legs, a boxy deck, a mast with its camera head, and the power source behind. given
// `waving`, the time since it was set down, it stands its mast up and waves its arm
export function drawRover(ctx: Ctx, waving = 0): void {
  const axle = REST - 0.28;
  line(ctx, "#94a3b8", 0.1, [[-1.2, axle], [-0.6, 0.95], [0.05, axle]]);
  line(ctx, "#94a3b8", 0.1, [[-0.6, 0.95], [0.5, 0.85], [1.2, axle]]);
  for (const x of [-1.2, 0.05, 1.2]) {
    oval(ctx, "#475569", x, axle, 0.28);
    oval(ctx, "#94a3b8", x, axle, 0.1);
  }
  box(ctx, "#e7e5e4", -1, 0.4, 2, 0.5);
  box(ctx, "#a8a29e", -1, 0.78, 2, 0.12);
  // the power source, finned, at the back
  fill(ctx, "#334155", [[-1.45, 0.35], [-1.05, 0.55], [-1.05, 0.9], [-1.45, 0.7]]);
  box(ctx, token("accent-500"), -0.3, 0.52, 0.6, 0.14);
  // the mast stands folded along the deck's front while it is carried, and swings up about its hinge
  const up = Math.min(1, waving);
  const [cos, sin] = [Math.cos((up * Math.PI) / 2), Math.sin((up * Math.PI) / 2)];
  line(ctx, "#cbd5e1", 0.1, [[0.65, 0.4], [0.65, 0.12], [0.65 - 0.8 * cos, 0.12 - 0.8 * sin]]);
  const [headX, headY] = [0.65 - 0.95 * cos, 0.12 - 0.95 * sin];
  box(ctx, "#f1f5f9", headX - 0.2, headY - 0.11, 0.4, 0.22);
  oval(ctx, "#1e293b", headX - 0.12, headY, 0.08);
  // the arm, tucked at the front until it is raised
  const swing = 0.6 * Math.sin(waving * 9);
  const elbow: [number, number] = [1.45 + 0.1 * up, 0.75 - 0.55 * up];
  const hand: [number, number] = [
    1.2 + (elbow[0] + 0.65 * Math.sin(swing) - 1.2) * up,
    1.05 + (elbow[1] - 0.65 * Math.cos(swing) - 1.05) * up,
  ];
  line(ctx, "#cbd5e1", 0.09, [[1, 0.6], elbow, hand]);
  if (up === 1) oval(ctx, "#e2e8f0", ...hand, 0.14);
}

// the two as they fly, the rover held under the stage
function skycrane(ctx: Ctx): void {
  drawRover(ctx);
  drawCrane(ctx);
}

export const SHELL_HALF = 3.5; // m, half the width of a shell
const RIM = 0.6; // m below the middle, where the heat shield meets the backshell

// the heat shield is the sphere-cone its forces are worked out for: a round nose running into a cone
const CONE = (CAPSULE.cone * Math.PI) / 180;
const ROUND = CAPSULE.nose * SHELL_HALF; // the radius of the nose
const MEET = RIM + (SHELL_HALF - ROUND * Math.cos(CONE)) / Math.tan(CONE); // how far down the two join
export const SHIELD_NOSE = MEET + ROUND * (1 - Math.sin(CONE)); // and the nose reaches
const SHIELD: Point[] = [
  [-SHELL_HALF, RIM],
  ...Array.from({ length: 9 }, (_, i): Point => {
    const at = (Math.PI / 2 - CONE) * (i / 4 - 1);
    return [ROUND * Math.sin(at), SHIELD_NOSE - ROUND * (1 - Math.cos(at))];
  }),
  [SHELL_HALF, RIM],
];

export function drawShield(ctx: Ctx): void {
  fill(ctx, "#b4825a", SHIELD);
  line(ctx, "#6b4226", 0.14, SHIELD);
}

// the backshell over it, a frustum
export function drawBackshell(ctx: Ctx): void {
  const shade = ctx.createLinearGradient(-3.5, 0, 3.5, 0);
  shade.addColorStop(0, "#cbd5e1");
  shade.addColorStop(0.35, "#f8fafc");
  shade.addColorStop(1, "#64748b");
  fill(ctx, shade, [[-3.5, 0.6], [-1.7, -2.5], [1.7, -2.5], [3.5, 0.6]]);
  box(ctx, "#94a3b8", -3.5, 0.45, 7, 0.15);
  box(ctx, "#475569", -0.8, -2.65, 1.6, 0.2);
  oval(ctx, token("accent-500"), 0, -0.7, 0.22);
}

// a lander shut in its shell, which is all there is to see of it
export function drawShell(ctx: Ctx): void {
  drawShield(ctx);
  drawBackshell(ctx);
}

// legs that bend like a spider's, a wide flat antenna, and an arm to dig into the ice
function europa(ctx: Ctx): void {
  for (const side of [-1, 1]) {
    line(ctx, "#cbd5e1", 0.17, [[side * 0.7, 0.5], [side * 1.6, -0.15], [side * FOOT, REST - 0.2]]);
    oval(ctx, "#94a3b8", side * 1.6, -0.15, 0.16);
    oval(ctx, "#e2e8f0", side * FOOT, REST - 0.13, 0.36, 0.13);
    bell(ctx, side * 0.35, 0.22);
  }
  // camera mast
  line(ctx, "#94a3b8", 0.1, [[-0.45, 0], [-0.45, -1.35]]);
  box(ctx, "#e2e8f0", -0.75, -1.6, 0.6, 0.3);
  for (const x of [-0.68, -0.38]) box(ctx, "#1e293b", x, -1.53, 0.16, 0.16);
  // antenna
  line(ctx, "#94a3b8", 0.14, [[0.25, 0], [0.25, -0.6]]);
  oval(ctx, "#94a3b8", 0.3, -0.7, 0.85, 0.2);
  oval(ctx, "#f1f5f9", 0.3, -0.77, 0.82, 0.14);
  fill(ctx, "#e2e8f0", [[-0.75, 0], [0.75, 0], [0.9, 0.25], [0.9, 0.8], [-0.9, 0.8], [-0.9, 0.25]]);
  box(ctx, "#d9a441", -0.9, 0.35, 1.8, 0.3);
  oval(ctx, token("accent-500"), -0.4, 0.2, 0.14);
  // digging arm
  line(ctx, "#f8fafc", 0.11, [[0.5, 0.65], [1.05, 1.15], [0.8, 1.6]]);
  fill(ctx, "#475569", [[0.65, 1.55], [0.95, 1.6], [0.7, 1.85]]);
}

// a car-sized drone on skids, with two rotors, one over the other, at the end of each arm
function dragonfly(ctx: Ctx, time: number, thrusting: boolean, jet: number): void {
  const [hub, blade] = [1.9, 0.85];
  for (const side of [-1, 1]) {
    // turning is done by one side lifting harder than the other, and clockwise needs the left
    const hard = thrusting || jet === -side;
    line(ctx, "#94a3b8", 0.14, [[side * 0.8, 0.25], [side * hub, 0.05]]);
    box(ctx, "#475569", side * hub - 0.13, -0.3, 0.26, 0.7);
    for (const [y, lag] of [[-0.35, 0], [0.45, 0.25]] as const) {
      // spinning fast is a blur, and slowly is a blade seen turning
      if (hard) oval(ctx, "rgba(203,213,225,0.45)", side * hub, y, blade, 0.09);
      const reach = blade * (0.15 + 0.85 * Math.abs(Math.cos((time * (hard ? 47 : 9) + lag + side) * Math.PI)));
      line(ctx, "#e2e8f0", 0.08, [[side * hub - reach, y], [side * hub + reach, y]]);
    }
    if (!hard) continue;
    // the air it throws down
    for (const [across, phase] of [[-0.5, 0], [0, 0.4], [0.5, 0.7]] as const) {
      const fallen = (time * 5 + phase) % 1;
      const [x, y] = [side * hub + across, 0.65 + fallen];
      line(ctx, `rgba(226,232,240,${0.6 * (1 - fallen)})`, 0.07, [[x, y], [x, y + 0.4]]);
    }
  }
  for (const side of [-1, 1]) line(ctx, "#94a3b8", 0.13, [[side * 0.55, 0.8], [side * 1.05, REST - 0.15]]);
  line(ctx, "#cbd5e1", 0.22, [[-FOOT - 0.35, REST - 0.55], [-FOOT, REST - 0.11], [FOOT, REST - 0.11], [FOOT + 0.35, REST - 0.55]]);
  // power source and its fins, at the tail
  box(ctx, "#334155", -1.35, -0.05, 0.45, 0.65);
  for (const y of [0.05, 0.25, 0.45]) line(ctx, "#64748b", 0.07, [[-1.5, y], [-0.9, y]]);
  // body, blunt at the nose
  ctx.fillStyle = "#d9a441";
  ctx.beginPath();
  ctx.moveTo(-1.05, 0.05);
  ctx.quadraticCurveTo(0.2, -0.35, 0.85, -0.1);
  ctx.quadraticCurveTo(1.45, 0.3, 0.95, 0.85);
  ctx.lineTo(-0.85, 0.85);
  ctx.fill();
  box(ctx, "#f0c56b", -0.95, 0.35, 2.15, 0.14);
  oval(ctx, "#1e293b", 0.9, 0.2, 0.22);
  oval(ctx, token("accent-500"), 0.9, 0.2, 0.13);
  // the round antenna on its back
  line(ctx, "#94a3b8", 0.1, [[-0.15, -0.1], [-0.15, -0.55]]);
  oval(ctx, "#94a3b8", -0.15, -0.6, 0.6, 0.15);
  oval(ctx, "#f1f5f9", -0.15, -0.66, 0.57, 0.11);
}

export const CRAFT: Record<string, Craft> = {
  Venus: { name: "DAVINCI probe", wiki: "DAVINCI", nozzles: [], body: davinci },
  Earth: { name: "DC-XA Clipper Graham", wiki: "McDonnell_Douglas_DC-X", nozzles: [-0.4, 0.4], jets: { top: [0.45, -1.7], low: [0.93, 0.45] }, body: clipper },
  Moon: { name: "Apollo lunar module", wiki: "Apollo_Lunar_Module", nozzles: [0], jets: { top: [0.94, -0.68], low: [HALF.width + 0.12, 0.47] }, body: apollo },
  Mars: {
    name: "Curiosity and its sky crane", wiki: "Mars_Science_Laboratory", nozzles: [-1.85, -1.55, 1.55, 1.85], mouth: 0.05,
    splay: 0.45, jets: { top: [1.2, -0.75], low: [1.05, -0.2] }, body: skycrane,
  },
  Europa: { name: "Europa Lander", wiki: "Europa_Lander", nozzles: [-0.35, 0.35], jets: { top: [0.8, 0.1], low: [0.92, 0.55] }, body: europa },
  Titan: { name: "Dragonfly", wiki: "Dragonfly_(Titan_space_probe)", nozzles: [], body: dragonfly },
};

// at the origin, in meters with y down. `jet` is which way it is being turned: -1, 0, or 1
// the main engines' exhausts, which go behind whatever they belong to
export function drawExhaust(ctx: Ctx, world: string, time: number): void {
  const { nozzles, mouth = HALF.height, splay = 0 } = CRAFT[world]!;
  // two engines share the job, so each has a shorter flame
  const length = (waver(time) * 1.8) / Math.sqrt(nozzles.length || 1);
  for (const x of nozzles) {
    const out = Math.sign(x) * splay;
    plume(ctx, token("warning"), x, mouth, out * length, length);
    plume(ctx, "#fff6c2", x, mouth, (out * length) / 2, length / 2);
  }
}

// at the origin, in meters with y down. `jet` is which way it is being turned: -1, 0, or 1
export function drawLander(ctx: Ctx, world: string, thrusting: boolean, jet: number, time: number, body = CRAFT[world]!.body): void {
  const { jets } = CRAFT[world]!;
  const flicker = waver(time);
  if (thrusting) drawExhaust(ctx, world, time);
  body(ctx, time, thrusting, jet);
  if (jet && jets) {
    // turning clockwise pushes the top right and the bottom left, so the exhausts leave the other ways
    const { top, low } = jets;
    plume(ctx, "#bfefff", -jet * top[0], top[1], -jet * 0.9 * flicker, 0);
    plume(ctx, "#bfefff", jet * low[0], low[1], jet * 0.9 * flicker, 0);
  }
}
