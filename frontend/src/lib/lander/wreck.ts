// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// a crashed lander coming apart. its drawing is cut into jagged pieces, and each becomes a body of its own in a second MuJoCo model, shaped by what is drawn on it, which MuJoCo flies, tumbles, and lands on the same ground, along with a spray of small loose bits

import { ease } from "./arrival";
import { drawCrane, drawLander, drawRover, drawShell } from "./craft";
import { BIT, BIT_MASS, BITS, RELIEF, STEP, WRECK_MJCF } from "./model.generated";
import type { View } from "./scenery";
import { type Course, heightAt, random, wrapped, type MjData, type MjModel, type Mujoco } from "./sim";
import { token } from "./token";
import type { World } from "./worlds";

type Point = [number, number];

// where the cuts run, in the meters a lander is drawn in (y down), around the widest and tallest of them
const ACROSS = [-3.6, -1.3, 0, 1.3, 3.6];
const DOWN = [-2.7, -0.85, 0.45, 2.1];
const CELL = 0.1; // m, how finely a piece's outline is traced
const DEPTH = 0.2; // m from a piece's middle to each face, out of the screen
const FLASH = 0.45; // s the blast lights up
const BIT_COLORS = ["#d9a441", "#cbd5e1", "#64748b"]; // foil, skin, and frame
const MARGIN = 2.5; // m kept in view around what a wreck has reached
const MOVE = 0.6; // s the camera takes to move from the flight to the wreck
const FARTHEST = 0.4; // the least of the flight's zoom the camera pulls back to
// how far a piece and a bit can be thrown from the rest over flat ground, m, which keeps a wreck small enough to watch
const REACH = { piece: 8, bit: 12 };
const SLOW = { speed: 0.1, spin: 0.15 }; // m/s and rad/s under which a piece is lying still
const SETTLED = 1; // s all of them lie still before the simulating stops
const LONGEST = 90; // s after which it stops, whatever is still creeping

// the part of the screen a wreck has to stay in, px
export interface Room {
  left: number;
  top: number;
  right: number;
  bottom: number;
}

// whether the drawing has something at a point
export type Solid = (x: number, y: number) => boolean;

export interface Shard {
  cut: Point[]; // the part of the drawing it is
  middle: Point; // the point of the drawing its body turns about
  hull: Point[]; // the convex outline of what is drawn there, from the middle
  area: number; // how much is drawn there, in cells
}

export interface Impact {
  x: number;
  z: number;
  pitch: number;
  arrival: { vx: number; vz: number };
  mass?: number; // kg, if it is not what its world's lander starts at
  shelled?: boolean; // whether it was still inside its heat shield
  part?: Part; // which of a sky crane and its rover, once they are apart
  paint?: (ctx: Ctx) => void; // its drawing, if it is not one of its world's landers
}

// where the cuts run through a drawing, around all of it
export interface Cuts {
  across: number[];
  down: number[];
}
const LANDER: Cuts = { across: ACROSS, down: DOWN };

export type Part = "stage" | "rover";

type Ctx = CanvasRenderingContext2D;

// what breaks up: the lander, the shell it was still inside, or one of a sky crane and its rover
function paint(ctx: Ctx, world: string, shelled: boolean, time: number, part?: Part): void {
  if (shelled) return drawShell(ctx);
  if (part === "rover") return drawRover(ctx);
  drawLander(ctx, world, false, 0, time, part && drawCrane);
}

// what a drawing covers within its cuts, read off a picture of it
export function solidOf(draw: (ctx: Ctx) => void, { across, down }: Cuts = LANDER): Solid {
  const px = 20; // per meter
  const [left, top] = [across[0]!, down[0]!];
  const canvas = document.createElement("canvas");
  canvas.width = Math.ceil((across.at(-1)! - left) * px);
  canvas.height = Math.ceil((down.at(-1)! - top) * px);
  const ctx = canvas.getContext("2d")!;
  ctx.scale(px, px);
  ctx.translate(-left, -top);
  draw(ctx);
  const { data } = ctx.getImageData(0, 0, canvas.width, canvas.height);
  // the fourth byte of each pixel is how opaque it is
  return (x, y) => data[(Math.floor((y - top) * px) * canvas.width + Math.floor((x - left) * px)) * 4 + 3]! > 60;
}

export const drawnSolid = (world: string, shelled = false, part?: Part): Solid =>
  solidOf((ctx) => paint(ctx, world, shelled, 0, part));

function inside([x, y]: Point, outline: Point[]): boolean {
  let within = false;
  outline.forEach(([ax, ay], i) => {
    const [bx, by] = outline[(i + 1) % outline.length]!;
    if (ay > y !== by > y && x < ax + ((y - ay) / (by - ay)) * (bx - ax)) within = !within;
  });
  return within;
}

// the smallest convex outline around the points (Andrew's monotone chain)
function convex(points: Point[]): Point[] {
  const sorted = [...points].sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  const half = (from: Point[]): Point[] => {
    const edge: Point[] = [];
    for (const p of from) {
      while (edge.length > 1) {
        const [a, b] = [edge.at(-2)!, edge.at(-1)!];
        if ((b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]) > 0) break;
        edge.pop();
      }
      edge.push(p);
    }
    return edge.slice(0, -1);
  };
  return [...half(sorted), ...half(sorted.reverse())];
}

export function shatter(seed: string, solid: Solid, { across, down }: Cuts = LANDER): Shard[] {
  const rand = random(seed);
  const about = (most: number): number => (rand() * 2 - 1) * most;
  // the corners inside the drawing wander, so the cuts are jagged. pieces share them, so together they are the whole
  const corners = down.map((y, row) =>
    across.map((x, column): Point => {
      const within = row > 0 && row < down.length - 1 && column > 0 && column < across.length - 1;
      return within ? [x + about(0.4), y + about(0.4)] : [x, y];
    }),
  );
  const cuts = down.slice(1).flatMap((_, row) =>
    across.slice(1).map((_, column) => ({
      cut: [corners[row]![column]!, corners[row]![column + 1]!, corners[row + 1]![column + 1]!, corners[row + 1]![column]!],
      traced: [] as Point[],
    })),
  );
  for (let x = across[0]! + CELL / 2; x < across.at(-1)!; x += CELL) {
    for (let y = down[0]! + CELL / 2; y < down.at(-1)!; y += CELL) {
      if (!solid(x, y)) continue;
      // a little way about the cell's middle, so that neighbors do not start inside one another
      const near: Point[] = [[x - 0.03, y - 0.03], [x + 0.03, y - 0.03], [x + 0.03, y + 0.03], [x - 0.03, y + 0.03]];
      cuts.find(({ cut }) => inside([x, y], cut))?.traced.push(...near);
    }
  }
  return cuts.flatMap(({ cut, traced }) => {
    const area = traced.length / 4;
    // a speck would be too light for the solver to handle well
    if (area < 3) return [];
    const outline = convex(traced);
    const middle: Point = [outline.reduce((sum, p) => sum + p[0], 0) / outline.length, outline.reduce((sum, p) => sum + p[1], 0) / outline.length];
    return [{ cut, middle, hull: outline.map(([x, y]): Point => [x - middle[0], y - middle[1]]), area }];
  });
}

// the lander's mass, shared out by how much of its drawing each piece has
function shares(shards: Shard[], mass: number): number[] {
  const total = shards.reduce((sum, s) => sum + s.area, 0);
  return shards.map((s) => (mass * s.area) / total);
}

// the generated model with its single piece once for each, with its own shape and mass. the loose bits follow them
export function wreckXml(shards: Shard[], mass: number): string {
  const model = WRECK_MJCF;
  const mesh = /\n *<mesh name="piece"[^>]*\/>/.exec(model)![0];
  const body = /\n *<body name="piece"[\s\S]*?<\/body>/.exec(model)![0];
  const masses = shares(shards, mass);
  const own = (part: string, i: number): string => part.replace(/"piece(?=["_])/g, `"piece${i}`);
  // the drawing's y points down, and MuJoCo's z up
  const vertices = (hull: Point[]): string => hull.flatMap(([x, y]) => [`${x} ${-DEPTH} ${-y}`, `${x} ${DEPTH} ${-y}`]).join(" ");
  return model.replace(mesh, () => shards.map((s, i) => own(mesh, i).replace(/vertex="[^"]*"/, `vertex="${vertices(s.hull)}"`)).join(""))
    .replace(body, () => masses.map((m, i) => own(body, i).replace(/mass="[^"]*"/, `mass="${m}"`)).join(""));
}

export class Wreck {
  age = 0; // s since it broke up
  readonly x: number; // where it did, m
  readonly z: number;
  private readonly model: MjModel;
  private readonly data: MjData;
  private readonly masses: number[];
  private before: Float64Array; // the positions a step ago
  private owed = 0;
  private quiet = 0; // s every piece has lain still
  private zoom = Infinity; // the closest the camera has had to stand to hold it all, px per m
  private readonly laps: number[]; // m between where MuJoCo has each and where it is seen
  private readonly period: number; // how far around the world is, m
  readonly shelled: boolean;
  readonly part: Part | undefined;
  readonly paint: (ctx: Ctx, time: number) => void; // the drawing it is pieces of

  constructor(
    private readonly mujoco: Mujoco,
    readonly world: World,
    { ground, span, period }: Pick<Course, "ground" | "span" | "period">,
    readonly shards: Shard[],
    at: Impact,
    seed: string,
  ) {
    this.x = at.x;
    this.z = at.z;
    this.shelled = at.shelled ?? false;
    this.part = at.part;
    this.paint = at.paint ?? ((ctx, time) => paint(ctx, world.name, this.shelled, time, this.part));
    this.period = period;
    const local = wrapped(at.x, period); // where it is in the model
    const mass = at.mass ?? world.mass;
    this.masses = [...shares(shards, mass), ...Array<number>(BITS).fill(BIT_MASS)];
    this.laps = this.masses.map(() => at.x - local);
    this.model = mujoco.MjModel.from_xml_string(wreckXml(shards, mass));
    this.model.opt.gravity[2] = -world.gravity;
    this.model.opt.density = world.density;
    const heights = ground.map((h) => h / RELIEF);
    this.model.hfield_data.set([...heights, ...heights]);
    this.data = new mujoco.MjData(this.model);

    const rand = random(seed);
    // a gentle world's pieces are shoved more softly, or they would take an age to come down
    const shove = Math.sqrt(world.gravity / 4);
    const [cos, sin] = [Math.cos(at.pitch), Math.sin(at.pitch)];
    // from the drawing to the world, as the lander was turned
    const placed = ([x, y]: Point): Point => [x * cos - y * sin, -(x * sin + y * cos)];
    let buried = 0;
    const starts = shards.map(({ middle, hull }) => {
      const [dx, dz] = placed(middle);
      for (const corner of hull) {
        const [cx, cz] = placed(corner);
        buried = Math.max(buried, heightAt(ground, local + dx + cx, span) - (at.z + dz + cz));
      }
      return [dx, dz] as const;
    });
    // slowed, where need be, to what would carry it no farther than `reach`
    const held = (vx: number, vz: number, reach: number): [number, number] => {
      const share = Math.min(1, Math.sqrt(world.gravity * reach) / Math.hypot(vx, vz));
      return [vx * share, vz * share];
    };
    starts.forEach(([dx, dz], i) => {
      const out = ((1 + rand() * 2) * shove) / Math.max(0.5, Math.hypot(dx, dz));
      // all lifted together, so that none starts in the ground, which would fling it
      this.data.qpos.set([local + dx, at.z + dz + buried, at.pitch], 3 * i);
      // the speed it hit at, partly bounced back, and a shove outward
      const up = Math.max(0, -at.arrival.vz) * 0.3 + (1 + rand() * 2) * shove;
      this.data.qvel.set([...held(dx * out, up + dz * out * 0.5, REACH.piece), (rand() * 2 - 1) * 4], 3 * i);
    });
    // the bits spray up and out from the middle, faster than the pieces
    for (let i = shards.length; i < this.masses.length; i++) {
      const x = local + rand() * 2 - 1;
      const z = Math.max(heightAt(ground, x, span) + 0.2, at.z + rand() * 2 - 1);
      const [way, speed] = [rand() * Math.PI, (2 + rand() * 4) * shove];
      this.data.qpos.set([x, z, rand() * 6], 3 * i);
      this.data.qvel.set([...held(Math.cos(way) * speed, Math.sin(way) * speed, REACH.bit), (rand() * 2 - 1) * 15], 3 * i);
    }
    // sideways momentum is kept: the throws are evened out to add up to none, and all take the speed it was crossing at
    const total = this.masses.reduce((sum, m) => sum + m, 0);
    const drift = this.masses.reduce((sum, m, i) => sum + m * this.data.qvel[3 * i]!, 0) / total;
    this.masses.forEach((_, i) => (this.data.qvel[3 * i] = this.data.qvel[3 * i]! - drift + at.arrival.vx));
    this.before = this.data.qpos.slice();
  }

  // whether there is nothing left to simulate
  get resting(): boolean {
    return this.quiet >= SETTLED || this.age >= LONGEST;
  }

  // advances by `dt` in whole timesteps
  advance(dt: number): void {
    const { data, world } = this;
    this.age += dt;
    for (this.owed += dt; this.owed >= STEP && !this.resting; this.owed -= STEP) {
      this.before = data.qpos.slice();
      // MuJoCo's fluid is everywhere or nowhere, so a lake's drag and lift are applied by hand
      this.masses.forEach((mass, i) => {
        const wet = world.liquid !== undefined && data.qpos[3 * i + 1]! < world.liquid;
        const [vx, vz, spin] = [data.qvel[3 * i]!, data.qvel[3 * i + 1]!, data.qvel[3 * i + 2]!];
        data.qfrc_applied.set(wet ? [-4 * mass * vx, mass * (0.6 * world.gravity - vz), -mass * spin] : [0, 0, 0], 3 * i);
      });
      this.mujoco.mj_step(this.model, data);
      this.comeRound();
      const still = this.masses.every((_, i) => Math.hypot(data.qvel[3 * i]!, data.qvel[3 * i + 1]!) < SLOW.speed && Math.abs(data.qvel[3 * i + 2]!) < SLOW.spin);
      this.quiet = still ? this.quiet + STEP : 0;
    }
  }

  // carries what passes where the world comes round back to its other side
  private comeRound(): void {
    const { qpos } = this.data;
    this.masses.forEach((_, i) => {
      const x = qpos[3 * i]!;
      if (Math.abs(x) <= this.period / 2) return;
      const way = Math.sign(x) * this.period;
      qpos[3 * i] = x - way;
      this.before[3 * i] = this.before[3 * i]! - way;
      this.laps[i] = this.laps[i]! + way;
    });
  }

  // where a piece, or a bit after them, is drawn, partway through the last step
  pose(i: number): { x: number; z: number; angle: number } {
    const share = this.owed / STEP;
    const at = (j: number): number => this.before[j]! + (this.data.qpos[j]! - this.before[j]!) * share;
    return { x: at(3 * i) + this.laps[i]!, z: at(3 * i + 1), angle: at(3 * i + 2) };
  }

  // the view that keeps it in `room`. it moves over from `from`, the view the lander broke up in, and only ever pulls back,
  // as far as `FARTHEST`. past that, it stays with most of the pieces and lets the strays go
  view(from: View, room: Room): View & { middle: number } {
    const poses = this.masses.map((_, i) => this.pose(i));
    // what has sunk is out of sight, so is not followed down
    const lowest = this.world.liquid === undefined ? -Infinity : this.world.liquid - 1;
    const along = poses.map((p) => p.x);
    const up = poses.map((p) => Math.max(p.z, lowest));
    const [west, east] = [Math.min(...along) - MARGIN, Math.max(...along) + MARGIN];
    const [low, high] = [Math.min(...up) - MARGIN, Math.max(...up) + MARGIN];
    const fits = Math.min(from.scale, (room.right - room.left) / (east - west), (room.bottom - room.top) / (high - low));
    this.zoom = Math.min(this.zoom, Math.max(FARTHEST * from.scale, fits));

    // the middle one of the pieces, which the view is never far off
    const bulk = along.slice(0, this.shards.length).sort((a, b) => a - b)[this.shards.length >> 1]!;
    const slack = (room.right - room.left) / (4 * this.zoom);
    const center = Math.max(bulk - slack, Math.min(bulk + slack, (west + east) / 2));

    const share = ease(this.age / MOVE);
    const mix = (a: number, b: number): number => a + (b - a) * share;
    const sx = (x: number): number => mix(from.sx(x), (room.left + room.right) / 2 + (x - center) * this.zoom);
    const sy = (z: number): number => mix(from.sy(z), (room.top + room.bottom) / 2 - (z - (low + high) / 2) * this.zoom);
    const scale = mix(from.scale, this.zoom);
    return { w: from.w, h: from.h, scale, sx, sy, middle: (from.w / 2 - sx(0)) / scale };
  }

  free(): void {
    this.data.delete();
    this.model.delete();
  }
}

export function drawWreck(ctx: CanvasRenderingContext2D, view: View, wreck: Wreck, time: number): void {
  const { scale, sx, sy, w } = view;
  const { world } = wreck;
  ctx.save();
  // what has sunk is out of sight
  if (world.liquid !== undefined && wreck.z - 3 < world.liquid) {
    ctx.beginPath();
    ctx.rect(0, 0, w, sy(world.liquid));
    ctx.clip();
  }
  wreck.shards.forEach(({ cut, middle }, i) => {
    const { x, z, angle } = wreck.pose(i);
    ctx.save();
    ctx.translate(sx(x), sy(z));
    ctx.rotate(angle);
    ctx.scale(scale, scale);
    ctx.translate(-middle[0], -middle[1]);
    ctx.beginPath();
    cut.forEach(([px, py]) => ctx.lineTo(px, py));
    ctx.clip();
    wreck.paint(ctx, time);
    ctx.restore();
  });
  const side = 2 * BIT * scale;
  for (let i = 0; i < BITS; i++) {
    const { x, z, angle } = wreck.pose(wreck.shards.length + i);
    ctx.save();
    ctx.translate(sx(x), sy(z));
    ctx.rotate(angle);
    ctx.fillStyle = BIT_COLORS[i % BIT_COLORS.length]!;
    ctx.fillRect(-side / 2, -side / 2, side, side);
    ctx.restore();
  }
  const glow = 1 - wreck.age / FLASH;
  if (glow > 0) {
    for (const [color, radius] of [[token("warning"), 5], ["#fff6c2", 2.5]] as const) {
      ctx.globalAlpha = glow;
      ctx.fillStyle = color;
      ctx.beginPath();
      ctx.arc(sx(wreck.x), sy(wreck.z), radius * scale * (1 - glow * 0.6), 0, 2 * Math.PI);
      ctx.fill();
    }
  }
  ctx.restore();
}
