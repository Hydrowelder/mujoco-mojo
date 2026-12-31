// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// @vitest-environment happy-dom
// the launch is only ever seen, so this draws every moment of it into a context that refuses what a canvas would
import { describe, expect, it, vi } from "vitest";

import { opening } from "./arrival";
import { Ascent } from "./ascent";
import { ARRIVAL, breakUp, COUNT, drawArrival, drawAscent, drawPadScene, drawRocket, FOCUS, framing, padFraming, type Stack } from "./launch";
import { course, type Mujoco } from "./sim";
import { WORLDS } from "./worlds";

vi.mock("./token", () => ({ token: () => "#123456" }));

function fakeContext() {
  const moves: [number, number][] = [];
  const bad: string[] = [];
  const paint = { addColorStop: () => {} };
  const set: Record<string, unknown> = {};
  const ctx = new Proxy(set, {
    get: (set, name: string) =>
      name in set
        ? set[name]
        : (...args: unknown[]) => {
            // collected, since an assertion for every argument is slow enough to time the test out
            if (args.some((arg) => typeof arg === "number" && !Number.isFinite(arg))) bad.push(name);
            if ((name === "arc" && (args[2] as number) < 0) || (name === "ellipse" && (args[2] as number) < 0)) bad.push("a negative radius");
            if (name === "translate") moves.push(args as [number, number]);
            return name.endsWith("Gradient") ? paint : undefined;
          },
  });
  return { ctx: ctx as unknown as CanvasRenderingContext2D, moves, bad };
}

// where on the screen the rocket and everything it has let go of are drawn
function rocketPoints(w: number, h: number, stack: Stack, lean: number): DOMPoint[] {
  const points: DOMPoint[] = [];
  let matrix = new DOMMatrix();
  const saved: DOMMatrix[] = [];
  const at = (x: number, y: number): void => void points.push(matrix.transformPoint(new DOMPoint(x, y)));
  const calls: Record<string, (...args: number[]) => unknown> = {
    save: () => saved.push(matrix),
    restore: () => (matrix = saved.pop()!),
    translate: (x, y) => (matrix = matrix.translate(x, y)),
    rotate: (angle) => (matrix = matrix.rotate((angle * 180) / Math.PI)),
    scale: (x, y) => (matrix = matrix.scale(x, y)),
    moveTo: (x, y) => at(x, y),
    lineTo: (x, y) => at(x, y),
    arc: (x, y) => at(x, y),
    fillText: (_, x, y) => at(x, y),
    fillRect: (x, y, width, height) => [0, width].forEach((dx) => [0, height].forEach((dy) => at(x + dx, y + dy))),
    bezierCurveTo: (...ends) => [0, 2, 4].forEach((i) => at(ends[i]!, ends[i + 1]!)),
    quadraticCurveTo: (...ends) => [0, 2].forEach((i) => at(ends[i]!, ends[i + 1]!)),
    createLinearGradient: () => ({ addColorStop: () => {} }),
  };
  const set: Record<string, unknown> = {};
  const ctx = new Proxy(set, {
    get: (set, name: string) => set[name] ?? calls[name] ?? (() => {}),
  }) as unknown as CanvasRenderingContext2D;
  const { x, center, middle, scale } = framing(w, h, stack, stack.first === undefined ? 0 : 1);
  ctx.save();
  ctx.translate(x, center);
  ctx.rotate(lean);
  ctx.scale(scale, scale);
  ctx.translate(0, -middle);
  drawRocket(ctx, stack, 1);
  ctx.restore();
  return points;
}

// from a phone held upright to two monitors side by side
const SCREENS: [number, number][] = [[390, 844], [1024, 768], [1600, 900], [3440, 1440], [3840, 1080]];

describe("the launch", () => {
  const moon = WORLDS.find((w) => w.name === "Moon")!;
  const day = course(moon, "2027-01-01:Moon");

  it.each(SCREENS)("starts close in on the engines of a %d by %d screen, and ends the count on the whole rocket", (w, h) => {
    const [near, far] = [padFraming(w, h, 0), padFraming(w, h, COUNT)];
    // so close that one engine is wider than the screen is tall
    expect(0.64 * near.scale).toBeGreaterThan(h);
    // the point looked at is mid screen
    expect(near.x + FOCUS[0] * near.scale).toBeCloseTo(w / 2);
    expect(near.center + (FOCUS[1] - near.middle) * near.scale).toBeCloseTo(h / 2);
    // and the count ends where the climb starts
    const climb = framing(w, h, {}, 0);
    expect(far.scale).toBeCloseTo(climb.scale);
    expect(far.center).toBeCloseTo(climb.center);
  });

  it("draws every moment of the count", () => {
    const through = fakeContext();
    for (let count = 0; count <= COUNT; count += 0.1) drawPadScene(through.ctx, 1600, 900, count, count);
    expect(through.bad).toEqual([]);
  });

  it("draws every moment of a climb that stages, and of one that falls", () => {
    const through = fakeContext();
    for (const lean of [0.3, 1.6]) {
      const ascent = new Ascent();
      for (let i = 0; i < 6000 && !ascent.over; i++) {
        if (ascent.spent) ascent.separate();
        ascent.step(0.05, ascent.pitch < lean ? 1 : 0);
        if (i % 4 === 0) drawAscent(through.ctx, 1600, 900, ascent, i * 0.05, 9000);
      }
      for (const ended of [0, 0.5, 2]) drawAscent(through.ctx, 1600, 900, ascent, 100, undefined, ended);
    }
    expect(through.bad).toEqual([]);
  });

  it("breaks what is left of a rocket into pieces as it hits the ground, and draws them", () => {
    // a picture that is solid all over, and enough of MuJoCo to hold the pieces where they are put
    const solid = { scale: () => {}, translate: () => {}, getImageData: (_x: number, _y: number, w: number, h: number) => ({ data: new Uint8ClampedArray(4 * w * h).fill(255) }) };
    const painted = new Proxy(solid, { get: (set, name: string) => (set as Record<string, unknown>)[name] ?? (() => ({ addColorStop: () => {} })), set: () => true });
    vi.spyOn(HTMLCanvasElement.prototype, "getContext").mockReturnValue(painted as unknown as CanvasRenderingContext2D);
    const data = { qpos: new Float64Array(300), qvel: new Float64Array(300), qfrc_applied: new Float64Array(300), delete: () => {} };
    const model = () => ({ opt: { gravity: [0, 0, 0], wind: [0, 0, 0], density: 0 }, hfield_data: new Float32Array(4096), delete: () => {} });
    const mujoco = { MjModel: { from_xml_string: model }, MjData: function () { return data; }, mj_step: () => {} } as unknown as Mujoco;

    const ascent = new Ascent();
    Object.assign(ascent, { stage: 1, crashed: true, impact: { vx: 900, vz: -400 } });
    const wreck = breakUp(mujoco, ascent, "launch:2027-01-01");
    // two cuts across and nine down
    expect(wreck.shards).toHaveLength(18);
    const through = fakeContext();
    for (const ended of [0, 0.5, 3]) {
      wreck.advance(0.1);
      drawAscent(through.ctx, 1600, 900, ascent, 100, undefined, ended, wreck);
    }
    expect(through.bad).toEqual([]);
    vi.restoreAllMocks();
  });

  it.each([0.5, -0.4, 1.7])("leaves the lander where its flight starts, after a climb that leaned %d", (lean) => {
    const through = fakeContext();
    for (let t = 0; t < ARRIVAL; t += 0.1) drawArrival(through.ctx, 1600, 900, t, day, lean);
    expect(through.bad).toEqual([]);
    const { ctx, moves } = fakeContext();
    drawArrival(ctx, 1600, 900, ARRIVAL, day, lean);
    const { view } = opening(1600, 900, day);
    expect(moves).toContainEqual([view.sx(day.start.x), view.sy(day.start.z)]);
  });

  it.each(SCREENS)("has sent every part off a %d by %d screen by its end", (w, h) => {
    const onScreen = (p: DOMPoint): boolean => p.x >= 0 && p.x <= w && p.y >= 0 && p.y <= h;
    // whole on the pad, which also shows that the points are where the screen is
    expect(rocketPoints(w, h, { power: 0 }, 0).every(onScreen)).toBe(true);
    for (const lean of [-0.6, 0.6, 1.5]) {
      const points = rocketPoints(w, h, { first: 99, second: 99, apart: ARRIVAL, power: 0 }, lean);
      expect(points.length).toBeGreaterThan(100);
      expect(points.every((p) => Number.isFinite(p.x + p.y))).toBe(true);
      expect(points.filter(onScreen)).toEqual([]);
    }
  });
});
