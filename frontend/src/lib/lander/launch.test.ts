// @vitest-environment happy-dom
// the launch is only ever seen, so this draws every moment of it into a context that refuses what a canvas would
import { describe, expect, it, vi } from "vitest";

import { opening } from "./arrival";
import { drawLaunch, drawRocket, framing, LAUNCH } from "./launch";
import { course } from "./sim";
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
            if (name === "arc" && (args[2] as number) < 0) bad.push("a negative radius");
            if (name === "translate") moves.push(args as [number, number]);
            return name.endsWith("Gradient") ? paint : undefined;
          },
  });
  return { ctx: ctx as unknown as CanvasRenderingContext2D, moves, bad };
}

// where on the screen the rocket and everything it has let go of are drawn
function rocketPoints(w: number, h: number, t: number, heading: number): DOMPoint[] {
  const points: DOMPoint[] = [];
  let matrix = new DOMMatrix();
  const stack: DOMMatrix[] = [];
  const at = (x: number, y: number): void => void points.push(matrix.transformPoint(new DOMPoint(x, y)));
  const calls: Record<string, (...args: number[]) => unknown> = {
    save: () => stack.push(matrix),
    restore: () => (matrix = stack.pop()!),
    translate: (x, y) => (matrix = matrix.translate(x, y)),
    rotate: (angle) => (matrix = matrix.rotate((angle * 180) / Math.PI)),
    scale: (x, y) => (matrix = matrix.scale(x, y)),
    moveTo: (x, y) => at(x, y),
    lineTo: (x, y) => at(x, y),
    arc: (x, y) => at(x, y),
    fillText: (_, x, y) => at(x, y),
    fillRect: (x, y, width, height) => [0, width].forEach((dx) => [0, height].forEach((dy) => at(x + dx, y + dy))),
    bezierCurveTo: (...ends) => [0, 2, 4].forEach((i) => at(ends[i]!, ends[i + 1]!)),
    createLinearGradient: () => ({ addColorStop: () => {} }),
  };
  const set: Record<string, unknown> = {};
  const ctx = new Proxy(set, {
    get: (set, name: string) => set[name] ?? calls[name] ?? (() => {}),
  }) as unknown as CanvasRenderingContext2D;
  const { x, center, middle, scale, lean } = framing(w, h, t, heading);
  ctx.save();
  ctx.translate(x, center);
  ctx.rotate(lean);
  ctx.scale(scale, scale);
  ctx.translate(0, -middle);
  drawRocket(ctx, t);
  ctx.restore();
  return points;
}

describe("the launch", () => {
  const moon = WORLDS.find((w) => w.name === "Moon")!;
  // one day headed each way
  const days = Array.from({ length: 20 }, (_, i) => course(moon, `2027-01-${i + 1}:Moon`));
  const eachWay = [days.find((d) => d.start.vx > 0)!, days.find((d) => d.start.vx < 0)!];

  it.each(eachWay)("draws every moment, and leaves the lander where its flight starts", (day) => {
    const through = fakeContext();
    for (let t = 0; t < LAUNCH; t += 0.1) drawLaunch(through.ctx, 1600, 900, t, day);
    expect(through.bad).toEqual([]);
    const { ctx, moves } = fakeContext();
    drawLaunch(ctx, 1600, 900, LAUNCH, day);
    const { view } = opening(1600, 900, day);
    expect(moves).toContainEqual([view.sx(day.start.x), view.sy(day.start.z)]);
  });

  // from a phone held upright to two monitors side by side
  it.each([[390, 844], [1024, 768], [1600, 900], [3440, 1440], [3840, 1080]])("has sent every part off a %d by %d screen by its end", (w, h) => {
    const onScreen = (p: DOMPoint): boolean => p.x >= 0 && p.x <= w && p.y >= 0 && p.y <= h;
    // whole on the pad, which also shows that the points are where the screen is
    expect(rocketPoints(w, h, 0, 1).every(onScreen)).toBe(true);
    for (const heading of [-1, 1]) {
      for (const t of [LAUNCH - 0.5, LAUNCH]) {
        const points = rocketPoints(w, h, t, heading);
        expect(points.length).toBeGreaterThan(100);
        expect(points.every((p) => Number.isFinite(p.x + p.y))).toBe(true);
        expect(points.filter(onScreen)).toEqual([]);
      }
    }
  });
});
