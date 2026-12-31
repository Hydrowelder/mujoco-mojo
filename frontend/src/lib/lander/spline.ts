// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// a smooth curve through a run of points on a canvas

type Point = [x: number, y: number];

// adds to the path a centripetal Catmull-Rom spline, which passes through every point and neither loops nor overshoots
// however unevenly they are spaced. points that end where they began are joined there as smoothly as anywhere
export function spline(ctx: Pick<CanvasRenderingContext2D, "moveTo" | "bezierCurveTo">, points: Point[]): void {
  const gap = (a: Point, b: Point): number => Math.sqrt(Math.hypot(b[0] - a[0], b[1] - a[1]));
  const first = points[0];
  if (!first) return;
  const closed = points.length > 2 && gap(first, points.at(-1)!) < 0.5;
  ctx.moveTo(...first);
  for (let i = 1; i < points.length; i++) {
    const [p1, p2] = [points[i - 1]!, points[i]!];
    const p0 = points[i - 2] ?? (closed ? points.at(-2)! : p1);
    const p3 = points[i + 1] ?? (closed ? points[1]! : p2);
    const span = gap(p1, p2);
    // the control point by the end `near`, given the other end and the point `past` it, `d` away
    const control = (near: Point, far: Point, past: Point, d: number): Point => {
      if (!d || !span) return near;
      const axis = (k: 0 | 1): number =>
        (d * d * far[k] - span * span * past[k] + (2 * d * d + 3 * d * span + span * span) * near[k]) / (3 * d * (d + span));
      return [axis(0), axis(1)];
    };
    ctx.bezierCurveTo(...control(p1, p2, p0, gap(p0, p1)), ...control(p2, p1, p3, gap(p2, p3)), ...p2);
  }
}
