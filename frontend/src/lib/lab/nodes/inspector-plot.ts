// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// the plot an Inspector node draws on the Lab's canvas, and the ranges and names it shares with the expanded plot

import type { InspectorData, InspectorLook } from "./inspect";

export interface Box {
  x: number;
  y: number;
  width: number;
  height: number;
}

export interface PlotPalette {
  lines: readonly string[];
  text: string;
  muted: string;
  grid: string;
  well: string;
}

export type Range = [number, number];

// the range of an axis: the data's, unless an end was typed. a log axis has only what is above zero
export function axisRange(
  values: Iterable<number | null>,
  min: number | null,
  max: number | null,
  log: boolean,
): Range {
  let lo = Infinity;
  let hi = -Infinity;
  for (const value of values) {
    if (value === null || (log && value <= 0)) continue;
    if (value < lo) lo = value;
    if (value > hi) hi = value;
  }
  if (min !== null && (!log || min > 0)) lo = min;
  if (max !== null && (!log || max > 0)) hi = max;
  if (!Number.isFinite(lo)) lo = log ? 1 : 0;
  if (!Number.isFinite(hi)) hi = log ? 10 : 1;
  if (hi > lo) return [lo, hi];
  if (log) return [lo / 10, lo * 10];
  const room = Math.abs(lo) / 10 || 1;
  return [lo - room, lo + room];
}

export function scale(range: Range, from: number, to: number, log: boolean): (value: number) => number {
  const along = log ? Math.log10 : (value: number) => value;
  const lo = along(range[0]);
  const span = along(range[1]) - lo;
  return (value) => from + ((along(value) - lo) / span) * (to - from);
}

// round values within a range, about `count` of them: 1, 2 and 5 apart, or the powers of ten on a log axis
export function ticks([lo, hi]: Range, count: number, log: boolean): number[] {
  if (log) {
    const first = Math.ceil(Math.log10(lo) - 1e-9);
    const last = Math.floor(Math.log10(hi) + 1e-9);
    // under two powers of ten in view, so they alone would not say what the axis spans
    if (last > first) {
      const skip = Math.ceil((last - first + 1) / count);
      const found: number[] = [];
      for (let power = first; power <= last; power += skip) found.push(10 ** power);
      return found;
    }
  }
  const rough = (hi - lo) / Math.max(count, 1);
  const magnitude = 10 ** Math.floor(Math.log10(rough));
  const step = magnitude * ([1, 2, 5, 10].find((m) => m * magnitude >= rough) ?? 10);
  const found: number[] = [];
  // adding zero turns a negative zero into zero
  for (let i = Math.ceil(lo / step - 1e-9); i * step <= hi + step * 1e-9; i++) found.push(i * step + 0);
  return found;
}

export function tickText(value: number): string {
  const size = Math.abs(value);
  if (size !== 0 && (size >= 1e5 || size < 1e-3)) return value.toExponential(0);
  return String(Number(value.toPrecision(4)));
}

// an axis title: what runs along it, and its unit when there is one
export function axisTitle(name: string, unit: string): string {
  if (!unit) return name;
  return name ? `${name} [${unit}]` : `[${unit}]`;
}

// the unit every line shares, or none
export function sharedUnit(data: InspectorData): string {
  const unit = data.traces[0]?.unit ?? "";
  return data.traces.every((trace) => trace.unit === unit) ? unit : "";
}

// what a line is called: with its unit only when the axis cannot say it for all of them
export function traceName(data: InspectorData, index: number): string {
  const trace = data.traces[index]!;
  return sharedUnit(data) || !trace.unit ? trace.label : `${trace.label} [${trace.unit}]`;
}

export function xName(data: InspectorData): string {
  return axisTitle(data.x_label, data.x_unit);
}

const FONT = "10px monospace";
const LINE_HEIGHT = 12;

function note(ctx: CanvasRenderingContext2D, box: Box, text: string, color: string) {
  ctx.fillStyle = color;
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillText(text, box.x + box.width / 2, box.y + box.height / 2, box.width - 8);
}

// draws what reached an Inspector into `box`. `waiting` says why there is nothing when the server has not yet
export function drawInspector(
  ctx: CanvasRenderingContext2D,
  box: Box,
  data: InspectorData | undefined,
  look: InspectorLook,
  palette: PlotPalette,
  waiting = "",
) {
  if (box.width < 60 || box.height < 40) return;
  ctx.save();
  ctx.font = FONT;
  ctx.fillStyle = palette.well;
  ctx.fillRect(box.x, box.y, box.width, box.height);
  if (!data?.traces.length) {
    note(ctx, box, data?.message || waiting, palette.muted);
    ctx.restore();
    return;
  }

  const color = (i: number) => palette.lines[i % palette.lines.length]!;
  let top = box.y + 6;
  ctx.textBaseline = "top";

  if (look.title) {
    ctx.fillStyle = palette.text;
    ctx.textAlign = "center";
    ctx.fillText(look.title, box.x + box.width / 2, top, box.width - 8);
    top += LINE_HEIGHT;
  }
  if (look.show_legend) {
    ctx.textAlign = "left";
    let x = box.x + 6;
    data.traces.forEach((_, i) => {
      const name = traceName(data, i);
      const width = ctx.measureText(name).width + 14;
      if (x > box.x + 6 && x + width > box.x + box.width) {
        x = box.x + 6;
        top += LINE_HEIGHT;
      }
      ctx.fillStyle = color(i);
      ctx.fillRect(x, top + 4, 8, 2);
      ctx.fillStyle = palette.text;
      ctx.fillText(name, x + 11, top, box.width - 18);
      x += width;
    });
    top += LINE_HEIGHT;
  }
  if (data.message) {
    ctx.textAlign = "left";
    ctx.fillStyle = palette.muted;
    ctx.fillText(data.message, box.x + 6, top, box.width - 12);
    top += LINE_HEIGHT;
  }

  const xRange = axisRange(
    // every value, since a signal plotted against another may turn back
    data.traces.flatMap((t) => t.x),
    look.x_min,
    look.x_max,
    look.log_x,
  );
  const yRange = axisRange(
    data.traces.flatMap((t) => t.y),
    look.y_min,
    look.y_max,
    look.log_y,
  );
  const yTicks = ticks(yRange, Math.max(Math.floor((box.height - (top - box.y)) / 30), 2), look.log_y);
  const margin = Math.max(...yTicks.map((v) => ctx.measureText(tickText(v)).width)) + 10;
  const left = box.x + margin;
  const right = box.x + box.width - 8;
  const unit = sharedUnit(data);
  if (unit) {
    ctx.textAlign = "left";
    ctx.fillStyle = palette.muted;
    ctx.fillText(`[${unit}]`, box.x + 4, top);
    top += LINE_HEIGHT;
  }
  const bottom = box.y + box.height - 2 * LINE_HEIGHT - 2;
  if (bottom - top < 20 || right - left < 20) {
    ctx.restore();
    return;
  }

  const toX = scale(xRange, left, right, look.log_x);
  const toY = scale(yRange, bottom, top + 4, look.log_y);
  ctx.strokeStyle = palette.grid;
  ctx.lineWidth = 1;
  ctx.fillStyle = palette.muted;
  ctx.textBaseline = "middle";
  ctx.textAlign = "right";
  for (const value of yTicks) {
    const y = toY(value);
    ctx.beginPath();
    ctx.moveTo(left, y);
    ctx.lineTo(right, y);
    ctx.stroke();
    ctx.fillText(tickText(value), left - 4, y);
  }
  ctx.textBaseline = "top";
  ctx.textAlign = "center";
  for (const value of ticks(xRange, Math.max(Math.floor((right - left) / 60), 2), look.log_x)) {
    const x = toX(value);
    ctx.beginPath();
    ctx.moveTo(x, top + 4);
    ctx.lineTo(x, bottom);
    ctx.stroke();
    ctx.fillText(tickText(value), x, bottom + 3);
  }
  ctx.fillText(xName(data), (left + right) / 2, bottom + 3 + LINE_HEIGHT);

  ctx.beginPath();
  ctx.rect(left, top, right - left, bottom - top + 2);
  ctx.clip();
  data.traces.forEach((trace, i) => {
    ctx.strokeStyle = color(i);
    ctx.fillStyle = color(i);
    ctx.lineWidth = 1.25;
    const points: ([number, number] | null)[] = trace.y.map((value, j) => {
      const x = trace.x[j]!;
      // a gap, and what a log axis cannot show
      if (value === null || (look.log_y && value <= 0) || (look.log_x && x <= 0)) return null;
      return [toX(x), toY(value)];
    });
    if (look.style !== "points") {
      ctx.beginPath();
      let drawing = false;
      for (const point of points) {
        if (point) {
          if (drawing) ctx.lineTo(...point);
          else ctx.moveTo(...point);
        }
        drawing = point !== null;
      }
      ctx.stroke();
    }
    if (look.style !== "lines") {
      for (const point of points) if (point) ctx.fillRect(point[0] - 1.25, point[1] - 1.25, 2.5, 2.5);
    }
  });
  ctx.restore();
}
