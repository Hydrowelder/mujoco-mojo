// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// the page loader's spinner (base.html) drawn on a canvas: a faint ring with a quarter of it bright, turning once a second

import type { Box } from "../lab/nodes/inspector-plot";

// half of the loader's 48px, less half its 4px line
const RADIUS = 22;
const LINE_WIDTH = 4;
const TURN_MS = 1000;

// draws it in the middle of `box`, smaller when the box is. `now` sets how far it has turned
export function drawSpinner(
  ctx: CanvasRenderingContext2D,
  box: Box,
  ring: string,
  arc: string,
  now: number,
) {
  const radius = Math.min(RADIUS, box.width / 4, box.height / 4);
  if (radius <= 0) return;
  const x = box.x + box.width / 2;
  const y = box.y + box.height / 2;
  // the bright quarter starts at the top, as the loader's top border does
  const start = ((now % TURN_MS) / TURN_MS) * 2 * Math.PI - (3 * Math.PI) / 4;
  ctx.save();
  ctx.lineWidth = LINE_WIDTH;
  ctx.strokeStyle = ring;
  ctx.beginPath();
  ctx.arc(x, y, radius, 0, 2 * Math.PI);
  ctx.stroke();
  ctx.strokeStyle = arc;
  ctx.beginPath();
  ctx.arc(x, y, radius, start, start + Math.PI / 2);
  ctx.stroke();
  ctx.restore();
}
