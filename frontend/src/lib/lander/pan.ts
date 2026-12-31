// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// the way from one level to another, as if flown there: what stands in the old one falls behind, the ground takes the
// shape and color of the new world's on the way, and the sky turns into its sky

import { ease } from "./arrival";

type Ctx = CanvasRenderingContext2D;

export const PAN = 1.8; // s from one level to the next
const FAR = 1.7; // screens flown from one level to the other
const DRIFT = 0.15; // m that a sky is moved along its world, for each px flown

// what lies behind a level's picture, apart so that one can be turned into another
export interface Vista {
  // `along` m to the right of where its picture has it, with what hangs in it `across` px to the right
  sky: (ctx: Ctx, along: number, across: number) => void;
  surface: (x: number) => number; // how far down the screen its ground is, px, at `x` px across its picture or beyond
  // paints its world's ground along a surface given as above, with its picture moved `shift` px to the left
  land: (ctx: Ctx, surface: (x: number) => number, shift: number) => void;
}

export interface Picture {
  vista: Vista;
  front: CanvasImageSource; // what stands in front of it, the rest clear
}

// draws `t` s of the way from `from` to `to`, to the right if `way` is 1. `sky` and `land` are clear layers the size of the
// screen, to mix on
export function drawPan(
  ctx: Ctx, sky: Ctx, land: Ctx, w: number, h: number, from: Picture, to: Picture, way: 1 | -1, t: number,
): void {
  const far = FAR * w;
  const gone = far * ease(t / PAN);
  // what hangs in each sky goes by with its level, or the two would show one over the other
  from.vista.sky(ctx, way * gone * DRIFT, -way * gone);
  sky.clearRect(0, 0, w, h);
  to.vista.sky(sky, -way * (far - gone) * DRIFT, way * (far - gone));
  ctx.globalAlpha = ease(gone / far);
  ctx.drawImage(sky.canvas, 0, 0, w, h);
  ctx.globalAlpha = 1;

  // across the old picture and on, one ground shaped like the old and then like the new
  const share = (u: number): number => ease((way > 0 ? u - w : -u) / (far - w));
  const surface = (u: number): number => {
    const turned = share(u);
    return (1 - turned) * from.vista.surface(u) + turned * to.vista.surface(u - way * far);
  };
  // where on the screen the colors start to turn, and where they are done
  const start = way > 0 ? w - gone : gone;
  const end = start + way * (far - w);
  ctx.save();
  ctx.beginPath();
  if (way > 0) ctx.rect(0, 0, Math.max(0, end), h);
  else ctx.rect(end, 0, Math.max(0, w - end), h);
  ctx.clip();
  from.vista.land(ctx, surface, way * gone);
  ctx.restore();

  land.clearRect(0, 0, w, h);
  to.vista.land(land, (x) => surface(x + way * far), -way * (far - gone));
  const mask = land.createLinearGradient(start, 0, end, 0);
  mask.addColorStop(0, "rgba(0,0,0,0)");
  mask.addColorStop(1, "black");
  land.globalCompositeOperation = "destination-in";
  land.fillStyle = mask;
  land.fillRect(0, 0, w, h);
  land.globalCompositeOperation = "source-over";
  ctx.drawImage(land.canvas, 0, 0, w, h);

  ctx.drawImage(from.front, -way * gone, 0, w, h);
  ctx.drawImage(to.front, way * (far - gone), 0, w, h);
}
