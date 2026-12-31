// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// the numbers a flight's instruments show: a world's real ones, made up from the game's small ones, which are still what is
// flown and judged

import { PROBE, startHeight } from "./sim";
import type { World } from "./worlds";

// what is shown as it is: every speed a landing is judged by, and the height and distance close to a pad
const TRUE_SPEED = PROBE.crash; // m/s
const TRUE_HEIGHT = 20; // m
const TRUE_DISTANCE = 100; // m
const START_DISTANCE = 1800; // m, about how far short of its pad a flight starts
const FADE = 80; // m of height over which the altimeter stops following the ground

// `value` as it is up to `knee`, and past that along the power curve that shows `from` as `to`
function stretch(value: number, knee: number, from: number, to: number): number {
  const size = Math.abs(value);
  if (size <= knee) return value;
  return Math.sign(value) * knee * (size / knee) ** (Math.log(to / knee) / Math.log(from / knee));
}

export const shownSpeed = (world: World, speed: number): number => stretch(speed, TRUE_SPEED, world.orbit, world.real.speed);

// `rise` is how far the ground below stands over the pad. high up, the height is told from the pad instead, or each hill
// going by would swing it by kilometers
export function shownHeight(world: World, altitude: number, rise = 0): number {
  const high = Math.max(0, Math.min(1, (altitude - TRUE_HEIGHT) / FADE));
  return stretch(altitude + rise * high, TRUE_HEIGHT, startHeight(world), world.real.height);
}

export const shownDistance = (world: World, distance: number): number =>
  stretch(distance, TRUE_DISTANCE, START_DISTANCE, (START_DISTANCE * world.real.speed) / world.orbit);

export function far(meters: number): string {
  const [size, unit] = Math.abs(meters) < 10_000 ? [meters, "m"] : [meters / 1000, "km"];
  return `${Math.round(size).toLocaleString("en-US")} ${unit}`;
}
