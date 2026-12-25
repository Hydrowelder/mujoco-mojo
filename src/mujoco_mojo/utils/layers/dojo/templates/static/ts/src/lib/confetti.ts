// the completion celebration's confetti, moved out of monitor.ts so it can be
// tested without a canvas: how a theme shapes the burst, and what each tick
// fires. the shapes (emoji or circles and squares) and the timer stay in
// monitor.ts since they need the confetti library.

import type { HolidayTheme } from "./monitor-stats";

export interface ConfettiPlan {
  themeName: string;
  // a holiday theme with its own emoji
  isSpecial: boolean;
  isSnow: boolean;
  drops: boolean;
  // how long the celebration lasts, in ms
  duration: number;
  colors: string[];
  // how long a piece stays up, how big it is, how fast it falls
  ticks: number;
  scalar: number;
  gravity: number;
  // how often a burst is fired, in ms
  intervalMs: number;
}

// how far above the window a flake starts, and as far below it ends its crossing
const SNOW_MARGIN_PX = 100;

// how solid a flake still is once it has crossed the window
const SNOW_END_OPACITY = 1 / 3;

// the library fades a piece evenly over its ticks and moves it `gravity * 3` pixels in
// each, so a flake's ticks follow the window's height for it to fade the same on any
function snowTicks(gravity: number, viewHeight: number): number {
  const crossing = (viewHeight + 2 * SNOW_MARGIN_PX) / (gravity * 3);
  return Math.ceil(crossing / (1 - SNOW_END_OPACITY));
}

export function confettiPlan(theme: Partial<HolidayTheme>): ConfettiPlan {
  const isSpecial = !!theme.emojis;
  const isSnow = theme.isSnow ?? false;
  const drops = theme.drops ?? false;
  return {
    themeName: theme.name ?? "Standard Mojo",
    isSpecial,
    isSnow,
    drops,
    duration: 3000,
    colors: theme.colors ?? ["#06b6d4", "#3b82f6", "#22c55e"],
    ticks: isSpecial ? 200 : 100,
    scalar: isSpecial ? 5 : 1,
    gravity: isSnow ? 0.4 : isSpecial ? 0.4 : 1.2,
    // snow and drops start one piece a time, so they need to start them often
    intervalMs: isSnow || drops ? 100 : isSpecial ? 400 : 250,
  };
}

// what one tick fires, as the options that go on top of the shared defaults:
// a single drifting flake for a snow theme, otherwise three bursts from random
// places, fewer pieces as the time runs out. `rand` is Math.random, and `viewHeight`
// the window's height in CSS pixels.
export function confettiShots(
  plan: ConfettiPlan,
  timeLeft: number,
  rand: () => number,
  viewHeight = 1080,
): object[] {
  if (plan.isSnow) {
    return [
      {
        particleCount: 1,
        startVelocity: 0,
        drift: (rand() - 0.5) * 1.5,
        ticks: snowTicks(plan.gravity, viewHeight),
        // the library takes a fraction of the window's height
        origin: { x: rand(), y: -SNOW_MARGIN_PX / viewHeight },
      },
    ];
  }
  if (plan.drops) {
    return [
      {
        particleCount: 1,
        // straight down. a decay over 1 makes a piece speed up as it goes
        angle: 270,
        spread: 0,
        startVelocity: 1,
        decay: 1.03,
        gravity: 0,
        ticks: 220,
        origin: { x: rand(), y: -0.05 },
      },
    ];
  }
  const countMultiplier = plan.isSpecial ? 40 : 150;
  const particleCount = countMultiplier * (timeLeft / plan.duration);
  const shots: object[] = [];
  for (let i = 0; i < 3; i++) {
    shots.push({
      particleCount: Math.ceil(particleCount / 3),
      spread: plan.isSpecial ? 90 : 360,
      startVelocity: plan.isSpecial ? 15 : 45,
      origin: { x: rand(), y: rand() - 0.2 },
    });
  }
  return shots;
}
