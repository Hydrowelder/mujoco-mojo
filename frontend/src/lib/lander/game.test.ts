// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// @vitest-environment happy-dom
// the screen's way from the pad to a lander, driven by its keys, with a canvas that draws nothing
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { openLander } from "./game";
import { rankOf } from "./rank";
import { loadRecord } from "./record";
import { AWAY, CHUTE_SPEED, course, type Mujoco, REST } from "./sim";
import { WORLDS } from "./worlds";

vi.mock("./token", () => ({ token: () => "#123456" }));
vi.mock("canvas-confetti", () => ({ default: { create: () => Object.assign(() => null, { reset: () => {} }) } }));
// how long each frame of a climb was drawn as having been over, which is what its dropped stages fall by
const drawn = vi.hoisted(() => ({ ended: [] as number[] }));
// the worlds whose skies have been drawn
const skies = vi.hoisted(() => [] as string[]);
vi.mock("./scenery", async (original) => {
  const real = await original<typeof import("./scenery")>();
  const drawSky: typeof real.drawSky = (...args) => {
    skies.push(args[1]);
    real.drawSky(...args);
  };
  return { ...real, drawSky };
});
vi.mock("./launch", async (original) => {
  const real = await original<typeof import("./launch")>();
  const drawAscent: typeof real.drawAscent = (...args) => {
    drawn.ended.push(args[6] ?? 0);
    return real.drawAscent(...args);
  };
  return { ...real, drawAscent };
});

// a flight that stays where it is put, which `placed` can do over
const placed = vi.hoisted(() => ({ qpos: null as number[] | null, qvel: null as number[] | null, touching: null as number[] | null }));
const engine: Mujoco = {
  MjModel: {
    from_xml_string: () => ({
      hfield_data: new Float32Array(4096),
      opt: { gravity: new Float64Array(3), density: 0, wind: new Float64Array(3) },
      body_mass: new Float64Array(3),
      body_inertia: new Float64Array(9),
      body_subtreemass: new Float64Array(3),
      tendon_range: new Float64Array(4),
      delete: () => {},
    }),
  },
  MjData: class {
    qpos = new Float64Array(6);
    qvel = new Float64Array(6);
    ctrl = new Float64Array(2);
    qfrc_applied = new Float64Array(6);
    qfrc_passive = new Float64Array(3);
    sensordata = new Float64Array(6);
    delete(): void {}
  },
  mj_step: (_, data) => {
    if (placed.qpos) data.qpos.set(placed.qpos);
    if (placed.qvel) data.qvel.set(placed.qvel);
    if (placed.touching) data.sensordata.set(placed.touching);
  },
};
vi.mock("./mujoco", () => ({ loadMujoco: () => Promise.resolve(engine) }));

const paint = { addColorStop: () => {} };
const set: Record<string, unknown> = {};
const context = new Proxy(set, {
  get: (kept, name: string) => kept[name] ?? (() => (name.endsWith("Gradient") ? paint : undefined)),
});

// the number keys are read by what they type
const press = (code: string, type = "keydown"): void =>
  void window.dispatchEvent(new KeyboardEvent(type, { code, key: code.replace("Digit", "") }));
const wait = (seconds: number): void => void vi.advanceTimersByTime(seconds * 1000);
const hold = (code: string, seconds: number): void => {
  press(code);
  wait(seconds);
  press(code, "keyup");
};
const panel = (): string => {
  const shown = document.querySelector<HTMLElement>("[data-panel]")!;
  return shown.hidden ? "" : shown.textContent;
};
// each button's words, after its key
const marked = (): string[] => [...document.querySelectorAll("[data-bar] button.ring-2")]
  .map((b) => [...b.children].map((part) => part.textContent).filter(Boolean).join(" "));

describe("the screen", () => {
  beforeEach(() => {
    Object.assign(placed, { qpos: null, qvel: null, touching: null });
    localStorage.clear();
    vi.useFakeTimers({ toFake: ["requestAnimationFrame", "cancelAnimationFrame", "performance"] });
    vi.spyOn(HTMLCanvasElement.prototype, "getContext").mockReturnValue(context as unknown as CanvasRenderingContext2D);
    vi.spyOn(HTMLElement.prototype, "clientWidth", "get").mockReturnValue(1600);
    vi.spyOn(HTMLElement.prototype, "clientHeight", "get").mockReturnValue(900);
    document.body.innerHTML = `<template id="lander-controls"><button type="button" data-close>Close</button></template>`;
    openLander({ muted: () => true, toggle: () => {} });
  });

  afterEach(() => {
    document.querySelector("dialog")?.close();
    vi.useRealTimers();
    vi.restoreAllMocks();
  });

  it("opens on the pad, and launches only once the up arrow is held through the count", async () => {
    await Promise.resolve();
    expect(marked()).toEqual(["L Launch"]);
    // let go before the engines light, the count winds back
    hold("ArrowUp", 3);
    wait(3);
    hold("ArrowUp", 2.5);
    wait(8);
    expect(panel()).toBe("");
    // once they light it goes by itself, and left standing straight up it gains no sideways speed to record
    hold("ArrowUp", 3.6);
    wait(2);
    // each of the lower stages lasts about half a minute
    for (const burn of [28, 36]) {
      wait(burn);
      hold("Space", 0.1);
    }
    wait(32);
    expect(panel()).toContain("Engine cut-off");
    expect(loadRecord().launch).toBeUndefined();
    // the next climb starts afresh, though this one has been over a while
    wait(3);
    expect(drawn.ended.at(-1)).toBeGreaterThan(2);
    press("KeyL");
    hold("ArrowUp", 3.6);
    wait(2);
    expect(drawn.ended.at(-1)).toBe(0);
    // a whole climb is thousands of frames, slow beside the other tests
  }, 20_000);

  it("keeps what there is to read back while it flies to another level, and not to try one again", async () => {
    await Promise.resolve();
    const shown = (): string => document.querySelector<HTMLElement>("[data-panel]")!.style.opacity;
    // the lander's level needs its physics, which loads after the first
    press("Digit4");
    wait(3);
    skies.length = 0;
    press("Digit2");
    wait(0.2);
    expect(shown()).toBe("0");
    // the level left keeps its own world's picture
    expect(new Set(skies)).toEqual(new Set(["Mars", "Earth"]));
    wait(2.5);
    expect(shown()).toBe("");
    press("KeyR");
    wait(0.2);
    expect(shown()).toBe("");
    // and back to the launch
    press("KeyL");
    wait(0.2);
    expect(shown()).toBe("0");
    wait(2.5);
    expect(shown()).toBe("");
  });

  it("goes on from a climb to an orbit about the Moon, where the clock waits", async () => {
    await Promise.resolve();
    press("Enter");
    expect(marked()).toEqual(["3 Moon"]);
    expect(panel()).toContain("You are in orbit");
    // turning takes over, and does not start the clock
    hold("ArrowLeft", 1);
    expect(panel()).toBe("");
    expect(loadRecord().trials).toBe(1);
  });

  it("is flown by thumbs, through buttons that are gone once there is nothing to fly", async () => {
    await Promise.resolve();
    press("Digit3");
    const thumb = (hold: string, type: string): void =>
      void document.querySelector(`[data-hold="${hold}"]`)!.dispatchEvent(new Event(type, { bubbles: true }));
    thumb("left", "pointerdown");
    wait(0.5);
    thumb("left", "pointerup");
    expect(panel()).toBe("");
    expect(loadRecord().trials).toBe(1);
    expect(document.querySelector<HTMLElement>("[data-touch]")!.hidden).toBe(false);
  });

  it("goes back to the pad from a flight, and to any world from the pad", async () => {
    await Promise.resolve();
    press("Digit4");
    expect(marked()).toEqual(["4 Mars"]);
    expect(panel()).toContain("Curiosity");
    press("KeyL");
    expect(marked()).toEqual(["L Launch"]);
    expect(panel()).toBe("");
  });

  it("briefs a small screen in a few words, and leaves only the wind at its corner", async () => {
    vi.spyOn(HTMLElement.prototype, "clientWidth", "get").mockReturnValue(870);
    vi.spyOn(HTMLElement.prototype, "clientHeight", "get").mockReturnValue(400);
    await Promise.resolve();
    press("Digit4");
    wait(1);
    expect(panel()).toContain("Curiosity");
    expect(panel()).not.toContain("Daily course");
    expect(document.querySelector("[data-note]")!.textContent).toMatch(/^Wind . [\d.]+ m\/s$/);
  });

  const points = (): number => [...document.querySelectorAll("[data-point]:not(.invisible)")].length;
  const total = (): string => document.querySelector("[data-score]")!.textContent;

  // gets a rover out over the pad on Mars, holds it there for `hovering` s, sets it down, and flies the crane clear
  function deliver(hovering: number): void {
    const { pad } = course(WORLDS.find((w) => w.name === "Mars")!, `${loadRecord().date}:Mars`);
    Object.assign(placed, { qpos: null, qvel: null, touching: [0, 0, 0, 0, 0] });
    // slow enough for the chute to open, well over the pad
    placed.qpos = [pad.x, pad.z + 40, -1.5];
    placed.qvel = [CHUTE_SPEED - 10, 0, 0];
    hold("ArrowLeft", 1);
    hold("Space", 0.5);
    hold("Space", 0.5);
    // then slow enough to let the rover out
    placed.qpos = [pad.x, pad.z + REST + 5, 0];
    placed.qvel = [0, 0, 0];
    wait(0.5);
    hold("Space", 0.1);
    expect(panel()).toBe("");
    placed.qpos = [pad.x, pad.z + REST + 7, 0, pad.x, pad.z + REST, 0];
    placed.qvel = [0, 0, 0, 0, 0, 0];
    wait(hovering);
    // the rover stands on its wheels, and there is no verdict until the crane is clear of it
    placed.touching = [0, 0, 1, 1, 0];
    wait(5);
    expect(panel()).toBe("");
    placed.qpos = [pad.x + AWAY + 5, pad.z + REST + 9, 0, pad.x, pad.z + REST, 0];
    // the crane is watched off before the verdict
    wait(2.2);
  }

  it("flies Venus with no engine, from the chute to a flap and a score without fuel", async () => {
    await Promise.resolve();
    press("Digit1");
    expect(panel()).toContain("no engine");
    const { pad } = course(WORLDS.find((w) => w.name === "Venus")!, `${loadRecord().date}:Venus`);
    // falling slowly enough for the chute to open, well over the pad
    placed.qpos = [pad.x + 30, pad.z + 150, 0];
    placed.qvel = [0, -20, 0];
    hold("ArrowLeft", 1);
    hold("Space", 0.5);
    hold("Space", 0.5);
    hold("ArrowRight", 0.5);
    placed.qpos = [pad.x, pad.z + REST, 0];
    placed.qvel = [0, -8, 0];
    // the speed it arrives at is the one going into the step that touches
    wait(0.2);
    placed.touching = [0, 1, 1];
    wait(0.2);
    placed.qvel = [0, 0, 0];
    wait(5);
    expect(panel()).toContain("Succeeded");
    expect(panel()).toContain("On the pad");
    expect(panel()).toContain("Near the middle");
    expect(panel()).not.toContain("Fuel left");
    expect(document.querySelector<HTMLInputElement>("[data-line]")!.value).not.toContain("fuel");
  });

  it("flies Europa, past its geysers to a landing on the floe", async () => {
    await Promise.resolve();
    press("Digit5");
    expect(panel()).toContain("drifting floe");
    const { pad, plumes } = course(WORLDS.find((w) => w.name === "Europa")!, `${loadRecord().date}:Europa`);
    // by each geyser in turn, through a whole rhythm of it
    for (const x of [...plumes.map((p) => p.x), pad.x]) {
      placed.qpos = [x, pad.z + 20, 0, pad.x, pad.z - 1, 0.05];
      placed.qvel = [0, 0, 0, 1, 0, 0];
      hold("ArrowLeft", 0.1);
      wait(12);
    }
    // both feet down on the floe, going as it does
    placed.qpos = [pad.x, pad.z + REST, 0, pad.x, pad.z - 1, 0];
    placed.qvel = [1, 0, 0, 1, 0, 0];
    // the speed it arrives at is the one going into the step that touches
    wait(0.2);
    placed.touching = [0, 0, 0, 0, 1, 1];
    wait(5);
    expect(panel()).toContain("Succeeded");
    expect(panel()).toContain("Both feet on the pad");
  });

  it("opens the chute, cuts it, lowers the rover with Space, and adds up the score a part at a time", async () => {
    await Promise.resolve();
    press("Digit4");
    deliver(3);
    expect(panel()).toContain("Succeeded");
    expect(panel()).toContain("Both ends of the rover on the pad");
    expect(panel()).toContain("Sky crane flown clear");
    const early = points();
    wait(1);
    expect(points()).toBeGreaterThan(early);
    wait(3);
    expect(points()).toBe(6);
    expect(total()).toBe(`${loadRecord().best.Mars!.score} pts`);
    // ranked against Mars's par, once all is counted, and with the buttons for thumbs put away
    expect(document.querySelector("[data-letter]")!.textContent).toBe(rankOf(loadRecord().best.Mars!.score, 1550).letter);
    expect(panel()).toContain("% of par");
    expect(document.querySelector<HTMLElement>("[data-touch]")!.hidden).toBe(true);
    expect(panel()).not.toContain("New fastest");

    // a second landing, with less time spent over the pad
    press("KeyR");
    deliver(0);
    expect(panel()).toContain("New fastest today, by 3.0 s!");
    wait(4);
    expect(panel()).toContain("New best score!");
  });
});
