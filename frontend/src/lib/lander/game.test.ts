// @vitest-environment happy-dom
// the screen's way from the pad to a lander, driven by its keys, with a canvas that draws nothing
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { openLander } from "./game";
import { loadRecord } from "./record";
import { CHUTE_SPEED, course, type Mujoco, REST } from "./sim";
import { WORLDS } from "./worlds";

vi.mock("./token", () => ({ token: () => "#123456" }));
vi.mock("canvas-confetti", () => ({ default: { create: () => Object.assign(() => null, { reset: () => {} }) } }));

// a flight that stays where it is put, which `placed` can do over
const placed = vi.hoisted(() => ({ qpos: null as number[] | null, qvel: null as number[] | null }));
const engine: Mujoco = {
  MjModel: {
    from_xml_string: () => ({
      hfield_data: new Float32Array(4096),
      opt: { gravity: new Float64Array(3), density: 0, wind: new Float64Array(3) },
      body_mass: new Float64Array(2),
      body_inertia: new Float64Array(6),
      body_subtreemass: new Float64Array(2),
      delete: () => {},
    }),
  },
  MjData: class {
    qpos = new Float64Array(3);
    qvel = new Float64Array(3);
    ctrl = new Float64Array(2);
    qfrc_applied = new Float64Array(3);
    sensordata = new Float64Array(3);
    delete(): void {}
  },
  mj_step: (_, data) => {
    if (placed.qpos) data.qpos.set(placed.qpos);
    if (placed.qvel) data.qvel.set(placed.qvel);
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
const marked = (): string[] => [...document.querySelectorAll("[data-bar] button.ring-2")].map((b) => [...b.children].map((part) => part.textContent).join(" "));

describe("the screen", () => {
  beforeEach(() => {
    Object.assign(placed, { qpos: null, qvel: null });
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

  it("goes back to the pad from a flight, and to any world from the pad", async () => {
    await Promise.resolve();
    press("Digit4");
    expect(marked()).toEqual(["4 Mars"]);
    expect(panel()).toContain("Curiosity");
    press("KeyL");
    expect(marked()).toEqual(["L Launch"]);
    expect(panel()).toBe("");
  });

  it("opens the chute, cuts it, and lowers the rover with Space", async () => {
    await Promise.resolve();
    press("Digit4");
    const { pad } = course(WORLDS.find((w) => w.name === "Mars")!, `${loadRecord().date}:Mars`);
    // slow enough for the chute to open, well over the pad
    placed.qpos = [pad.x, pad.z + 40, -1.5];
    placed.qvel = [CHUTE_SPEED - 10, 0, 0];
    hold("ArrowLeft", 1);
    hold("Space", 0.5);
    hold("Space", 0.5);
    // then hanging still within the bridle's reach
    placed.qpos = [pad.x, pad.z + REST + 5, 0];
    placed.qvel = [0, 0, 0];
    wait(2);
    hold("Space", 0.1);
    // the rover is watched down before the verdict
    expect(panel()).toBe("");
    wait(5);
    expect(panel()).toContain("Succeeded");
    expect(panel()).toContain("Both ends of the rover on the pad");
  });
});
