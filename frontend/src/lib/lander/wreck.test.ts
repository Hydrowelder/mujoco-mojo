import { describe, expect, it } from "vitest";

import { BITS } from "./model.generated";
import type { View } from "./scenery";
import type { Mujoco } from "./sim";
import { WORLDS } from "./worlds";
import { shatter, Wreck } from "./wreck";

// enough of MuJoCo to build a wreck and to move its bodies by hand
function fake() {
  const data = { qpos: new Float64Array(300), qvel: new Float64Array(300), qfrc_applied: new Float64Array(300), delete: () => {} };
  const model = () => ({ opt: { gravity: [0, 0, 0], wind: [0, 0, 0], density: 0 }, hfield_data: new Float32Array(4096), delete: () => {} });
  // building one hands back the same arrays, for a test to read and write
  const mujoco = { MjModel: { from_xml_string: model }, MjData: function () { return data; }, mj_step: () => {} };
  return { mujoco: mujoco as unknown as Mujoco, data };
}

const shards = shatter("shards", () => true);
const ground = [0, 0];
const impact = { x: 0, z: 2, pitch: 0.3, arrival: { vx: 15, vz: -20 } };

function wrecked(world = WORLDS[0]!) {
  const { mujoco, data } = fake();
  return { wreck: new Wreck(mujoco, world, ground, shards, impact, "seed"), data };
}

describe("a wreck", () => {
  it("is not thrown far, on any world, however fast it hit", () => {
    for (const world of WORLDS) {
      const { data } = wrecked(world);
      for (let i = 0; i < shards.length + BITS; i++) {
        const speed = Math.hypot(data.qvel[3 * i]!, data.qvel[3 * i + 1]!);
        // the farthest a throw at this speed carries over flat ground
        expect(speed ** 2 / world.gravity).toBeLessThanOrEqual(12 + 1e-9);
      }
    }
  });

  const [w, h] = [800, 600];
  const flight: View = { w, h, scale: 20, sx: (x) => w / 2 + x * 20, sy: (z) => h - z * 20 };
  const room = { left: 0, top: 70, right: w, bottom: 320 };

  it("starts from the view it broke up in, and moves to hold all of itself in its room", () => {
    const { wreck, data } = wrecked();
    data.qpos.set([-18, 0, 0], 0);
    data.qpos.set([14, 9, 0], 3);
    wreck.advance(0);
    const start = wreck.view(flight, room);
    expect([start.sx(3), start.sy(3), start.scale]).toEqual([flight.sx(3), flight.sy(3), flight.scale]);

    wreck.advance(2);
    const view = wreck.view(flight, room);
    for (let i = 0; i < shards.length + BITS; i++) {
      const { x, z } = wreck.pose(i);
      expect(view.sx(x)).toBeGreaterThan(room.left);
      expect(view.sx(x)).toBeLessThan(room.right);
      expect(view.sy(z)).toBeGreaterThan(room.top);
      expect(view.sy(z)).toBeLessThan(room.bottom);
    }
    expect(view.sx(view.middle)).toBeCloseTo(w / 2);
  });

  it("never closes back in, so the view holds still once the pieces come together", () => {
    const { wreck, data } = wrecked();
    data.qpos.set([30, 0, 0], 0);
    wreck.advance(2);
    const wide = wreck.view(flight, room).scale;
    data.qpos.set([0, 0, 0], 0);
    wreck.advance(1);
    expect(wreck.view(flight, room).scale).toBe(wide);
  });
});
