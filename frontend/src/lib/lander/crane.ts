// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// a sky crane and its rover once they part: two bodies on a bridle the crane winds out, in a MuJoCo model of their own

import { CRANE_MJCF, RELIEF, ROVER_AT, STAGE_AT, STEP, STOWED } from "./model.generated";
import type { MjData, MjModel, Mujoco } from "./sim";

const WINCH = 0.75; // m/s the bridle pays out, as Curiosity's did
const SLACK = 1e6; // m, a length no line is ever pulled to, which is as good as cut

// where one of the two is, given as where the middle of the pair would be were it still stowed, and how it is moving
export interface Pose {
  x: number;
  z: number;
  pitch: number;
  vx: number;
  vz: number;
}

export class Rig {
  length = STOWED; // of each line of the bridle, m
  private loose = false; // whether the rover has been cut free
  private readonly model: MjModel;
  private readonly data: MjData;
  private readonly inertia: Float64Array; // as the model was built
  private readonly built: [stage: number, rover: number]; // and each body's mass then

  constructor(
    private readonly mujoco: Mujoco,
    ground: number[],
    readonly bridle: number, // the longest the lines get, m
    from: Pose & { spin: number }, // the pair as it was, turning at `spin` rad/s
    private readonly below: number, // the rover's share of the mass, kg
    mass: number, // of the pair, kg
  ) {
    this.model = mujoco.MjModel.from_xml_string(CRANE_MJCF);
    this.built = [this.model.body_mass[1]!, this.model.body_mass[2]!];
    this.inertia = this.model.body_inertia.slice();
    const heights = ground.map((h) => h / RELIEF);
    this.model.hfield_data.set([...heights, ...heights]);
    this.weigh(mass);
    this.data = new mujoco.MjData(this.model);
    const { x, z, pitch, vx, vz, spin } = from;
    // each body turns about its own middle, which is up or down from the pair's
    [STAGE_AT, ROVER_AT].forEach((up, i) => {
      const [sin, cos] = [Math.sin(pitch), Math.cos(pitch)];
      this.data.qpos.set([x + up * sin, z + up * (cos - 1), pitch], 3 * i);
      this.data.qvel.set([vx + up * cos * spin, vz - up * sin * spin, spin], 3 * i);
    });
  }

  private pose(i: number, up: number): Pose {
    const { qpos, qvel } = this.data;
    const pitch = qpos[3 * i + 2]!;
    return {
      x: qpos[3 * i]! - up * Math.sin(pitch),
      z: qpos[3 * i + 1]! + up * (1 - Math.cos(pitch)),
      pitch,
      vx: qvel[3 * i]!,
      vz: qvel[3 * i + 1]!,
    };
  }
  get stage(): Pose {
    return this.pose(0, STAGE_AT);
  }
  get rover(): Pose {
    return this.pose(1, ROVER_AT);
  }
  // how fast each is turning, rad/s
  get spins(): [stage: number, rover: number] {
    return [this.data.qvel[2]!, this.data.qvel[5]!];
  }
  // whether the winch is still running
  get paying(): boolean {
    return !this.loose && this.length < this.bridle;
  }
  cut(): void {
    this.loose = true;
  }
  // what is touching what
  get contacts(): { stage: boolean; deck: boolean; left: boolean; right: boolean; between: boolean } {
    const [stage, deck, left, right, between] = this.data.sensordata;
    return { stage: stage! > 0, deck: deck! > 0, left: left! > 0, right: right! > 0, between: between! > 0 };
  }

  // gives the stage its mass as fuel burns, and the rover its own, `mass` being that of the pair
  weigh(mass: number): void {
    const { body_mass, body_inertia, body_subtreemass } = this.model;
    [mass - this.below, this.below].forEach((share, i) => {
      const body = i + 1; // the world is the first
      body_mass[body] = share;
      body_subtreemass[body] = share;
      for (let axis = 0; axis < 3; axis++) body_inertia[3 * body + axis] = (this.inertia[3 * body + axis]! * share) / this.built[i]!;
    });
    body_subtreemass[0] = mass;
  }

  // one timestep, with the engines' force and the attitude thrusters' torque on the stage
  step(force: number, torque: number, air: { gravity: number; density: number; wind: number }): void {
    const { model, data } = this;
    if (this.paying) this.length = Math.min(this.bridle, this.length + WINCH * STEP);
    // a line can be slack at any length up to what has been paid out
    model.tendon_range[1] = model.tendon_range[3] = this.loose ? SLACK : this.length;
    model.opt.gravity[2] = -air.gravity;
    model.opt.density = air.density;
    model.opt.wind[0] = air.wind;
    data.ctrl[0] = force;
    data.ctrl[1] = torque;
    this.mujoco.mj_step(model, data);
  }

  // carries both across the seam where the world comes round
  shift(along: number): void {
    this.data.qpos[0] = this.data.qpos[0]! + along;
    this.data.qpos[3] = this.data.qpos[3]! + along;
  }

  free(): void {
    this.data.delete();
    this.model.delete();
  }
}
