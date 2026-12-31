// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// ============================================================
// AUTO-GENERATED - do not edit manually.
// Source: scripts/gen_lander_model.py
// Regenerate: python scripts/gen_lander_model.py
// ============================================================

export const STEP = 0.004; // s
export const SPAN = 1200; // every world goes round, repeating every 2 * SPAN, m
export const EDGE = 1220; // its ground runs from -EDGE to EDGE, m
export const SAMPLES = 1221; // ground heights from -EDGE to EDGE
export const RELIEF = 60; // tallest ground, m
export const HALF = { width: 0.9, height: 1.1 }; // of the hull, m
export const REST = 2; // from the lander's middle down to the soles of its feet, m
export const FOOT = 1.3; // from the middle out to a foot, m
export const MASS = 1000; // kg

export const MJCF = `<?xml version="1.0" ?>
<mujoco>
  <option timestep="0.004" integrator="implicitfast">
    <flag/>
  </option>
  <asset>
    <hfield name="ground" nrow="2" ncol="1221" size="1220 5 60 1"/>
  </asset>
  <worldbody>
    <geom name="ground" type="hfield" condim="3" pos="0 0 0" quat="1 0 0 0" hfield="ground"/>
    <body name="lander" pos="0 0 0" quat="1 0 0 0">
      <joint name="x" type="slide" pos="0 0 0" axis="1 0 0"/>
      <joint name="z" type="slide" pos="0 0 0" range="-10 600"/>
      <joint name="pitch" pos="0 0 0" axis="0 1 0"/>
      <geom name="hull" type="box" condim="3" size="0.9 0.8 1.1" mass="900.0" pos="0 0 0" quat="1 0 0 0"/>
      <geom name="left" type="sphere" condim="3" size="0.25" mass="50.0" pos="-1.3 0.0 -1.75" quat="1 0 0 0"/>
      <geom name="right" type="sphere" condim="3" size="0.25" mass="50.0" pos="1.3 0.0 -1.75" quat="1 0 0 0"/>
      <site name="engine" type="sphere" pos="0.0 0.0 -1.1" quat="1 0 0 0"/>
    </body>
  </worldbody>
  <actuator>
    <general name="engine" gear="0 0 1 0 0 0" site="engine"/>
    <motor name="wheel" joint="pitch"/>
  </actuator>
  <sensor>
    <contact name="ground_hull" geom1="ground" geom2="hull"/>
    <contact name="ground_left" geom1="ground" geom2="left"/>
    <contact name="ground_right" geom1="ground" geom2="right"/>
  </sensor>
</mujoco>`;

export const BITS = 16; // loose bits a crash throws off
export const BIT = 0.08; // half the size of each, m
export const BIT_MASS = 1; // kg

// a crashed lander: one piece of it, which wreck.ts repeats, and the loose bits
export const WRECK_MJCF = `<?xml version="1.0" ?>
<mujoco>
  <option timestep="0.004" integrator="implicitfast">
    <flag/>
  </option>
  <default>
    <default class="part">
      <geom solref="0.02 0.4"/>
    </default>
    <default class="bit">
      <geom type="box" contype="0" conaffinity="2" size="0.08 0.08 0.08" mass="1.0"/>
    </default>
  </default>
  <asset>
    <mesh name="piece" vertex="0.0 0.0 0.0 1.0 0.0 0.0 0.0 1.0 0.0 0.0 0.0 1.0"/>
    <hfield name="ground" nrow="2" ncol="1221" size="1220 5 60 1"/>
  </asset>
  <worldbody>
    <geom name="ground" type="hfield" contype="3" hfield="ground"/>
    <body name="piece" childclass="part">
      <joint name="piece_x" type="slide" axis="1 0 0"/>
      <joint name="piece_z" type="slide" axis="0 0 1"/>
      <joint name="piece_pitch" type="hinge" axis="0 1 0"/>
      <geom name="piece" type="mesh" mass="1.0" mesh="piece"/>
    </body>
    <replicate count="16">
      <body name="bit">
        <joint name="bit_x" type="slide" axis="1 0 0"/>
        <joint name="bit_z" type="slide" axis="0 0 1"/>
        <joint name="bit_pitch" type="hinge" axis="0 1 0"/>
        <geom name="bit" class="bit" type="box"/>
      </body>
    </replicate>
  </worldbody>
</mujoco>`;

// a sky crane and its rover once they part, as heights up from the middle of the two while stowed, and where each line
// of the bridle ties to them, out from the middle and up
export const STAGE_AT = 0.4; // where the stage's body is, m
export const ROVER_AT = -1.2; // and the rover's
export const HITCH = { stage: [0.5, 0.05], rover: [0.8, -0.4] } as const;
export const STOWED = 0.5408; // a line's length while the rover is held up, m
export const AXLE = 1.2; // how far out the rover's end wheels are, m
export const CRANE_MJCF = `<?xml version="1.0" ?>
<mujoco>
  <option timestep="0.004" integrator="implicitfast">
    <flag/>
  </option>
  <asset>
    <hfield name="ground" nrow="2" ncol="1221" size="1220 5 60 1"/>
  </asset>
  <worldbody>
    <geom name="ground" type="hfield" condim="3" pos="0 0 0" quat="1 0 0 0" hfield="ground"/>
    <body name="stage" pos="0.0 0.0 0.4" quat="1 0 0 0">
      <joint name="stage_x" type="slide" pos="0 0 0" axis="1 0 0"/>
      <joint name="stage_z" type="slide" pos="0 0 0"/>
      <joint name="stage_pitch" pos="0 0 0" axis="0 1 0"/>
      <geom name="stage" type="box" condim="3" size="1.25 0.8 0.35" mass="1100.0" pos="0 0 0" quat="1 0 0 0"/>
      <site name="engine" type="sphere" pos="0.0 0.0 -0.35" quat="1 0 0 0"/>
      <site name="stage_back" type="sphere" pos="-0.5 0.0 -0.35" quat="1 0 0 0"/>
      <site name="stage_front" type="sphere" pos="0.5 0.0 -0.35" quat="1 0 0 0"/>
    </body>
    <body name="rover" pos="0.0 0.0 -1.2" quat="1 0 0 0">
      <joint name="rover_x" type="slide" pos="0 0 0" axis="1 0 0"/>
      <joint name="rover_z" type="slide" pos="0 0 0"/>
      <joint name="rover_pitch" pos="0 0 0" axis="0 1 0"/>
      <geom name="deck" type="box" condim="3" size="1.0 0.8 0.25" mass="700.0" pos="0.0 0.0 0.55" quat="1 0 0 0"/>
      <geom name="left" type="sphere" condim="3" size="0.28" mass="100.0" pos="-1.2 0.0 -0.52" quat="1 0 0 0"/>
      <geom name="right" type="sphere" condim="3" size="0.28" mass="100.0" pos="1.2 0.0 -0.52" quat="1 0 0 0"/>
      <site name="rover_back" type="sphere" pos="-0.8 0.0 0.8" quat="1 0 0 0"/>
      <site name="rover_front" type="sphere" pos="0.8 0.0 0.8" quat="1 0 0 0"/>
    </body>
  </worldbody>
  <tendon>
    <spatial name="back_line" limited="true" range="0.0 0.5408">
      <site site="stage_back"/>
      <site site="rover_back"/>
    </spatial>
    <spatial name="front_line" limited="true" range="0.0 0.5408">
      <site site="stage_front"/>
      <site site="rover_front"/>
    </spatial>
  </tendon>
  <actuator>
    <general name="engine" gear="0 0 1 0 0 0" site="engine"/>
    <motor name="wheel" joint="stage_pitch"/>
  </actuator>
  <sensor>
    <contact name="stage" geom1="ground" geom2="stage"/>
    <contact name="deck" geom1="ground" geom2="deck"/>
    <contact name="left" geom1="ground" geom2="left"/>
    <contact name="right" geom1="ground" geom2="right"/>
    <contact name="between" geom1="stage" geom2="deck"/>
  </sensor>
</mujoco>`;

// the lander with a floe to land on, as half the floe's width and half its thickness
export const FLOE = { half: 7, height: 1 }; // m
export const FLOE_MJCF = `<?xml version="1.0" ?>
<mujoco>
  <option timestep="0.004" integrator="implicitfast">
    <flag/>
  </option>
  <asset>
    <hfield name="ground" nrow="2" ncol="1221" size="1220 5 60 1"/>
  </asset>
  <worldbody>
    <geom name="ground" type="hfield" condim="3" pos="0 0 0" quat="1 0 0 0" hfield="ground"/>
    <body name="lander" pos="0 0 0" quat="1 0 0 0">
      <joint name="x" type="slide" pos="0 0 0" axis="1 0 0"/>
      <joint name="z" type="slide" pos="0 0 0" range="-10 600"/>
      <joint name="pitch" pos="0 0 0" axis="0 1 0"/>
      <geom name="hull" type="box" condim="3" size="0.9 0.8 1.1" mass="900.0" pos="0 0 0" quat="1 0 0 0"/>
      <geom name="left" type="sphere" condim="3" size="0.25" mass="50.0" pos="-1.3 0.0 -1.75" quat="1 0 0 0"/>
      <geom name="right" type="sphere" condim="3" size="0.25" mass="50.0" pos="1.3 0.0 -1.75" quat="1 0 0 0"/>
      <site name="engine" type="sphere" pos="0.0 0.0 -1.1" quat="1 0 0 0"/>
    </body>
    <body name="floe" pos="0 0 0" quat="1 0 0 0">
      <joint name="floe_x" type="slide" pos="0 0 0" axis="1 0 0"/>
      <joint name="floe_z" type="slide" pos="0 0 0"/>
      <joint name="floe_pitch" pos="0 0 0" axis="0 1 0"/>
      <geom name="floe" type="box" condim="3" priority="1" size="7.0 2.0 1.0" friction="0.15 0.005 0.0001" density="15.0" pos="0 0 0" quat="1 0 0 0"/>
    </body>
  </worldbody>
  <actuator>
    <general name="engine" gear="0 0 1 0 0 0" site="engine"/>
    <motor name="wheel" joint="pitch"/>
  </actuator>
  <sensor>
    <contact name="ground_hull" geom1="ground" geom2="hull"/>
    <contact name="ground_left" geom1="ground" geom2="left"/>
    <contact name="ground_right" geom1="ground" geom2="right"/>
    <contact name="floe_hull" geom1="floe" geom2="hull"/>
    <contact name="floe_left" geom1="floe" geom2="left"/>
    <contact name="floe_right" geom1="floe" geom2="right"/>
  </sensor>
</mujoco>`;
