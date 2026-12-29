// ============================================================
// AUTO-GENERATED - do not edit manually.
// Source: scripts/gen_lander_model.py
// Regenerate: python scripts/gen_lander_model.py
// ============================================================

export const STEP = 0.004; // s
export const SPAN = 200; // the world runs from -SPAN to SPAN, m
export const SAMPLES = 201; // ground heights across the world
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
    <hfield name="ground" nrow="2" ncol="201" size="200 5 60 1"/>
  </asset>
  <worldbody>
    <geom name="ground" type="hfield" condim="3" pos="0 0 0" quat="1 0 0 0" hfield="ground"/>
    <body name="lander" pos="0 0 0" quat="1 0 0 0">
      <joint name="x" type="slide" pos="0 0 0" axis="1 0 0" range="-197 197"/>
      <joint name="z" type="slide" pos="0 0 0" range="-10 150"/>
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
    <contact name="hull" geom1="ground" geom2="hull"/>
    <contact name="left" geom1="ground" geom2="left"/>
    <contact name="right" geom1="ground" geom2="right"/>
  </sensor>
</mujoco>`;
