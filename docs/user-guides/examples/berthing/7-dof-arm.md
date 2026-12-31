<!--
SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>

SPDX-License-Identifier: Apache-2.0
-->

# 7-DOF Arm

!!! abstract

    This guide builds the arm: a shoulder with three degrees of freedom (DOF), two booms, an elbow with one DOF, and a wrist with three DOF, with an end effector at each end. The base end is latched onto the station's fixture, and the free end reaches for the visitor. Each of the seven joints has a position servo, and [`mink`](https://github.com/kevinzakka/mink), an inverse-kinematics library built on MuJoCo, works out the joint angles that move the free end effector to a goal position and orientation.

---

## End Effector

An end effector is a cylinder with a site on its end. To grab a grapple fixture, the arm lines this site up with the fixture's site. The arm has the same end effector at each end.

??? example "End Effector Inputs"

    ``` python
    --8<-- "src/mujoco_mojo/examples/berthing/end_effector.py:inputs"
    ```

``` python
--8<-- "src/mujoco_mojo/examples/berthing/end_effector.py:end_effector"
```

A frame at the end effector's root holds the cylinder and the site. Its X axis points along the end effector, from the root toward the site, and the site has the same orientation. When the arm grabs a fixture, the two sites line up and their X axes point the same way. As with the fixture, `mount` places the root and sets which way it points, and `name` prefixes everything the end effector makes.

---

## Inputs and Home Poses

Inputs for the arm hold the dimensions and masses of its parts, the servos, the camera, and which home pose it starts in.

??? example "Arm Inputs"

    ``` python
    --8<-- "src/mujoco_mojo/examples/berthing/arm.py:inputs"
    ```

The arm is built straight, pointing out of the station, so every joint angle is measured from straight. The pose it starts in is not part of the build: each home pose in `HOME_POSES` is a [key](../../features/keyframes/keyframes.md) of the model. The arm was tested from all of them, and each completes the berthing: the default, which bends the arm into a V that points toward the visitor, a fully extended arm, an arm with the elbow folded back, an arm folded tightly, and six drawn at random.

??? example "Home Poses"

    ``` python
    --8<-- "src/mujoco_mojo/examples/berthing/arm.py:home-poses"
    ```

`home_keys` makes one key per pose, named `home_<name>`. A key sets each joint's angle and also commands the joint's servo to that angle. Without the command, the servos would start at zero and pull the arm straight. The key of `ARM.home` is marked initial, so every run starts from it.

``` python
--8<-- "src/mujoco_mojo/examples/berthing/arm.py:home-keys"
```

???+ tip "Tip: Try Other Home Poses"

    Pick a key such as `home_folded` from [Reloaded's](../../features/reloaded/reloaded.md) key dropdown, or type `key home_folded`, and every run starts from it. To change the pose a run starts from without Reloaded, set `ARM.home = "folded"` before `generate`. The keys are in the model file too, so a MuJoCo viewer can load any of them.

---

## Joints

A few small helpers build the joints, and each is used many times:

- **Housings**, one each for roll, yaw and pitch, are the shapes at a joint. They are colored by the axis they turn about, red for roll (X), green for pitch (Y) and blue for yaw (Z), which makes each joint's axis visible in the viewer. The shoulder and the wrist have the same three, and building each housing once means the two ends cannot differ. Like every part of the arm, each takes the arm's [contact settings](station-and-visitor.md#shared-helpers).
- `hinge` makes every joint. It gives each one the arm's armature, an added inertia that keeps the light joints stable under the servos' high gains, so the servos can be stiff. It also gives each joint the servos' range as a joint limit, which is how `mink` learns the range.
- `out_of_station` places the whole arm. The station's fixture points into the station, but the arm should point out of it, so the first body is given a half turn about Y, and everything after it follows.

??? example "Helper Code"

    ``` python
    --8<-- "src/mujoco_mojo/examples/berthing/arm.py:helpers"
    ```

---

## Nesting the Bodies

This arm is a chain of bodies, one for each joint, starting at the station. Each body is a child of the one before it, so each joint turns everything after it. The shoulder has three DOF, so it has three bodies: roll, yaw and pitch. Their axes meet at one point:

``` python
--8<-- "src/mujoco_mojo/examples/berthing/arm.py:shoulder"
```

The rest of the chain follows the same pattern:

- **First boom:** a shape on the pitch body.
- **Elbow:** one body, which carries the elbow housing and the second boom.
- **Wrist:** three bodies, the same as the shoulder, hanging from the elbow body.
- **Free end effector:** attached to the last wrist body.
- **Base end effector:** latched onto the station's fixture, with its end at the fixture's site. The whole chain sits in the fixture's frame.

---

## Servos

Each joint gets a position servo. A servo pulls its joint toward a commanded angle using some gain, damping, and range:

``` python
--8<-- "src/mujoco_mojo/examples/berthing/arm.py:servos"
```

---

## Driving the Servos

Commanded angles live in a list on the arm, one for each joint. They start at the angles the joints are at, so the servos hold whichever home pose the run started from. Each servo gets an `ActuatorControl`, which copies its joint's commanded angle into the control array every step. `ActuatorControl` is one of Mojo's [loads](../../workflow/runtime-script.md#defining-loads).

``` python
--8<-- "src/mujoco_mojo/examples/berthing/arm.py:register"
```

The arm's methods change those commanded angles. `move_to` is the one that moves them, and it uses `mink`.

---

## Inverse Kinematics

Inverse kinematics finds the joint motion that puts the end effector at a goal. [`mink`](https://kevinzakka.github.io/mink/) is an established library for it, built on MuJoCo, so it reads the same compiled model as the simulation and the arm is described only once. The arm sets `mink` up with these pieces:

- A frame task asks the end effector's site to be at the goal, in position and orientation.
- A posture task pulls the joints weakly toward the home pose the run started from. A goal does not fix all seven joints, because the elbow can swivel about the line from the shoulder to the wrist, so the pull picks one answer.
- A configuration limit keeps every joint inside its range, which `mink` reads from the model.
- A velocity limit caps how fast each joint moves.
- A collision avoidance limit slows any part of the arm that gets within a keep-out distance of the station or the visitor's hull, and `keep_clear_of` says which geoms those are. The free end effector may touch the visitor's grapple fixture, since that is its job, but no other part of the arm may. `mink` skips pairs that fail the contact check, so it avoids the hull, the station and the fixtures, but not the arm itself.
- A frozen set of degrees of freedom holds everything that is not one of the arm's joints still, which here is the visitor's free joint. `mink` treats every degree of freedom in the model as something it can move, so without this it could satisfy a distance limit by pushing the visitor out of the arm's way.

`move_to` gives `mink` the goal, asks for the joint velocities, integrates them for one timestep, and copies the result into the commanded angles, so all the joints move at once. Mojo helps with the setup: `Joint.qpos_address` and `Joint.dof_address` say where each joint sits in the configuration and in the Jacobian.

``` python
--8<-- "src/mujoco_mojo/examples/berthing/arm.py:ik"
```

---

## Goals

`approach` calls `move_to` with a goal in front of a site, with the end effector facing it. The goal follows the site, so the arm keeps up if the visitor drifts:

``` python
--8<-- "src/mujoco_mojo/examples/berthing/arm.py:approach"
```

`carry_to` is like `move_to`, but the goal travels to the target in a straight line at a set speed. That is how the arm carries the visitor. `misalignment` measures how far the end effector is from lining up with a site, and the runtime uses it to decide when the arm can move in.

---

## Camera

Only the free end has a camera. It is placed in the end effector's frame, so it turns with the wrist roll, and it is off the axis, so the end effector stays out of the picture. The [Video Recording](../../features/video-recording/video-recording.md) guide covers filming a camera.

``` python
--8<-- "src/mujoco_mojo/examples/berthing/arm.py:camera"
```

---

!!! success

    That completes the arm, which can now be driven to a goal. In the last guide we write the runtime that runs the berthing.
