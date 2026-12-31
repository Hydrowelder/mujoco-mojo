# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""Generate the MuJoCo model of the Dojo's lander with Mojo, for the frontend to load into MuJoCo's WebAssembly build.

Run from the repo root:

    python scripts/gen_lander_model.py

Writes:
    frontend/src/lib/lander/model.generated.ts (the MJCF, and the sizes the frontend draws and judges it by)
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np

import mujoco_mojo as mojo
from mujoco_mojo.typing import ContactData

ROOT = Path(__file__).parent.parent
TS_OUT = ROOT / "frontend/src/lib/lander/model.generated.ts"

# REUSE-IgnoreStart
SPDX_HEADER = """\
// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

"""
# REUSE-IgnoreEnd

STEP = 0.004
# every world goes round, repeating every 2 * SPAN, and its ground runs on past each end for what stands over the seam
SPAN, EDGE = 1200, 1220  # m
SAMPLES = 1221  # ground heights from -EDGE to EDGE
RELIEF = 60  # tallest ground, m
HALF_WIDTH, HALF_HEIGHT = 0.9, 1.1  # of the hull, m
REST = 2.0  # from the lander's middle down to the soles of its feet, m
FOOT = 1.3  # from the middle out to a foot, m
FOOT_RADIUS = 0.25
MASS, FOOT_MASS = 1000, 50
BITS, BIT = 16, 0.08  # loose bits a crash throws off, and half the size of each, m
BIT_MASS = 1  # kg
# a floe a pad rides on: half its width, depth, and thickness, m. its mass goes by density, which the frontend's rescaling
# of each mass leaves alone, and it is slippery
FLOE_HALF = (7.0, 2.0, 1.0)
FLOE_DENSITY, FLOE_FRICTION = 15, 0.15
# a sky crane and the rover under it, once they part. heights are up from the middle of the two while stowed
STAGE_AT, ROVER_AT = 0.4, -1.2  # where their bodies are
STAGE_HALF = (1.25, 0.8, 0.35)  # of the stage
DECK_HALF = (1.0, 0.8, 0.25)  # of the rover's deck
DECK_AT = 0.55  # the deck over the rover's body
WHEEL, AXLE, WHEEL_MASS = (
    0.28,
    1.2,
    100,
)  # a wheel's radius, how far out the end ones are, and kg of each
# where each line of the bridle ties, out from the middle and up from each body
STAGE_HITCH, ROVER_HITCH = (0.5, -0.35), (0.8, 0.8)
# a line's length while the rover is held up under the stage
STOWED = round(
    float(
        np.hypot(
            ROVER_HITCH[0] - STAGE_HITCH[0],
            STAGE_AT + STAGE_HITCH[1] - ROVER_AT - ROVER_HITCH[1],
        )
    ),
    4,
)
CRANE_MASS, ROVER_MASS = (
    2000,
    900,
)  # kg. the frontend puts the flight's own in their place


def terrain() -> tuple[mojo.HField, mojo.GeomHField]:
    """The ground's height field and its geom. The heights are each day's, set once a model is loaded.

    Returns:
        tuple[mojo.HField, mojo.GeomHField]: the field and the geom that shows it.
    """
    field = mojo.HField(
        name=(field_name := mojo.HFieldName("ground")),
        nrow=2,
        ncol=SAMPLES,
        size=np.array((EDGE, 5, RELIEF, 1)),
    )
    return field, mojo.GeomHField(name=mojo.GeomName("ground"), hfield=field_name)


def planar(name: str) -> list[mojo.Joint]:
    """The joints that leave a body free to move in the x-z plane.

    Args:
        name (str): the body's name, which starts each joint's.

    Returns:
        list[mojo.Joint]: the slides along x and z, then the hinge about y.
    """
    return [
        mojo.Joint(
            name=mojo.JointName(f"{name}_{suffix}"),
            type=kind,
            axis=np.array(axis),
        )
        for suffix, kind, axis in (
            ("x", mojo.JointType.SLIDE, (1, 0, 0)),
            ("z", mojo.JointType.SLIDE, (0, 0, 1)),
            ("pitch", mojo.JointType.HINGE, (0, 1, 0)),
        )
    ]


def build_wreck() -> mojo.Mujoco:
    """A crashed lander over the same ground: one piece of it, which the frontend repeats with each piece's own shape and mass, and the loose bits it throws off.

    Returns:
        mojo.Mujoco: the model of the wreck.
    """
    field, ground = terrain()
    # a second contact type, which only the loose bits answer to
    ground.contype = 3
    classes = mojo.Default(
        defaults=[
            # softer damping than MuJoCo's, so that a piece bounces
            mojo.Default(
                class_="part",
                geom=mojo.DefaultGeom(solref=np.array((0.02, 0.4))),
            ),
            # these meet only the ground: they start inside the pieces, which would fling them
            mojo.Default(
                class_="bit",
                geom=mojo.DefaultGeom(
                    type=mojo.GeomType.BOX,
                    size=np.array((BIT, BIT, BIT)),
                    mass=BIT_MASS,
                    contype=0,
                    conaffinity=2,
                ),
            ),
        ]
    )
    # any solid does: the frontend puts each piece's outline in its place
    mesh = mojo.Mesh(
        name=mojo.MeshName("piece"),
        vertex=((0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)),
    )
    piece = mojo.Body(
        name=mojo.BodyName("piece"),
        childclass="part",
        joints=planar("piece"),
        geoms=[mojo.GeomMesh(name=mojo.GeomName("piece"), mesh=mesh.name, mass=1)],
    )
    bits = mojo.Replicate(
        count=BITS,
        bodies=[
            mojo.Body(
                name=mojo.BodyName("bit"),
                joints=planar("bit"),
                geoms=[mojo.GeomBox(name=mojo.GeomName("bit"), class_="bit")],
            )
        ],
    )
    return mojo.Mujoco(
        options=[mojo.Option(timestep=STEP, integrator=mojo.Integrator.IMPLICITFAST)],
        defaults=[classes],
        assets=[mojo.Asset(hfields=[field], meshes=[mesh])],
        worldbody=mojo.WorldBody(geoms=[ground], bodies=[piece], replicates=[bits]),
    )


def build_crane() -> mojo.Mujoco:
    """A sky crane and its rover once they part, over the same ground: two bodies joined by the two lines of a bridle, which the frontend winds out.

    Returns:
        mojo.Mujoco: the model of the lowering.
    """
    field, ground = terrain()
    stage = mojo.GeomBox(
        name=mojo.GeomName("stage"),
        size=np.array(STAGE_HALF),
        mass=CRANE_MASS - ROVER_MASS,
    )
    deck = mojo.GeomBox(
        name=mojo.GeomName("deck"),
        size=np.array(DECK_HALF),
        pose=mojo.PoseQuat(pos=np.array((0, 0, DECK_AT))),
        mass=ROVER_MASS - 2 * WHEEL_MASS,
    )
    left, right = (
        mojo.GeomSphere(
            name=mojo.GeomName(name),
            size=WHEEL,
            pose=mojo.PoseQuat(pos=np.array((side * AXLE, 0, WHEEL - REST - ROVER_AT))),
            mass=WHEEL_MASS,
        )
        for name, side in (("left", -1), ("right", 1))
    )
    engine = mojo.SiteSphere(
        name=mojo.SiteName("engine"),
        pose=mojo.PoseQuat(pos=np.array((0, 0, -STAGE_HALF[2]))),
    )
    names = {
        (body, end): mojo.SiteName(f"{body}_{end}")
        for body in ("stage", "rover")
        for end in ("back", "front")
    }
    hitches = {
        (body, end): mojo.SiteSphere(
            name=names[body, end],
            pose=mojo.PoseQuat(pos=np.array((side * out, 0, up))),
        )
        for body, (out, up) in (("stage", STAGE_HITCH), ("rover", ROVER_HITCH))
        for end, side in (("back", -1), ("front", 1))
    }
    lines = [
        mojo.Spatial(
            name=mojo.TendonName(f"{end}_line"),
            limited=mojo.TendonLimited.TRUE,
            range=np.array((0, STOWED)),
            path=[
                mojo.SpatialSite(site=names[body, end]) for body in ("stage", "rover")
            ],
        )
        for end in ("back", "front")
    ]
    bodies = [
        mojo.Body(
            name=mojo.BodyName("stage"),
            pose=mojo.PoseQuat(pos=np.array((0, 0, STAGE_AT))),
            joints=planar("stage"),
            geoms=[stage],
            sites=[engine, hitches["stage", "back"], hitches["stage", "front"]],
        ),
        mojo.Body(
            name=mojo.BodyName("rover"),
            pose=mojo.PoseQuat(pos=np.array((0, 0, ROVER_AT))),
            joints=planar("rover"),
            geoms=[deck, left, right],
            sites=[hitches["rover", "back"], hitches["rover", "front"]],
        ),
    ]
    return mojo.Mujoco(
        options=[mojo.Option(timestep=STEP, integrator=mojo.Integrator.IMPLICITFAST)],
        assets=[mojo.Asset(hfields=[field])],
        worldbody=mojo.WorldBody(geoms=[ground], bodies=bodies),
        tendons=[mojo.Tendon(spatials=lines)],
        actuators=[
            mojo.Actuator(
                generals=[
                    mojo.ActuatorGeneral(
                        name=mojo.ActuatorName("engine"),
                        site=engine.name,
                        gear=np.array((0, 0, 1, 0, 0, 0)),
                    )
                ],
                motors=[
                    mojo.ActuatorMotor(
                        name=mojo.ActuatorName("wheel"),
                        joint=mojo.JointName("stage_pitch"),
                    )
                ],
            )
        ],
        # read in this order: the stage and the rover's deck on the ground, each wheel, then the stage on the rover
        sensors=[
            mojo.Sensor(
                contacts=[
                    mojo.SensorContact(
                        name=mojo.SensorName(name),
                        geom1=first.name,
                        geom2=second.name,
                        data=(ContactData.FOUND,),
                    )
                    for name, first, second in (
                        ("stage", ground, stage),
                        ("deck", ground, deck),
                        ("left", ground, left),
                        ("right", ground, right),
                        ("between", stage, deck),
                    )
                ]
            )
        ],
    )


def build(*, floe: bool = False) -> mojo.Mujoco:
    """The lander over a height field, free to move in the x-z plane. Each world's gravity, air, and wind are set once it is loaded.

    Args:
        floe (bool): whether there is a floe to land on as well, which the frontend floats.

    Returns:
        mojo.Mujoco: the model of the flight.
    """
    field, ground = terrain()
    hull = mojo.GeomBox(
        name=mojo.GeomName("hull"),
        size=np.array((HALF_WIDTH, 0.8, HALF_HEIGHT)),
        mass=MASS - 2 * FOOT_MASS,
    )
    left, right = (
        mojo.GeomSphere(
            name=mojo.GeomName(name),
            size=FOOT_RADIUS,
            pose=mojo.PoseQuat(pos=np.array((side * FOOT, 0, FOOT_RADIUS - REST))),
            mass=FOOT_MASS,
        )
        for name, side in (("left", -1), ("right", 1))
    )
    engine = mojo.SiteSphere(
        name=mojo.SiteName("engine"),
        pose=mojo.PoseQuat(pos=np.array((0, 0, -HALF_HEIGHT))),
    )
    pitch = mojo.Joint(
        name=mojo.JointName("pitch"),
        type=mojo.JointType.HINGE,
        axis=np.array((0, 1, 0)),
    )
    # the world has no ends: the frontend carries the lander across the seam. only its ceiling stops it
    x = mojo.Joint(
        name=mojo.JointName("x"),
        type=mojo.JointType.SLIDE,
        axis=np.array((1, 0, 0)),
    )
    z = mojo.Joint(
        name=mojo.JointName("z"),
        type=mojo.JointType.SLIDE,
        axis=np.array((0, 0, 1)),
        range=np.array((-10, 600)),
    )

    bodies = [
        mojo.Body(
            name=mojo.BodyName("lander"),
            joints=[x, z, pitch],
            geoms=[hull, left, right],
            sites=[engine],
        )
    ]
    surfaces = [ground]
    if floe:
        deck = mojo.GeomBox(
            name=mojo.GeomName("floe"),
            size=np.array(FLOE_HALF),
            density=FLOE_DENSITY,
            # its own friction, not the larger of its own and the lander's
            priority=1,
            friction=np.array((FLOE_FRICTION, 0.005, 0.0001)),
        )
        bodies.append(
            mojo.Body(name=mojo.BodyName("floe"), joints=planar("floe"), geoms=[deck])
        )
        surfaces.append(deck)

    return mojo.Mujoco(
        options=[mojo.Option(timestep=STEP, integrator=mojo.Integrator.IMPLICITFAST)],
        assets=[mojo.Asset(hfields=[field])],
        worldbody=mojo.WorldBody(geoms=[ground], bodies=bodies),
        actuators=[
            mojo.Actuator(
                generals=[
                    mojo.ActuatorGeneral(
                        name=mojo.ActuatorName("engine"),
                        site=engine.name,
                        gear=np.array((0, 0, 1, 0, 0, 0)),
                    )
                ],
                motors=[
                    mojo.ActuatorMotor(
                        name=mojo.ActuatorName("wheel"), joint=pitch.name
                    )
                ],
            )
        ],
        # read in this order: the hull, then each foot, on the ground and then on a floe
        sensors=[
            mojo.Sensor(
                contacts=[
                    mojo.SensorContact(
                        name=mojo.SensorName(f"{surface.name}_{geom.name}"),
                        geom1=surface.name,
                        geom2=geom.name,
                        data=(ContactData.FOUND,),
                    )
                    for surface in surfaces
                    for geom in (hull, left, right)
                ]
            )
        ],
    )


def generate() -> str:
    """The text of the TypeScript file.

    Returns:
        str: the sizes and the model's XML as TypeScript constants.
    """
    with tempfile.TemporaryDirectory() as folder:
        xml = build().write_xml(Path(folder) / "lander.xml")
        wreck = build_wreck().write_xml(Path(folder) / "wreck.xml")
        crane = build_crane().write_xml(Path(folder) / "crane.xml")
        floe = build(floe=True).write_xml(Path(folder) / "floe.xml")
    return f"""{SPDX_HEADER}// ============================================================
// AUTO-GENERATED - do not edit manually.
// Source: scripts/gen_lander_model.py
// Regenerate: python scripts/gen_lander_model.py
// ============================================================

export const STEP = {STEP}; // s
export const SPAN = {SPAN}; // every world goes round, repeating every 2 * SPAN, m
export const EDGE = {EDGE}; // its ground runs from -EDGE to EDGE, m
export const SAMPLES = {SAMPLES}; // ground heights from -EDGE to EDGE
export const RELIEF = {RELIEF}; // tallest ground, m
export const HALF = {{ width: {HALF_WIDTH}, height: {HALF_HEIGHT} }}; // of the hull, m
export const REST = {REST:g}; // from the lander's middle down to the soles of its feet, m
export const FOOT = {FOOT}; // from the middle out to a foot, m
export const MASS = {MASS}; // kg

export const MJCF = `{xml.strip()}`;

export const BITS = {BITS}; // loose bits a crash throws off
export const BIT = {BIT}; // half the size of each, m
export const BIT_MASS = {BIT_MASS}; // kg

// a crashed lander: one piece of it, which wreck.ts repeats, and the loose bits
export const WRECK_MJCF = `{wreck.strip()}`;

// a sky crane and its rover once they part, as heights up from the middle of the two while stowed, and where each line
// of the bridle ties to them, out from the middle and up
export const STAGE_AT = {STAGE_AT}; // where the stage's body is, m
export const ROVER_AT = {ROVER_AT}; // and the rover's
export const HITCH = {{ stage: [{STAGE_HITCH[0]}, {round(STAGE_AT + STAGE_HITCH[1], 4)}], rover: [{ROVER_HITCH[0]}, {round(ROVER_AT + ROVER_HITCH[1], 4)}] }} as const;
export const STOWED = {STOWED}; // a line's length while the rover is held up, m
export const AXLE = {AXLE}; // how far out the rover's end wheels are, m
export const CRANE_MJCF = `{crane.strip()}`;

// the lander with a floe to land on, as half the floe's width and half its thickness
export const FLOE = {{ half: {FLOE_HALF[0]:g}, height: {FLOE_HALF[2]:g} }}; // m
export const FLOE_MJCF = `{floe.strip()}`;
"""


if __name__ == "__main__":
    TS_OUT.write_text(generate(), encoding="utf-8")
    print(f"Written → {TS_OUT.relative_to(ROOT)}")
