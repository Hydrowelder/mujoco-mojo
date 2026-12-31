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


def build() -> mojo.Mujoco:
    """The lander over a height field, free to move in the x-z plane. Each world's gravity, air, and wind are set once it is loaded.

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

    return mojo.Mujoco(
        options=[mojo.Option(timestep=STEP, integrator=mojo.Integrator.IMPLICITFAST)],
        assets=[mojo.Asset(hfields=[field])],
        worldbody=mojo.WorldBody(
            geoms=[ground],
            bodies=[
                mojo.Body(
                    name=mojo.BodyName("lander"),
                    joints=[x, z, pitch],
                    geoms=[hull, left, right],
                    sites=[engine],
                )
            ],
        ),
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
        # read in this order: the hull, then each foot
        sensors=[
            mojo.Sensor(
                contacts=[
                    mojo.SensorContact(
                        name=mojo.SensorName(str(geom.name)),
                        geom1=ground.name,
                        geom2=geom.name,
                        data=(ContactData.FOUND,),
                    )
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
    return f"""// ============================================================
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
"""


if __name__ == "__main__":
    TS_OUT.write_text(generate(), encoding="utf-8")
    print(f"Written → {TS_OUT.relative_to(ROOT)}")
