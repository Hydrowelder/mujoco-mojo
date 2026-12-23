"""Four balls falling through four rings, each pair measured by a different algorithm, for the Proximity guide. Run this file to remake the guide's video."""

import tempfile
from pathlib import Path

# --8<-- [start:example]
from time import perf_counter

import mujoco
import numpy as np
from OCP.BRepExtrema import BRepExtrema_DistShapeShape
from OCP.BRepPrimAPI import BRepPrimAPI_MakeSphere, BRepPrimAPI_MakeTorus
from OCP.gp import gp_Trsf
from OCP.TopLoc import TopLoc_Location

import mujoco_mojo as mojo
import mujoco_mojo.runtime as rt

ALGORITHMS = (
    mojo.ProximityType.SPHERE_TO_SPHERE,
    mojo.ProximityType.CONVEX_HULL,
    mojo.ProximityType.VERTEX_TO_FACE,
    mojo.ProximityType.FACE_TO_FACE,
)
"""One pair is made for each, from the roughest to the most exact."""

SPACING = 1.8
"""How far apart the pairs are, in meters, along x."""


RING_MAJOR = 0.5
"""How far the middle of the ring's tube is from its axis, in meters: the torus mesh's unit major radius times its scale."""

RING_MINOR = 0.15
"""The radius of the ring's tube, in meters: the torus mesh's `radius` of 0.3 times its scale."""

BALL_RADIUS = 0.15
"""The radius of the ball, in meters: the sphere mesh's unit radius times its scale."""


def column(index: int) -> float:
    """Where the `index`th pair is along x, centered on the origin."""
    return (index - (len(ALGORITHMS) - 1) / 2) * SPACING


def true_distance(state: mojo.MjState, proximity: mojo.utils.Proximity) -> float:
    """The distance between the ball and the ring as the shapes are defined, a sphere and a torus, which has a formula. The meshes only approximate them, so this is what a measurement should come to."""
    offset = proximity.volume_1.rt_pos(state) - proximity.volume_2.rt_pos(state)
    # the ring lies flat, so its axis is z, and the distance to a torus is the distance to the circle through its tube less the tube's radius
    to_circle = np.hypot(np.hypot(offset[0], offset[1]) - RING_MAJOR, offset[2])
    return max(0.0, to_circle - RING_MINOR - BALL_RADIUS)


# --8<-- [start:cad]
# the same sphere and torus as CAD shapes, whose surfaces are exact rather than made of triangles
BALL_SHAPE = BRepPrimAPI_MakeSphere(BALL_RADIUS).Shape()
RING_SHAPE = BRepPrimAPI_MakeTorus(RING_MAJOR, RING_MINOR).Shape()


def cad_location(state: mojo.MjState, geom: mojo.GeomMesh) -> TopLoc_Location:
    """Where the CAD shape that `geom`'s mesh was made from belongs in the world. A mesh asset with a `refpos`, `refquat` or `scale` needs them applied to the shape first, in that order."""
    mesh_id = state.model.geom_dataid[geom.get_id(state.model)]
    mesh_turn = np.empty(9)
    mujoco.mju_quat2Mat(mesh_turn, state.model.mesh_quat[mesh_id])

    # MuJoCo re-centers and turns a mesh when it compiles, and the geom's pose includes that, so it is taken back out to get the pose of the shape itself
    rotation = geom.rt_xmat(state) @ mesh_turn.reshape(3, 3).T
    position = geom.rt_pos(state) - rotation @ state.model.mesh_pos[mesh_id]

    transform = gp_Trsf()
    transform.SetValues(*np.column_stack((rotation, position)).ravel().tolist())
    return TopLoc_Location(transform)


def cad_distance(
    state: mojo.MjState, ball: mojo.GeomMesh, ring: mojo.GeomMesh
) -> tuple[float, float]:
    """The distance between the ball and the ring worked out by OpenCASCADE on the CAD shapes, and the seconds it took."""
    started = perf_counter()
    query = BRepExtrema_DistShapeShape(
        BALL_SHAPE.Moved(cad_location(state, ball)),
        RING_SHAPE.Moved(cad_location(state, ring)),
    )
    assert query.IsDone()
    return query.Value(), perf_counter() - started


# --8<-- [end:cad]


class Scene(mojo.UserData):
    """The rings and the balls, in the order of `ALGORITHMS`, so the runtime can find them."""

    rings: list[mojo.GeomMesh]
    balls: list[mojo.GeomMesh]


# --8<-- [start:model]
def generate(mojo_model: mojo.MojoModel, *args, **kwargs) -> mojo.MojoModel:
    """A row of rings fixed in place, a ball above each that falls through its hole, and a camera that watches all of them."""
    mojo_model.us = mojo.UnitSystem.si()
    mojo_model.mjcf.worldbody = mojo.WorldBody(
        lights=[
            mojo.Light(
                name=mojo.LightName("sun"),
                type=mojo.LightType.DIRECTIONAL,
                dir=np.array((-0.4, 0.4, -0.8)),
            )
        ]
    )

    # a dark gradient sky, the same as the berthing example's
    sky = mojo.TextureBuiltIn(
        name=mojo.TextureName("sky"),
        type=mojo.TextureType.SKYBOX,
        builtin=mojo.TextureBuiltInType.GRADIENT,
        width=16,
        height=16,
        rgb1=mojo.utils.Color.SLATE_700.rgb,
        rgb2=mojo.utils.Color.SLATE_950.rgb,
    )
    mojo_model.mjcf.assets.append(mojo.Asset(textures=[sky]))

    # MuJoCo generates these meshes, so there are no mesh files to ship, and every pair shares them
    ring_mesh = mojo.MeshTorus(
        name=mojo.MeshName("ring"),
        resolution=24,
        radius=0.3,
        s=1,
        t=1,
        scale=np.array((0.5, 0.5, 0.5)),
    )
    ball_mesh = mojo.MeshSphere(
        name=mojo.MeshName("ball"),
        subdivision=2,
        scale=np.array((0.15, 0.15, 0.15)),
    )
    mojo_model.mjcf.assets.append(mojo.Asset(meshes=[ring_mesh, ball_mesh]))
    assert ring_mesh.name
    assert ball_mesh.name

    rings: list[mojo.GeomMesh] = []
    balls: list[mojo.GeomMesh] = []
    for index, algorithm in enumerate(ALGORITHMS):
        tag = algorithm.name.lower()
        ring = mojo.GeomMesh(
            name=mojo.GeomName(f"ring_{tag}"),
            mesh=ring_mesh.name,
            mass=1,
            rgba=mojo.utils.Color.ROSE_500.rgba,
        )
        # MuJoCo collides a mesh as its convex hull, which fills the hole, so a ball with contacts would land on the ring and never get through. Turning its contacts off lets it fall through the hole, where the distance is the interesting part
        ball = mojo.GeomMesh(
            name=mojo.GeomName(f"ball_{tag}"),
            mesh=ball_mesh.name,
            mass=1,
            contype=0,
            conaffinity=0,
            rgba=mojo.utils.Color.CYAN_500.rgba,
        )
        x = column(index)
        mojo_model.mjcf.worldbody.bodies.extend(
            [
                mojo.Body(
                    name=mojo.BodyName(f"ring_{tag}"),
                    pose=mojo.PoseQuat(pos=np.array((x, 0, 0))),
                    geoms=[ring],
                ),
                mojo.Body(
                    name=mojo.BodyName(f"ball_{tag}"),
                    # off the axis toward the camera, so the line to the nearest point of the ring is on the near side
                    pose=mojo.PoseQuat(pos=np.array((x - 0.04, -0.11, 1.5))),
                    geoms=[ball],
                    freejoints=[mojo.FreeJoint()],
                ),
            ]
        )
        rings.append(ring)
        balls.append(ball)

    # from well above the plane of the rings, so the holes open up and the lines through them show, and far enough back to see the whole row and follow each ball from its start to well below its ring
    # a narrow view from far away, since a wide one stretches the pairs at the ends of the row
    # look_at leaves the picture turned a quarter turn, so the roll turns it back upright
    mojo_model.mjcf.worldbody.cameras.append(
        mojo.Camera(
            name=mojo.CameraName("side"),
            fovy=14,
            pose=mojo.PoseQuat.look_at(
                target=np.array((0, 0, 0.8)),
                eye=np.array((0, -11.7, 6.29)),
                roll=-90,
            ),
        )
    )

    # room for a recorder wider than the default 640 by 480
    mojo_model.mjcf.visuals.append(
        mojo.Visual(global_=mojo.VisualGlobal(offwidth=1280, offheight=480))
    )

    mojo_model.user_data = Scene(rings=rings, balls=balls)
    return mojo_model


# --8<-- [end:model]


def runtime(
    mojo_model: mojo.MojoModel,
    runtime_manager: rt.RuntimeManager,
    state: mojo.MjState,
    *args,
    record: bool = False,
    **kwargs,
) -> mojo.MojoModel:
    """Measures the distance between each ball and its ring as the balls fall through them, and films it when `record` is set."""
    with runtime_manager as rm:
        scene = mojo_model.get_user_data(Scene)

        # --8<-- [start:pair]
        proximities = [
            mojo.utils.Proximity(
                volume_1=ball, volume_2=ring, dist_max=0.6, algorithm=algorithm
            ).register_to_rm()
            for ball, ring, algorithm in zip(scene.balls, scene.rings, ALGORITHMS)
        ]
        for proximity in proximities:
            proximity.request(channels=["dist", "fromto", "prox_type"])
        # --8<-- [end:pair]

        if record:
            film(state, proximities)

        # dropped from 1.5 m, each ball is level with its ring at about 0.55 s, and a film runs on to about 0.9 m below it
        while state.data.time < (0.7 if record else 0.55):
            rm.step(state)

        # --8<-- [start:read]
        for proximity, ball, ring in zip(proximities, scene.balls, scene.rings):
            distance, _, _, _ = proximity.get_proximity(state)
            truth = true_distance(state, proximity)
            exact, exact_time = cad_distance(state, ball, ring)
            print(
                f"{proximity.algorithm.name}: {distance * 100:.2f} cm, error {(distance - truth) * 100:+.2e} cm, {proximity.calc_time * 1000:.2f} ms"
                f" | CAD: {exact * 100:.2f} cm, error {(exact - truth) * 100:+.2e} cm, {exact_time * 1000:.2f} ms"
            )
        # --8<-- [end:read]

        # --8<-- [start:fallback]
        # the last pair again: its triangles are only searched once the hulls are within 10 cm, and until then the hulls stand in, out to 60 cm
        staged = mojo.utils.Proximity(
            volume_1=scene.balls[-1],
            volume_2=scene.rings[-1],
            algorithm=mojo.ProximityType.FACE_TO_FACE,
            dist_max=0.1,
            fallback=mojo.ProximityType.CONVEX_HULL,
            fallback_dist_max=0.6,
        )
        distance, _, _, used = staged.get_proximity(state)
        print(f"{used.name}: {distance * 100:.2f} cm")
        # --8<-- [end:fallback]

        # --8<-- [start:stop]
        for proximity in proximities:
            proximity.active = False
        # --8<-- [end:stop]

    return mojo_model


# --8<-- [end:example]

VIDEO = Path(__file__).with_name("proximity.mp4")
"""Where the guide's video is written."""


def film(state: mojo.MjState, proximities: list[mojo.utils.Proximity]) -> None:
    """Starts a slow motion film of the run to `VIDEO`, with each pair's line and, above it, the algorithm, the distance it gives in centimeters, how far that is from the true distance, and the time the step's calculation took."""

    def labels(state: mojo.MjState) -> list[rt.LabelConfig]:
        found: list[rt.LabelConfig] = []
        for index, proximity in enumerate(proximities):
            distance, _, _, algorithm = proximity.get_proximity(state)
            error = distance - true_distance(state, proximity)
            # a pair further apart than `dist_max` gets the sphere estimate whatever its algorithm
            estimate = algorithm != proximity.algorithm
            found.append(
                {
                    "text": f"{proximity.algorithm.name}\n{distance * 100:.2f} cm"
                    + (" (estimate)" if estimate else "")
                    + f"\nerror {error * 100:+.2e} cm"
                    + f"\ntime {proximity.calc_time * 1000:.2f} ms",
                    # just above where the ball starts
                    "follow": np.array((column(index), 0, 1.7)),
                    "position": "top",
                    "margin": 4,
                    "font_size": 22,
                    "background_color": mojo.utils.Color.SLATE_900.with_alpha(0.7),
                }
            )
        return found

    rt.VideoRecorder(
        path=VIDEO,
        camera_name=mojo.CameraName("side"),
        width=1280,
        height=480,
        frame_rate=60,
        playback_speed=0.25,
        show_proximities=True,
        frame_label=labels,
    ).setup(state).register_to_rm()


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as workdir:
        mojo.utils.MojoRunner(
            generator=generate,
            runtime=runtime,
            workdir=Path(workdir) / "run",
            config=mojo.utils.MonteCarloConfig(n_trial=1, n_proc=1, resume=False),
            kwargs={"record": True},
        ).run()
