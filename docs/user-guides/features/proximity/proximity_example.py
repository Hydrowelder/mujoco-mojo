# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""Six balls falling through six rings, each pair measured a different way, for the Proximity guide. Run this file to remake the guide's video."""

# --8<-- [start:example]
import functools
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from OCP.BRepPrimAPI import BRepPrimAPI_MakeSphere, BRepPrimAPI_MakeTorus
from OCP.STEPControl import STEPControl_StepModelType, STEPControl_Writer
from OCP.TopoDS import TopoDS_Shape

import mujoco_mojo as mojo
import mujoco_mojo.runtime as rt

FINE_METHODS = (
    mojo.ProximityType.SPHERE_TO_SPHERE,
    mojo.ProximityType.CONVEX_HULL,
    mojo.ProximityType.VERTEX_TO_FACE,
    mojo.ProximityType.FACE_TO_FACE,
    mojo.ProximityType.CAD_TO_CAD,
)
"""One pair is made for each, from the roughest to the most exact."""

SPLIT_PLACE = 2
"""Where the ring split with CoACD stands among the others, just after the `CONVEX_HULL` one."""

SPACING = 2.2
"""How far apart the pairs of a row are, in meters, along x."""

ROW_DROP = 2.2
"""How far the second row of pairs is below the first, in meters."""

BALL_HEIGHT = 1.0
"""How far above its ring a ball starts, in meters."""

RING_MAJOR = 0.5
"""How far the middle of the ring's tube is from its axis, in meters."""

RING_MINOR = 0.15
"""The radius of the ring's tube, in meters."""

BALL_RADIUS = 0.15
"""The radius of the ball, in meters."""


def place(index: int) -> tuple[float, float]:
    """Where the `index`th ring is in x and z: three across the top and three below them."""
    return (index % 3 - 1) * SPACING, -(index // 3) * ROW_DROP


def true_distance(state: mojo.MjState, proximity: mojo.utils.Proximity) -> float:
    """The distance between the ball and the ring as the shapes are defined, a sphere and a torus, which has a formula. The meshes only approximate them, so this is what a measurement should come to."""
    # each shape is drawn about its own origin, which is where its body is. Its geom sits at the mesh's center of mass, a hair off that
    ball, ring = (
        state.data.xpos[
            volume.get_id(state.model)
            if isinstance(volume, mojo.Body)
            else state.model.geom_bodyid[volume.get_id(state.model)]
        ]
        for volume in (proximity.volume_1, proximity.volume_2)
    )
    offset = ball - ring
    # the ring lies flat, so its axis is z, and the distance to a torus is the distance to the circle through its tube less the tube's radius
    to_circle = np.hypot(np.hypot(offset[0], offset[1]) - RING_MAJOR, offset[2])
    return max(0.0, to_circle - RING_MINOR - BALL_RADIUS)


class Scene(mojo.UserData):
    """The rings and the balls, in the order of `FINE_METHODS`, and the ring split into pieces with the ball above it, so the runtime can find them."""

    rings: list[mojo.GeomMesh]
    balls: list[mojo.GeomMesh]
    split_ring: mojo.Body
    ball: mojo.GeomMesh
    """The ball above `split_ring`."""


# --8<-- [start:cad]
def write_step(shape: TopoDS_Shape, path: Path) -> Path:
    """Saves a CAD shape, whose lengths are in millimeters, as a STEP file."""
    writer = STEPControl_Writer()
    writer.Transfer(shape, STEPControl_StepModelType.STEPControl_AsIs)
    writer.Write(str(path))
    return path


def cad_meshes(us: mojo.UnitSystem, cad_dir: Path) -> tuple[mojo.Mesh, mojo.Mesh]:
    """The meshes of the ring and the ball, made from STEP files. The files are drawn here so the example needs none, and with STEP files of your own you skip that."""
    millimeters = 1000  # in a meter
    ring_step = write_step(
        BRepPrimAPI_MakeTorus(
            RING_MAJOR * millimeters, RING_MINOR * millimeters
        ).Shape(),
        cad_dir / "ring.step",
    )
    ball_step = write_step(
        BRepPrimAPI_MakeSphere(BALL_RADIUS * millimeters).Shape(),
        cad_dir / "ball.step",
    )

    # each mesh keeps the path of its file, which `CAD_TO_CAD` measures to. The tolerance is how closely the triangles follow the surface, which only the mesh depends on
    # the ring's mesh is also saved, as `ring.obj`, for CoACD to split
    ring = mojo.Mesh.new_from_cad(
        ring_step, us=us, tolerance=10 * us.millimeter, save_dir=cad_dir
    )
    ball = mojo.Mesh.new_from_cad(ball_step, us=us, tolerance=2.5 * us.millimeter)
    return ring, ball


# --8<-- [end:cad]


# --8<-- [start:cache]
@functools.cache
def _meshed_once(cad_dir: Path) -> tuple[mojo.Mesh, mojo.Mesh]:
    return cad_meshes(mojo.UnitSystem.si(), cad_dir)


def shared_cad_meshes(cad_dir: Path) -> list[mojo.Mesh]:
    """The meshes of `cad_meshes`, made once in each process however many trials ask for them."""
    # copies, since bundling a trial rewrites the paths of the meshes it is given
    return [mesh.model_copy() for mesh in _meshed_once(cad_dir)]


# --8<-- [end:cache]


# --8<-- [start:coacd]
@functools.cache
def _split_once(mesh_file: Path) -> tuple[mojo.Mesh, ...]:
    # a folder of its own, since trials in other processes split the same file
    folder = mojo.DepPath(tempfile.mkdtemp(dir=mesh_file.parent))
    # finer than the default, whose pieces reach further into the hole
    return tuple(mojo.Mesh.decompose_mesh(mesh_file, save_dir=folder, threshold=0.045))


def shared_ring_pieces(cad_dir: Path) -> list[mojo.Mesh]:
    """The convex pieces of the ring mesh that `cad_meshes` saved, split once in each process."""
    return [mesh.model_copy() for mesh in _split_once(cad_dir / "ring.obj")]


# --8<-- [end:coacd]


# --8<-- [start:model]
def generate(
    mojo_model: mojo.MojoModel, *args: Any, cad_dir: Path, **kwargs: Any
) -> mojo.MojoModel:
    """Two rows of rings fixed in place, a ball above each that falls through its hole, and a camera that watches all of them."""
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

    # every pair shares these meshes. The split ring is made of the pieces CoACD gets from the whole one
    ring_mesh, ball_mesh = shared_cad_meshes(cad_dir)
    piece_meshes = shared_ring_pieces(cad_dir)
    mojo_model.mjcf.assets.append(
        mojo.Asset(meshes=[ring_mesh, ball_mesh, *piece_meshes])
    )
    rings: list[list[mojo.GeomMesh]] = []
    ring_bodies: list[mojo.Body] = []
    balls: list[mojo.GeomMesh] = []
    tags = [method.name.lower() for method in FINE_METHODS]
    tags.insert(SPLIT_PLACE, "coacd")
    for index, tag in enumerate(tags):
        split = tag == "coacd"
        ring: list[mojo.GeomMesh] = []
        for number, mesh in enumerate(piece_meshes if split else [ring_mesh]):
            mesh_name = mojo.required(mesh.name)
            # each piece gets a shade of its own, to show where they meet
            color = (
                mojo.utils.Color.random_between(
                    mojo.utils.Color.ROSE_200,
                    mojo.utils.Color.ROSE_800,
                    mid=mojo.utils.Color.ROSE_500,
                    seed=mesh_name,
                )
                if split
                else mojo.utils.Color.ROSE_500.rgba
            )
            ring.append(
                mojo.GeomMesh(
                    name=mojo.GeomName(f"ring_{tag}_{number}"),
                    mesh=mesh_name,
                    mass=1,
                    rgba=color,
                )
            )
        # MuJoCo collides a mesh as its convex hull, which fills the hole, so a ball with contacts would land on a ring in one piece and never get through. Turning its contacts off lets it fall through. The split ring keeps its hole, so its ball keeps its contacts
        ball = mojo.GeomMesh(
            name=mojo.GeomName(f"ball_{tag}"),
            mesh=mojo.required(ball_mesh.name),
            mass=1,
            contype=int(split),
            conaffinity=int(split),
            rgba=mojo.utils.Color.CYAN_500.rgba,
        )
        x, z = place(index)
        ring_bodies.append(
            mojo.Body(
                name=mojo.BodyName(f"ring_{tag}"),
                pose=mojo.PoseQuat(pos=np.array((x, 0, z))),
                geoms=ring,
            )
        )
        mojo_model.mjcf.worldbody.bodies.extend(
            [
                ring_bodies[-1],
                mojo.Body(
                    name=mojo.BodyName(f"ball_{tag}"),
                    # off the axis toward the camera, so the line to the nearest point of the ring is on the near side
                    pose=mojo.PoseQuat(
                        pos=np.array((x - 0.04, -0.11, z + BALL_HEIGHT))
                    ),
                    geoms=[ball],
                    freejoints=[mojo.FreeJoint()],
                ),
            ]
        )
        rings.append(ring)
        balls.append(ball)

    # from well above the planes of the rings, so the holes open up and the lines through them show, and far enough back to see both rows and follow each ball from its start to well below its ring
    # a narrow view from far away, since a wide one stretches the pairs at the edges
    # look_at leaves the picture turned a quarter turn, so the roll turns it back upright
    target = np.array((0, 0, -0.55))
    mojo_model.mjcf.worldbody.cameras.append(
        mojo.Camera(
            name=mojo.CameraName("side"),
            fovy=22,
            pose=mojo.PoseQuat.look_at(
                target=target,
                eye=target + np.array((0, -11.7, 5.49)),
                roll=-90,
            ),
        )
    )

    # room for a recorder larger than the default 640 by 480
    mojo_model.mjcf.visuals.append(
        mojo.Visual(global_=mojo.VisualGlobal(offwidth=1280, offheight=960))
    )

    rings.pop(SPLIT_PLACE)
    its_ball = balls.pop(SPLIT_PLACE)
    mojo_model.user_data = Scene(
        rings=[ring[0] for ring in rings],
        balls=balls,
        split_ring=ring_bodies[SPLIT_PLACE],
        ball=its_ball,
    )
    return mojo_model


# --8<-- [end:model]


def runtime(
    mojo_model: mojo.MojoModel,
    runtime_manager: rt.RuntimeManager,
    state: mojo.MjState,
    *args: Any,
    record: bool = False,
    **kwargs: Any,
) -> mojo.MojoModel:
    """Measures the distance between each ball and its ring as the balls fall through them, and films it when `record` is set."""
    with runtime_manager as rm:
        scene = mojo_model.get_user_data(Scene)

        # --8<-- [start:pair]
        proximities = [
            mojo.utils.Proximity(
                volume_1=ball,
                volume_2=ring,
                dist_max=0.1,
                fine_method=fine_method,
            ).register_to_rm()
            for ball, ring, fine_method in zip(scene.balls, scene.rings, FINE_METHODS)
        ]
        for proximity in proximities:
            proximity.request(channels=["dist", "fromto", "prox_type"])
        # --8<-- [end:pair]

        # --8<-- [start:body]
        # the split ring is a body with a geom for each piece, so the pair is given the body
        split_ring_pair = mojo.utils.Proximity(
            volume_1=scene.ball, volume_2=scene.split_ring, dist_max=0.1
        ).register_to_rm()
        split_ring_pair.request(channels=["dist", "fromto", "prox_type"])
        # --8<-- [end:body]

        if record:
            film(state, proximities, split_ring_pair)

        # dropped from 1 m, each ball is level with its ring at about 0.45 s, and a film runs on to about 0.8 m below it
        while state.data.time < (0.6 if record else 0.45):
            rm.step(state)

        # --8<-- [start:read]
        for proximity in [*proximities, split_ring_pair]:
            distance, _, _, _ = proximity.get_proximity(state)
            error = distance - true_distance(state, proximity)
            name = (
                "CoACD" if proximity is split_ring_pair else proximity.fine_method.name
            )
            print(
                f"{name}: {distance * 100:.2f} cm, error {error * 100:+.2e} cm, {proximity.calc_time * 1000:.2f} ms"
            )
        # --8<-- [end:read]

        # --8<-- [start:coarse]
        # the face to face pair again: the mesh surfaces are only measured once the hulls are within 10 cm, and until then the hulls stand in, out to 60 cm
        staged = mojo.utils.Proximity(
            volume_1=scene.balls[3],
            volume_2=scene.rings[3],
            fine_method=mojo.ProximityType.FACE_TO_FACE,
            dist_max=0.1,
            coarse_method=mojo.ProximityType.CONVEX_HULL,
            coarse_dist_max=0.6,
        )
        distance, _, _, used = staged.get_proximity(state)
        print(f"{used.name}: {distance * 100:.2f} cm")
        # --8<-- [end:coarse]

        # --8<-- [start:stop]
        for proximity in [*proximities, split_ring_pair]:
            proximity.active = False
        # --8<-- [end:stop]

    return mojo_model


# --8<-- [end:example]

VIDEO = Path(__file__).with_name("proximity.mp4")
"""Where the guide's video is written."""


def film(
    state: mojo.MjState,
    proximities: list[mojo.utils.Proximity],
    split_ring_pair: mojo.utils.Proximity,
) -> None:
    """Starts a slow motion film of the run to `VIDEO`, with each pair's line and, above it, the method, the distance it gives in centimeters, how far that is from the true distance, and the time the step's calculation took."""
    pairs = [*proximities]
    pairs.insert(SPLIT_PLACE, split_ring_pair)

    def labels(state: mojo.MjState) -> list[rt.LabelConfig]:
        found: list[rt.LabelConfig] = []
        for index, proximity in enumerate(pairs):
            distance, _, _, used = proximity.get_proximity(state)
            error = distance - true_distance(state, proximity)
            name = (
                "CoACD CONVEX_HULL"
                if proximity is split_ring_pair
                else proximity.fine_method.name
            )
            # a pair further apart than `dist_max` gets the sphere estimate whatever its method
            estimate = used != proximity.fine_method
            x, z = place(index)
            found.append(
                {
                    "text": f"{name}\n{distance * 100:.2f} cm"
                    + (" (estimate)" if estimate else "")
                    + f"\nerror {error * 100:+.2e} cm"
                    + f"\ntime {proximity.calc_time * 1000:.2f} ms",
                    # just above where the ball starts
                    "follow": np.array((x, 0, z + BALL_HEIGHT + 0.2)),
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
        height=960,
        frame_rate=60,
        playback_speed=0.125,
        # a slower film spends more on each frame, which a little less quality than the default 23 makes up for
        quality=25,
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
            kwargs={"record": True, "cad_dir": Path(workdir)},
        ).run()
