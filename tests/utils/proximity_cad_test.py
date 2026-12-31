# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""Tests of `Proximity`'s `CAD_TO_CAD` algorithm."""

from __future__ import annotations

import os
import pickle
import re
import shutil
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import pytest

import mujoco_mojo as mojo

pytest.importorskip("OCP")

from OCP.BRep import BRep_Builder
from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut, BRepAlgoAPI_Fuse
from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge
from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeSphere
from OCP.gp import gp_Pnt
from OCP.IGESControl import IGESControl_Writer
from OCP.STEPControl import STEPControl_StepModelType, STEPControl_Writer
from OCP.TopoDS import TopoDS_Compound, TopoDS_Shape

CAD = mojo.ProximityType.CAD_TO_CAD


def write_step(shape: TopoDS_Shape, path: Path) -> Path:
    """Writes `shape`, whose coordinates are millimeters, to a STEP file."""
    writer = STEPControl_Writer()
    writer.Transfer(shape, STEPControl_StepModelType.STEPControl_AsIs)
    writer.Write(str(path))
    return path


# the foot and the leg of `l_step`, each as its corner and its size in millimeters
L_BOXES = (((100, 50, 20), (30, 10, 5)), ((100, 50, 25), (5, 10, 20)))


@pytest.fixture
def l_step(tmp_path: Path) -> Path:
    """An L far from the file's origin and unlike itself along every axis, so a part that is moved, turned or mirrored cannot pass."""
    foot, leg = (
        BRepPrimAPI_MakeBox(gp_Pnt(*corner), *size).Shape() for corner, size in L_BOXES
    )
    return write_step(BRepAlgoAPI_Fuse(foot, leg).Shape(), tmp_path / "l_part.step")


@pytest.fixture
def ball_step(tmp_path: Path) -> Path:
    """A ball of radius 100 mm."""
    return write_step(BRepPrimAPI_MakeSphere(100).Shape(), tmp_path / "ball.step")


def turn(*quat: float) -> Any:
    return np.array(quat) / np.linalg.norm(quat)


def pair_state(
    mesh_1: mojo.Mesh,
    mesh_2: mojo.Mesh,
    us: mojo.UnitSystem | None,
    apart: tuple[float, float, float],
) -> tuple[mojo.MjState, mojo.GeomMesh, mojo.GeomMesh]:
    """A model with a turned geom of each mesh, the second `apart` from the first."""
    assert mesh_1.name and mesh_2.name
    geom_1 = mojo.GeomMesh(name=mojo.GeomName("g1"), mesh=mesh_1.name)
    geom_2 = mojo.GeomMesh(name=mojo.GeomName("g2"), mesh=mesh_2.name)
    bodies = [
        mojo.Body(
            name=mojo.BodyName("b1"),
            pose=mojo.PoseQuat(quat=turn(0.9, 0.2, -0.3, 0.1)),
            geoms=[geom_1],
        ),
        mojo.Body(
            name=mojo.BodyName("b2"),
            pose=mojo.PoseQuat(pos=np.array(apart), quat=turn(0.8, 0.1, 0.5, 0.2)),
            geoms=[geom_2],
        ),
    ]
    meshes = [mesh_1] if mesh_1 is mesh_2 else [mesh_1, mesh_2]
    mujoco_model = mojo.Mujoco(
        assets=[mojo.Asset(meshes=meshes)], worldbody=mojo.WorldBody(bodies=bodies)
    )
    return mujoco_model.prep_for_sim(unit_system=us), geom_1, geom_2


def pair(volume_1: Any, volume_2: Any, **settings: Any) -> mojo.utils.Proximity:
    settings.setdefault("dist_max", 10_000)
    return mojo.utils.Proximity(
        volume_1=volume_1, volume_2=volume_2, fine_method=CAD, **settings
    )


def face_to_face(
    state: mojo.MjState, volume_1: Any, volume_2: Any
) -> mojo.utils.Proximity:
    return mojo.utils.Proximity(
        volume_1=volume_1,
        volume_2=volume_2,
        dist_max=10_000,
        fine_method=mojo.ProximityType.FACE_TO_FACE,
    )


@pytest.mark.parametrize(
    "us, unit",
    [
        pytest.param(mojo.UnitSystem.si(), 0.001, id="si"),
        pytest.param(mojo.UnitSystem.ips(), 1 / 25.4, id="ips"),
    ],
)
def test_two_balls_match_the_formula(
    ball_step: Path, us: mojo.UnitSystem, unit: float
) -> None:
    mesh = mojo.Mesh.new_from_cad(ball_step, us=us, tolerance=10 * unit)
    state, ball_1, ball_2 = pair_state(mesh, mesh, us, (500 * unit, 0, 0))

    distance, p1, p2, used = pair(ball_1, ball_2).get_proximity(state)

    assert used == CAD
    assert distance == pytest.approx(300 * unit)
    np.testing.assert_allclose(p1, (100 * unit, 0, 0), atol=1e-6)
    np.testing.assert_allclose(p2, (400 * unit, 0, 0), atol=1e-6)


def test_two_bodies_are_measured_by_their_cad_shapes(ball_step: Path) -> None:
    us = mojo.UnitSystem.si()
    mesh = mojo.Mesh.new_from_cad(ball_step, us=us, tolerance=0.01)
    state, *_ = pair_state(mesh, mesh, us, (0.5, 0, 0))

    distance, _, _, used = pair(
        mojo.Body(name=mojo.BodyName("b1")), mojo.Body(name=mojo.BodyName("b2"))
    ).get_proximity(state)

    assert used == CAD
    assert distance == pytest.approx(0.3)


@pytest.mark.parametrize(
    "placement",
    [
        pytest.param({}, id="plain"),
        pytest.param({"scale": np.array((2.0, 3.0, 0.5))}, id="stretched"),
        pytest.param({"scale": np.array((-1.0, 1.0, 1.0))}, id="mirrored"),
        pytest.param(
            {
                "refpos": np.array((0.007, -0.003, 0.011)),
                "refquat": turn(0.8, 0.1, 0.5, 0.2),
                "scale": np.array((2.0, 2.0, 2.0)),
            },
            id="referenced",
        ),
    ],
)
def test_flat_parts_are_placed_where_mujoco_placed_their_meshes(
    l_step: Path, placement: dict[str, Any]
) -> None:
    """A mesh of flat faces is the shape itself, so the distance between the meshes is a measure of where the CAD shapes belong that does not rest on the placement being tested."""
    us = mojo.UnitSystem.si()
    mesh = mojo.Mesh.new_from_cad(l_step, us=us, **placement)
    state, geom_1, geom_2 = pair_state(mesh, mesh, us, (0.5, 0.1, 0.2))

    from_meshes, *_ = face_to_face(state, geom_1, geom_2).get_proximity(state)
    exact, p1, p2, used = pair(geom_1, geom_2).get_proximity(state)

    assert used == CAD
    assert exact == pytest.approx(from_meshes, abs=1e-6)
    assert np.linalg.norm(p2 - p1) == pytest.approx(exact)


def test_a_geom_deep_in_the_body_tree_is_followed(l_step: Path) -> None:
    us = mojo.UnitSystem.si()
    mesh = mojo.Mesh.new_from_cad(l_step, us=us)
    asset = mesh.name
    assert asset

    def body(name: str, **parts: Any) -> mojo.Body:
        return mojo.Body(
            name=mojo.BodyName(name),
            pose=mojo.PoseQuat(
                pos=np.array((0.4, 0.3, 0.2)), quat=turn(0.8, 0.3, -0.1, 0.4)
            ),
            joints=[mojo.Joint(type=mojo.JointType.HINGE)],
            geoms=[mojo.GeomMesh(mesh=asset)],
            **parts,
        )

    deep = mojo.GeomMesh(
        name=mojo.GeomName("deep"),
        mesh=asset,
        pose=mojo.PoseQuat(
            pos=np.array((0.1, 0.2, -0.1)), quat=turn(0.7, 0.1, 0.6, 0.2)
        ),
    )
    child = body("child")
    child.geoms.append(deep)
    fixed = mojo.GeomMesh(name=mojo.GeomName("fixed"), mesh=asset)
    state = mojo.Mujoco(
        assets=[mojo.Asset(meshes=[mesh])],
        worldbody=mojo.WorldBody(geoms=[fixed], bodies=[body("top", bodies=[child])]),
    ).prep_for_sim(unit_system=us)
    state.data.qpos[:] = (1.1, -0.7)
    mujoco.mj_forward(state.model, state.data)

    from_meshes, *_ = face_to_face(state, deep, fixed).get_proximity(state)
    exact, *_ = pair(deep, fixed).get_proximity(state)

    assert exact == pytest.approx(from_meshes, abs=1e-6)


@pytest.mark.parametrize(
    "us",
    [
        pytest.param(mojo.UnitSystem.si(), id="meters"),
        pytest.param(mojo.UnitSystem(length="mm", mass="g"), id="millimeters"),
    ],
)
def test_a_distance_matches_one_worked_out_from_the_authored_numbers(
    l_step: Path, us: mojo.UnitSystem
) -> None:
    """Nothing expected is read back from the compiled model, so a scale, reference pose or pose in the chain that was left out would show."""
    import trimesh

    length = float(us.meter)
    scale = np.array((2.0, -1.0, 0.5))
    refpos = np.array((0.02, -0.01, 0.03)) * length
    refquat = turn(0.9, 0.3, -0.2, 0.1)
    body = mojo.PoseQuat(
        pos=np.array((0.4, 0.3, 0.2)) * length, quat=turn(0.8, 0.3, -0.1, 0.4)
    )
    frame = mojo.PoseQuat(
        pos=np.array((-0.1, 0.25, 0.05)) * length, quat=turn(0.6, -0.5, 0.2, 0.3)
    )
    geom = mojo.PoseQuat(
        pos=np.array((0.05, -0.02, 0.03)) * length, quat=turn(0.7, 0.1, 0.6, 0.2)
    )

    mesh = mojo.Mesh.new_from_cad(
        l_step, us=us, scale=scale, refpos=refpos, refquat=refquat
    )
    assert mesh.name
    fixed = mojo.GeomMesh(name=mojo.GeomName("fixed"), mesh=mesh.name)
    posed = mojo.GeomMesh(name=mojo.GeomName("posed"), mesh=mesh.name, pose=geom)
    inner = mojo.Body(
        name=mojo.BodyName("inner"),
        pose=body,
        frames=[mojo.Frame(pose=frame, geoms=[posed])],
    )
    outer = mojo.Body(name=mojo.BodyName("outer"), pose=body, bodies=[inner])
    state = mojo.Mujoco(
        assets=[mojo.Asset(meshes=[mesh])],
        worldbody=mojo.WorldBody(geoms=[fixed], bodies=[outer]),
    ).prep_for_sim(unit_system=us)

    # MuJoCo takes `refpos` from a vertex, turns it back by `refquat`, then scales it, and the poses apply from the geom outward
    turned_back = trimesh.transformations.quaternion_matrix(refquat)[:3, :3]
    chain = np.eye(4)
    for pose in (body, body, frame, geom):
        step = trimesh.transformations.quaternion_matrix(pose.quat)
        step[:3, 3] = pose.pos
        chain = chain @ step
    # the L is its two boxes, so the distance between two of them is the least between any box of each
    fixed_boxes = trimesh.collision.CollisionManager()
    posed_boxes = trimesh.collision.CollisionManager()
    for index, (corner, size) in enumerate(L_BOXES):
        box = trimesh.creation.box(bounds=np.array((corner, np.add(corner, size))))
        meters = np.asarray(box.vertices) / 1000
        vertices = (meters * length - refpos) @ turned_back * scale
        part = trimesh.Trimesh(vertices, box.faces, process=False)
        fixed_boxes.add_object(str(index), part)
        posed_boxes.add_object(str(index), part, transform=chain)
    expected = fixed_boxes.min_distance_other(posed_boxes)

    exact, *_ = pair(posed, fixed).get_proximity(state)

    assert exact == pytest.approx(expected, abs=1e-5 * length)


def test_a_site_is_measured_as_its_mesh_methods_measure_it(l_step: Path) -> None:
    us = mojo.UnitSystem.si()
    mesh = mojo.Mesh.new_from_cad(l_step, us=us)
    assert mesh.name
    site_1 = mojo.SiteMesh(name=mojo.SiteName("s1"), mesh=mesh.name)
    site_2 = mojo.SiteMesh(
        name=mojo.SiteName("s2"),
        mesh=mesh.name,
        pose=mojo.PoseQuat(pos=np.array((0.5, 0, 0))),
    )
    state = mojo.Mujoco(
        assets=[mojo.Asset(meshes=[mesh])],
        worldbody=mojo.WorldBody(sites=[site_1, site_2]),
    ).prep_for_sim(unit_system=us)

    from_meshes, *_ = face_to_face(state, site_1, site_2).get_proximity(state)
    exact, *_ = pair(site_1, site_2).get_proximity(state)

    assert exact == pytest.approx(from_meshes, abs=1e-6)


def cube(corner: float) -> TopoDS_Shape:
    """A cube 600 mm on a side whose lowest corner is at `corner` along x."""
    return BRepPrimAPI_MakeBox(gp_Pnt(corner, -300, -300), 600, 600, 600).Shape()


def compound(*shapes: TopoDS_Shape) -> TopoDS_Compound:
    builder = BRep_Builder()
    result = TopoDS_Compound()
    builder.MakeCompound(result)
    for shape in shapes:
        builder.Add(result, shape)
    return result


@pytest.mark.parametrize(
    "shape, scale",
    [
        pytest.param(cube(-300), (1.0, 1.0, 1.0), id="solid"),
        pytest.param(cube(-300), (-1.0, 1.0, 1.5), id="mirrored and stretched"),
        pytest.param(
            compound(cube(2000), cube(-300)), (1.0, 1.0, 1.0), id="second of two"
        ),
    ],
)
def test_a_solid_inside_another_is_zero_apart(
    ball_step: Path,
    tmp_path: Path,
    shape: TopoDS_Shape,
    scale: tuple[float, float, float],
) -> None:
    us = mojo.UnitSystem.si()
    ball = mojo.Mesh.new_from_cad(ball_step, us=us, tolerance=0.01)
    box = mojo.Mesh.new_from_cad(
        write_step(shape, tmp_path / "box.step"), us=us, scale=np.array(scale)
    )
    # both bodies are at the world's origin, so the ball and the cube around the file's origin are concentric
    state, ball_geom, box_geom = pair_state(ball, box, us, (0, 0, 0))

    for first, second in ((ball_geom, box_geom), (box_geom, ball_geom)):
        distance, p1, p2, used = pair(first, second).get_proximity(state)

        assert used == CAD
        assert distance == 0
        np.testing.assert_allclose(p1, p2)


def as_source(shape: TopoDS_Shape, kind: str, folder: Path) -> Path | TopoDS_Shape:
    """`shape` as `new_from_cad` takes it: a STEP file, an IGES file of loose faces, or itself."""
    if kind == "step":
        return write_step(shape, folder / "part.step")
    if kind == "iges":
        writer = IGESControl_Writer("MM", 0)
        writer.AddShape(shape)
        writer.ComputeModel()
        writer.Write(str(folder / "part.igs"))
        return folder / "part.igs"
    return shape


@pytest.mark.parametrize("kind", ["step", "iges", "shape"])
def test_a_ball_in_a_hollow_part_is_not_touching_it(
    ball_step: Path, tmp_path: Path, kind: str
) -> None:
    us = mojo.UnitSystem.si()
    hollow = BRepAlgoAPI_Cut(cube(-300), BRepPrimAPI_MakeSphere(200).Shape()).Shape()
    ball = mojo.Mesh.new_from_cad(ball_step, us=us, tolerance=0.01)
    shell = mojo.Mesh.new_from_cad(
        as_source(hollow, kind, tmp_path),
        us=us,
        tolerance=0.01,
        save_dir=tmp_path,
        name=mojo.MeshName("hollow"),
    )
    state, ball_geom, hollow_geom = pair_state(ball, shell, us, (0, 0, 0))

    distance, *_ = pair(ball_geom, hollow_geom).get_proximity(state)

    assert distance == pytest.approx(0.1)


def test_a_ball_inside_a_solid_given_as_a_shape_is_zero_apart(
    ball_step: Path, tmp_path: Path
) -> None:
    us = mojo.UnitSystem.si()
    ball = mojo.Mesh.new_from_cad(ball_step, us=us, tolerance=0.01)
    box = mojo.Mesh.new_from_cad(
        cube(-300), us=us, save_dir=tmp_path, name=mojo.MeshName("box")
    )
    state, ball_geom, box_geom = pair_state(ball, box, us, (0, 0, 0))

    distance, *_ = pair(ball_geom, box_geom).get_proximity(state)

    assert distance == 0


def test_a_loose_line_in_the_file_is_not_part_of_the_shape(tmp_path: Path) -> None:
    """A construction line is not in the mesh, so it must neither be measured to nor count against the file."""
    part = compound(
        BRepPrimAPI_MakeBox(100, 100, 100).Shape(),
        BRepBuilderAPI_MakeEdge(gp_Pnt(200, 0, 0), gp_Pnt(900, 0, 0)).Shape(),
    )
    us = mojo.UnitSystem.si()
    mesh = mojo.Mesh.new_from_cad(write_step(part, tmp_path / "lined.step"), us=us)
    state, geom_1, geom_2 = pair_state(mesh, mesh, us, (1.0, 0, 0))

    from_meshes, *_ = face_to_face(state, geom_1, geom_2).get_proximity(state)
    exact, *_ = pair(geom_1, geom_2).get_proximity(state)

    assert exact == pytest.approx(from_meshes, abs=1e-6)


@pytest.mark.parametrize(
    "apart, expected_type",
    [
        pytest.param(0.25, CAD, id="close"),
        pytest.param(0.6, mojo.ProximityType.CONVEX_HULL, id="hull"),
        pytest.param(5.0, mojo.ProximityType.SPHERE_TO_SPHERE, id="far"),
    ],
)
def test_a_hull_coarse_method_stands_in_until_the_pair_is_close(
    ball_step: Path, apart: float, expected_type: mojo.ProximityType
) -> None:
    us = mojo.UnitSystem.si()
    mesh = mojo.Mesh.new_from_cad(ball_step, us=us, tolerance=0.001)
    state, ball_1, ball_2 = pair_state(mesh, mesh, us, (apart, 0, 0))

    *_, used = pair(
        ball_1,
        ball_2,
        dist_max=0.1,
        coarse_method=mojo.ProximityType.CONVEX_HULL,
        coarse_dist_max=1.0,
    ).get_proximity(state)

    assert used == expected_type


def test_the_shape_is_dropped_before_pickling(ball_step: Path) -> None:
    us = mojo.UnitSystem.si()
    mesh = mojo.Mesh.new_from_cad(ball_step, us=us, tolerance=0.01)
    state, ball_1, ball_2 = pair_state(mesh, mesh, us, (0.5, 0, 0))
    pair(ball_1, ball_2).get_proximity(state)

    ball_1.clear_unpickleable()

    assert pickle.loads(pickle.dumps(ball_1))._cad_shape is None


def test_a_bundled_model_keeps_its_cad_file(ball_step: Path, tmp_path: Path) -> None:
    """The STEP file goes with the other assets and is named from the XML's folder, so the job can be moved and the original file changed or deleted."""
    us = mojo.UnitSystem.si()
    mesh = mojo.Mesh.new_from_cad(
        ball_step, us=us, tolerance=0.01, save_dir=tmp_path / "meshes"
    )
    assert mesh.name
    geom_1 = mojo.GeomMesh(name=mojo.GeomName("g1"), mesh=mesh.name)
    geom_2 = mojo.GeomMesh(
        name=mojo.GeomName("g2"),
        mesh=mesh.name,
        pose=mojo.PoseQuat(pos=np.array((0.5, 0, 0))),
    )
    mujoco_model = mojo.Mujoco(
        assets=[mojo.Asset(meshes=[mesh])],
        worldbody=mojo.WorldBody(geoms=[geom_1, geom_2]),
    )
    job = tmp_path / "job"
    trial = job / "trial"
    trial.mkdir(parents=True)

    mujoco_model.bundle_assets(
        target_dir=job / "assets",
        rel_to_xml=Path(os.path.relpath(job / "assets", trial)),
    )

    assert mesh.cad_file == Path("../assets/ball.step")
    assert (job / "assets" / "ball.step").is_file()

    ball_step.unlink()
    moved = job.rename(tmp_path / "moved")
    shutil.rmtree(tmp_path / "meshes")
    state = mujoco_model.prep_for_sim(
        save_path=moved / "trial" / "model.xml", unit_system=us
    )
    distance, *_ = pair(geom_1, geom_2).get_proximity(state)

    assert distance == pytest.approx(0.3)


@pytest.mark.parametrize(
    "mesh_us, model_us",
    [
        pytest.param(
            mojo.UnitSystem(length="mm", mass="g"), mojo.UnitSystem.si(), id="too big"
        ),
        pytest.param(
            mojo.UnitSystem.si(), mojo.UnitSystem(length="mm", mass="g"), id="too small"
        ),
    ],
)
def test_a_mesh_made_in_other_units_is_refused(
    ball_step: Path, mesh_us: mojo.UnitSystem, model_us: mojo.UnitSystem
) -> None:
    mesh = mojo.Mesh.new_from_cad(ball_step, us=mesh_us)
    state, ball_1, ball_2 = pair_state(mesh, mesh, model_us, (0.5, 0, 0))

    with pytest.raises(ValueError, match="does not match"):
        pair(ball_1, ball_2, dist_max=0).get_proximity(state)


def test_a_file_without_a_unit_is_millimeters_and_scale_corrects_it(
    l_step: Path,
) -> None:
    text = l_step.read_text()
    unitless, found = re.subn(r"GLOBAL_UNIT_ASSIGNED_CONTEXT\s*\(\([^)]*\)\)", "", text)
    assert found
    l_step.write_text(unitless)
    us = mojo.UnitSystem.si()

    mesh = mojo.Mesh.new_from_cad(l_step, us=us, scale=np.array((25.4, 25.4, 25.4)))
    state, geom_1, geom_2 = pair_state(mesh, mesh, us, (5.0, 1.0, 2.0))
    from_meshes, *_ = face_to_face(state, geom_1, geom_2).get_proximity(state)
    exact, *_ = pair(geom_1, geom_2).get_proximity(state)

    assert exact == pytest.approx(from_meshes, abs=1e-5)


def test_a_cad_file_changed_since_it_was_meshed_is_refused(ball_step: Path) -> None:
    us = mojo.UnitSystem.si()
    mesh = mojo.Mesh.new_from_cad(ball_step, us=us, tolerance=0.01)
    state, ball_1, ball_2 = pair_state(mesh, mesh, us, (0.5, 0, 0))
    write_step(BRepPrimAPI_MakeSphere(120).Shape(), ball_step)

    with pytest.raises(ValueError, match="does not match"):
        pair(ball_1, ball_2).get_proximity(state)


@pytest.mark.parametrize(
    "coarse",
    [
        pytest.param({}, id="sphere coarse method"),
        pytest.param(
            {"coarse_method": mojo.ProximityType.CONVEX_HULL, "coarse_dist_max": 1.0},
            id="hull coarse method",
        ),
    ],
)
def test_a_model_without_units_is_refused_on_the_first_measurement(
    ball_step: Path, coarse: dict[str, Any]
) -> None:
    mesh = mojo.Mesh.new_from_cad(ball_step, us=mojo.UnitSystem.si(), tolerance=0.01)
    # far too far apart for the shapes to be needed yet
    state, ball_1, ball_2 = pair_state(mesh, mesh, None, (50, 0, 0))

    with pytest.raises(ValueError, match="unit system"):
        pair(ball_1, ball_2, dist_max=0.1, **coarse).get_proximity(state)


def test_a_missing_cad_file_is_refused(ball_step: Path) -> None:
    us = mojo.UnitSystem.si()
    mesh = mojo.Mesh.new_from_cad(ball_step, us=us, tolerance=0.01)
    state, ball_1, ball_2 = pair_state(mesh, mesh, us, (0.5, 0, 0))
    ball_step.unlink()

    with pytest.raises(ValueError, match="Could not read"):
        pair(ball_1, ball_2).get_proximity(state)


def test_a_mesh_without_a_cad_file_is_refused(ball_step: Path) -> None:
    us = mojo.UnitSystem.si()
    ball = mojo.Mesh.new_from_cad(ball_step, us=us, tolerance=0.01)
    plain = mojo.Mesh(
        name=mojo.MeshName("plain"),
        vertex=np.array(((0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1.0))),
    )
    state, ball_geom, plain_geom = pair_state(ball, plain, us, (5.0, 0, 0))

    with pytest.raises(ValueError, match="mesh plain of g2"):
        pair(ball_geom, plain_geom).get_proximity(state)


def test_a_state_built_by_hand_is_refused(ball_step: Path) -> None:
    """Only `prep_for_sim` knows which CAD file is behind each mesh."""
    us = mojo.UnitSystem.si()
    mesh = mojo.Mesh.new_from_cad(ball_step, us=us, tolerance=0.01)
    state, ball_1, ball_2 = pair_state(mesh, mesh, us, (0.5, 0, 0))

    with pytest.raises(ValueError, match="prep_for_sim"):
        pair(ball_1, ball_2).get_proximity(mojo.MjState(state.model, state.data, us=us))
