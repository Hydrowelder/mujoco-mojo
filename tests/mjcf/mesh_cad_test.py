# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

import threading
import time
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import pytest

import mujoco_mojo as mojo
from mujoco_mojo.mjcf.dependency_path import DepPath

pytest.importorskip("OCP")

import trimesh
from OCP.BRep import BRep_Builder
from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut, BRepAlgoAPI_Fuse
from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeSphere
from OCP.BRepTools import BRepTools
from OCP.gp import gp_Ax1, gp_Dir, gp_Pnt, gp_Trsf, gp_Vec
from OCP.IGESControl import IGESControl_Writer
from OCP.STEPControl import STEPControl_StepModelType, STEPControl_Writer
from OCP.TopAbs import TopAbs_ShapeEnum
from OCP.TopExp import TopExp_Explorer
from OCP.TopLoc import TopLoc_Location
from OCP.TopoDS import TopoDS_Compound, TopoDS_Shape

# an L far from the file's origin and unlike itself along every axis, so a part that is moved, turned or mirrored cannot pass
L_PROFILE = ((100, 20), (130, 20), (130, 25), (105, 25), (105, 45), (100, 45))
"""Corners of the L in x and z, in millimeters."""

L_CORNERS = np.array([(x, y, z) for x, z in L_PROFILE for y in (50, 60)], dtype=float)
L_VOLUME = 30 * 10 * 5 + 5 * 10 * 20


def write_step(shape: TopoDS_Shape, path: Path) -> Path:
    """Writes `shape`, whose coordinates are millimeters, to a STEP file."""
    writer = STEPControl_Writer()
    writer.Transfer(shape, STEPControl_StepModelType.STEPControl_AsIs)
    writer.Write(str(path))
    return path


def write_iges(shape: TopoDS_Shape, path: Path, unit: str = "MM") -> Path:
    """Writes `shape`, whose coordinates are millimeters, to an IGES file of loose faces."""
    writer = IGESControl_Writer(unit, 0)
    writer.AddShape(shape)
    writer.ComputeModel()
    writer.Write(str(path))
    return path


def l_shape() -> TopoDS_Shape:
    foot = BRepPrimAPI_MakeBox(gp_Pnt(100, 50, 20), 30, 10, 5).Shape()
    leg = BRepPrimAPI_MakeBox(gp_Pnt(100, 50, 25), 5, 10, 20).Shape()
    return BRepAlgoAPI_Fuse(foot, leg).Shape()


@pytest.fixture
def l_part(tmp_path: Path) -> Path:
    return write_step(l_shape(), tmp_path / "l_part.step")


def world_mesh(mesh: mojo.Mesh) -> trimesh.Trimesh:
    """The compiled mesh of a geom at the world's origin, placed where MuJoCo puts it."""
    assert mesh.name
    body = mojo.Body(name=mojo.BodyName("b"), geoms=[mojo.GeomMesh(mesh=mesh.name)])
    model: Any = mojo.Mujoco(
        assets=[mojo.Asset(meshes=[mesh])], worldbody=mojo.WorldBody(bodies=[body])
    ).to_mj_model()

    # MuJoCo re-centers and turns a mesh when it compiles, which the geom's pose puts back
    rotation = np.empty(9)
    mujoco.mju_quat2Mat(rotation, model.geom_quat[0])
    vertices = model.mesh_vert @ rotation.reshape(3, 3).T + model.geom_pos[0]
    return trimesh.Trimesh(vertices, model.mesh_face, process=False)


def assert_has_points(vertices: np.ndarray, points: Iterable[Any], atol: float) -> None:
    for point in points:
        assert np.linalg.norm(vertices - point, axis=1).min() < atol, point


@pytest.mark.parametrize(
    "us",
    [mojo.UnitSystem.si(), mojo.UnitSystem.cgs(), mojo.UnitSystem.ips()],
    ids=["si", "cgs", "ips"],
)
def test_a_part_lands_where_the_cad_file_puts_it_in_the_model_units(
    l_part: Path, us: mojo.UnitSystem
) -> None:
    mm = float(us.millimeter)

    built = world_mesh(mojo.Mesh.new_from_cad(l_part, us=us))

    assert_has_points(built.vertices, L_CORNERS * mm, atol=1e-3 * mm)
    np.testing.assert_allclose(
        built.bounds,
        [L_CORNERS.min(axis=0) * mm, L_CORNERS.max(axis=0) * mm],
        atol=1e-3 * mm,
    )
    # a positive volume of the right size means the surface is closed and faces outward
    assert built.volume == pytest.approx(L_VOLUME * mm**3, rel=1e-4)


def test_save_dir_writes_one_obj_named_after_the_mesh(
    l_part: Path, tmp_path: Path
) -> None:
    save_dir = tmp_path / "meshes"

    mesh = mojo.Mesh.new_from_cad(
        l_part,
        us=mojo.UnitSystem.si(),
        save_dir=save_dir,
        name=mojo.MeshName("bracket"),
    )

    assert mesh.file == save_dir / "bracket.obj"
    assert mesh.vertex is None
    assert list(save_dir.iterdir()) == [save_dir / "bracket.obj"]
    assert_has_points(world_mesh(mesh).vertices, L_CORNERS / 1000, atol=1e-6)


@pytest.mark.parametrize(
    "us", [mojo.UnitSystem.si(), mojo.UnitSystem.cgs()], ids=["si", "cgs"]
)
def test_tolerance_is_in_the_model_units(tmp_path: Path, us: mojo.UnitSystem) -> None:
    path = write_step(BRepPrimAPI_MakeSphere(100).Shape(), tmp_path / "sphere.step")
    radius = 100 * float(us.millimeter)

    faces = []
    for tolerance_mm in (5.0, 0.1):
        tolerance = tolerance_mm * float(us.millimeter)
        built = world_mesh(mojo.Mesh.new_from_cad(path, us=us, tolerance=tolerance))

        sag = radius - np.linalg.norm(built.triangles_center, axis=1).min()
        # the middle of a triangle may sit up to about twice the deflection off
        assert 0 < sag <= 2 * tolerance
        faces.append(len(built.faces))

    assert faces[0] < faces[1]


def test_every_part_of_a_file_keeps_its_place(tmp_path: Path) -> None:
    box = BRepPrimAPI_MakeBox(10, 20, 30).Shape()
    moved = gp_Trsf()
    moved.SetTranslation(gp_Vec(100, 0, 0))
    turned = gp_Trsf()
    turned.SetRotation(gp_Ax1(gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1)), np.pi / 2)

    compound = TopoDS_Compound()
    builder = BRep_Builder()
    builder.MakeCompound(compound)
    for transform in (moved, turned):
        builder.Add(compound, box.Moved(TopLoc_Location(transform)))

    mesh = mojo.Mesh.new_from_cad(
        write_step(compound, tmp_path / "pair.step"), us=mojo.UnitSystem.si()
    )

    assert_has_points(
        world_mesh(mesh).vertices,
        [(0.11, 0.02, 0.03), (-0.02, 0.01, 0.03)],
        atol=1e-6,
    )


@pytest.mark.parametrize("kind", ["inch iges", "iges", "brep", "shape"])
def test_the_other_cad_sources_land_in_the_same_place(
    tmp_path: Path, kind: str
) -> None:
    if kind == "brep":
        source: Path | TopoDS_Shape = tmp_path / "l_part.brep"
        BRepTools.Write_s(l_shape(), str(source))
    elif kind == "shape":
        source = l_shape()
    else:
        unit = "IN" if kind == "inch iges" else "MM"
        source = write_iges(l_shape(), tmp_path / "l_part.igs", unit)

    mesh = mojo.Mesh.new_from_cad(
        source,
        us=mojo.UnitSystem.si(),
        save_dir=tmp_path / "meshes",
        name=mojo.MeshName("bracket"),
    )

    built = world_mesh(mesh)
    assert_has_points(built.vertices, L_CORNERS / 1000, atol=1e-6)
    assert built.volume == pytest.approx(L_VOLUME / 1000**3, rel=1e-4)
    assert mesh.cad_file is not None and mesh.cad_file.is_file()


def test_a_shape_is_kept_as_a_brep_file(tmp_path: Path) -> None:
    mesh = mojo.Mesh.new_from_cad(
        l_shape(),
        us=mojo.UnitSystem.si(),
        save_dir=tmp_path,
        name=mojo.MeshName("bracket"),
    )

    assert mesh.cad_file == tmp_path / "bracket.brep"
    assert sorted(tmp_path.iterdir()) == [
        tmp_path / "bracket.brep",
        tmp_path / "bracket.obj",
    ]


@pytest.mark.parametrize("missing", ["name", "save_dir"])
def test_a_shape_needs_a_name_and_a_save_dir(tmp_path: Path, missing: str) -> None:
    given: Any = {"name": mojo.MeshName("bracket"), "save_dir": tmp_path}
    del given[missing]

    with pytest.raises(ValueError, match="a `name` and a `save_dir`"):
        mojo.Mesh.new_from_cad(l_shape(), us=mojo.UnitSystem.si(), **given)


def test_a_hollow_iges_part_stays_hollow(tmp_path: Path) -> None:
    hollow = BRepAlgoAPI_Cut(
        BRepPrimAPI_MakeBox(10, 20, 30).Shape(),
        BRepPrimAPI_MakeBox(gp_Pnt(2, 2, 2), 6, 16, 26).Shape(),
    ).Shape()

    mesh = mojo.Mesh.new_from_cad(
        write_iges(hollow, tmp_path / "hollow.iges"), us=mojo.UnitSystem.si()
    )

    # the inner faces point into the hollow, which takes its volume off
    assert world_mesh(mesh).volume == pytest.approx(3504 / 1000**3, rel=1e-4)


@pytest.mark.parametrize(
    "faces, holder, warned",
    [
        pytest.param(6, "body", False, id="closed"),
        pytest.param(5, "body", True, id="open"),
        pytest.param(5, "frame", True, id="open, geom in a frame"),
        pytest.param(5, "geom mass", True, id="open, geom mass"),
        pytest.param(5, "inertial", False, id="open, body inertial"),
    ],
)
def test_a_mesh_with_gaps_is_warned_about_where_mujoco_takes_mass_from_it(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    faces: int,
    holder: str,
    warned: bool,
) -> None:
    builder = BRep_Builder()
    shell = TopoDS_Compound()
    builder.MakeCompound(shell)
    explorer = TopExp_Explorer(
        BRepPrimAPI_MakeBox(10, 20, 30).Shape(), TopAbs_ShapeEnum.TopAbs_FACE
    )
    for _ in range(faces):
        builder.Add(shell, explorer.Current())
        explorer.Next()

    mesh = mojo.Mesh.new_from_cad(
        write_step(shell, tmp_path / "part.step"), us=mojo.UnitSystem.si()
    )
    assert mesh.name
    geom = mojo.GeomMesh(mesh=mesh.name, mass=1 if holder == "geom mass" else None)
    body = mojo.Body(
        name=mojo.BodyName("b"),
        geoms=[] if holder == "frame" else [geom],
        frames=[mojo.Frame(geoms=[geom])] if holder == "frame" else [],
        inertial=mojo.Inertial(
            pos=mojo.Pos(pos=np.zeros(3)), mass=1, diaginertia=np.ones(3)
        )
        if holder == "inertial"
        else None,
    )
    model = mojo.Mujoco(
        assets=[mojo.Asset(meshes=[mesh])], worldbody=mojo.WorldBody(bodies=[body])
    )

    model.prep_for_sim(unit_system=mojo.UnitSystem.si())

    assert ("Mesh part: the surface is not watertight" in caplog.text) is warned


def test_coacd_runs_one_at_a_time_and_leaves_only_its_pieces(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    coacd = pytest.importorskip("coacd")
    guard = threading.Lock()
    running = most = 0

    def slow(mesh: Any, **kwargs: Any) -> list[list[np.ndarray]]:
        nonlocal running, most
        with guard:
            running += 1
            most = max(most, running)
        time.sleep(0.05)
        with guard:
            running -= 1
        return [[mesh.vertices, mesh.indices]]

    monkeypatch.setattr(coacd, "run_coacd", slow)
    path = tmp_path / "box.stl"
    trimesh.creation.box().export(path)
    parts = DepPath(tmp_path / "parts")

    with ThreadPoolExecutor(4) as pool:
        list(
            pool.map(lambda _: mojo.Mesh.decompose_mesh(path, save_dir=parts), range(4))
        )

    assert most == 1
    assert list(parts.iterdir()) == [parts / "box_0.stl"]


def test_a_file_that_is_not_cad_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Invalid CAD suffix"):
        mojo.Mesh.new_from_cad(tmp_path / "part.stl", us=mojo.UnitSystem.si())
