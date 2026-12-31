# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""Exact geometry from CAD files through OpenCASCADE, which needs the `cad` extra."""

from __future__ import annotations

import importlib
import threading
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from mujoco_mojo.base import whole_file
from mujoco_mojo.typing import Mat3, Vec3
from mujoco_mojo.utils.log import get_logger

if TYPE_CHECKING:
    from OCP.TopoDS import TopoDS_Shape

logger = get_logger(__name__)

__all__ = [
    "CAD_SUFFIXES",
    "bounds",
    "closest_points",
    "placed",
    "read_shape",
    "tessellated",
    "transformed",
    "write_brep",
]

CAD_SUFFIXES = (".step", ".stp", ".iges", ".igs", ".brep", ".brp")
"""The endings of the CAD files `read_shape` takes."""

_READER_LOCK = threading.Lock()


def _require_ocp() -> None:
    try:
        importlib.import_module("OCP")
    except ModuleNotFoundError:
        msg = "The `cadquery-ocp-novtk` package is required to use CAD shapes. Install with `uv add mujoco-mojo[cad]` or `pip install mujoco-mojo[cad]`"
        logger.exception(msg)
        raise ModuleNotFoundError(msg)


def read_shape(path: Path) -> TopoDS_Shape:
    """The surfaces of every part of a STEP, IGES or BREP file as one shape, placed where the file puts them, in millimeters. STEP and IGES files are converted from the unit they are written in, and a BREP file records none."""
    _require_ocp()
    from OCP.BRep import BRep_Builder
    from OCP.BRepTools import BRepTools
    from OCP.IFSelect import IFSelect_ReturnStatus
    from OCP.IGESControl import IGESControl_Reader
    from OCP.STEPControl import STEPControl_Reader
    from OCP.TopAbs import TopAbs_ShapeEnum
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS_Compound, TopoDS_Shape

    suffix = path.suffix.lower()
    if suffix not in CAD_SUFFIXES:
        msg = f"Invalid CAD suffix ({path.suffix}) of {path.name}. Must be one of {', '.join(CAD_SUFFIXES)}."
        logger.error(msg)
        raise ValueError(msg)

    # one file at a time, since OpenCASCADE's IGES readers share state and a caller's threads may get here together
    with _READER_LOCK:
        if suffix in (".brep", ".brp"):
            shape = TopoDS_Shape()
            read = BRepTools.Read_s(shape, str(path), BRep_Builder())
        else:
            reader = (
                STEPControl_Reader()
                if suffix in (".step", ".stp")
                else IGESControl_Reader()
            )
            read = (
                reader.ReadFile(str(path)) == IFSelect_ReturnStatus.IFSelect_RetDone
                and reader.TransferRoots() > 0
            )
            shape = reader.OneShape() if read else TopoDS_Shape()
    if not read or shape.IsNull():
        msg = f"Could not read a shape from the CAD file {path}"
        logger.error(msg)
        raise ValueError(msg)

    # loose wires and points, such as construction lines, are left out: a mesh of the file has none, and a distance to one would not be a distance to the part
    surfaces = TopoDS_Compound()
    builder = BRep_Builder()
    builder.MakeCompound(surfaces)
    found = False
    # solids stay whole, which is how a part inside one is told apart, then whatever is in none of them
    for kind, not_in in (
        (TopAbs_ShapeEnum.TopAbs_SOLID, TopAbs_ShapeEnum.TopAbs_SHAPE),
        (TopAbs_ShapeEnum.TopAbs_SHELL, TopAbs_ShapeEnum.TopAbs_SOLID),
        (TopAbs_ShapeEnum.TopAbs_FACE, TopAbs_ShapeEnum.TopAbs_SHELL),
    ):
        explorer = TopExp_Explorer(shape, kind, not_in)
        while explorer.More():
            builder.Add(surfaces, explorer.Current())
            found = True
            explorer.Next()

    if not found:
        msg = f"The CAD file {path} has no surfaces"
        logger.error(msg)
        raise ValueError(msg)
    return surfaces


def write_brep(shape: TopoDS_Shape, path: Path) -> None:
    """Writes `shape` to a BREP file, OpenCASCADE's own format, which keeps it exactly."""
    _require_ocp()
    from OCP.BRepTools import BRepTools

    path.parent.mkdir(parents=True, exist_ok=True)
    with whole_file(path) as draft:
        if not BRepTools.Write_s(shape, str(draft)):
            msg = f"Could not write the shape to {path}"
            logger.error(msg)
            raise ValueError(msg)


def tessellated(shape: TopoDS_Shape, tolerance: float) -> tuple[np.ndarray, np.ndarray]:
    """The vertices and triangles of the faces of `shape`, which follow curved surfaces to within `tolerance` (OpenCASCADE's linear deflection, in the unit of the shape). Each face has vertices of its own, and its triangles face the way it does."""
    from OCP.BRep import BRep_Tool
    from OCP.BRepMesh import BRepMesh_IncrementalMesh
    from OCP.BRepTools import BRepTools
    from OCP.TopAbs import TopAbs_Orientation, TopAbs_ShapeEnum
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopLoc import TopLoc_Location
    from OCP.TopoDS import TopoDS

    # a shape may come with triangles, which would be kept in place of ones to this tolerance
    BRepTools.Clean_s(shape)
    # the angle between neighboring triangles is at most 0.5 radians
    BRepMesh_IncrementalMesh(shape, tolerance, False, 0.5, True)

    vertices: list[tuple[float, float, float]] = []
    faces: list[tuple[int, int, int]] = []
    explorer = TopExp_Explorer(shape, TopAbs_ShapeEnum.TopAbs_FACE)
    while explorer.More():
        face = TopoDS.Face(explorer.Current())
        explorer.Next()
        location = TopLoc_Location()
        triangles = BRep_Tool.Triangulation_s(face, location)
        if triangles is None:
            continue

        transform = location.Transformation()
        # a mirrored face, and one set against its surface, have their triangles the other way around
        flip = (face.Orientation() == TopAbs_Orientation.TopAbs_REVERSED) != (
            transform.IsNegative()
        )
        first = len(vertices)
        vertices.extend(
            triangles.Node(i).Transformed(transform).Coord()
            for i in range(1, triangles.NbNodes() + 1)
        )
        for i in range(1, triangles.NbTriangles() + 1):
            a, b, c = triangles.Triangle(i).Get()
            if flip:
                b, c = c, b
            faces.append((first + a - 1, first + b - 1, first + c - 1))

    return np.array(vertices, dtype=float), np.array(faces, dtype=int)


def bounds(shape: TopoDS_Shape) -> tuple[Vec3, Vec3]:
    """The lowest and highest corner of the box around `shape`, along the axes."""
    from OCP.Bnd import Bnd_Box
    from OCP.BRepBndLib import BRepBndLib

    box = Bnd_Box()
    # from the surfaces themselves, not their triangles or tolerances
    BRepBndLib.AddOptimal_s(shape, box, False, False)
    return np.array(box.CornerMin().Coord()), np.array(box.CornerMax().Coord())


def transformed(shape: TopoDS_Shape, linear: Mat3, offset: Vec3) -> TopoDS_Shape:
    """A copy of `shape` with each point `x` moved to `linear @ x + offset`, where `linear` may rotate, mirror and scale each axis differently."""
    from OCP.BRepBuilderAPI import BRepBuilderAPI_GTransform, BRepBuilderAPI_Transform
    from OCP.gp import gp_GTrsf, gp_Trsf

    matrix = np.column_stack((linear, offset))
    squared = linear.T @ linear

    # an equal scale on every axis keeps planes and cylinders as such, which OpenCASCADE measures far faster than the splines a general transform makes
    if np.allclose(squared, np.eye(3) * squared[0, 0]):
        similarity = gp_Trsf()
        similarity.SetValues(*matrix.ravel().tolist())
        return BRepBuilderAPI_Transform(shape, similarity, True).Shape()

    general = gp_GTrsf()
    for (row, column), value in np.ndenumerate(matrix):
        general.SetValue(row + 1, column + 1, float(value))
    return BRepBuilderAPI_GTransform(shape, general, True).Shape()


def placed(shape: TopoDS_Shape, rotation: Mat3, position: Vec3) -> TopoDS_Shape:
    """`shape` turned by `rotation` and then moved to `position`, without copying its geometry."""
    from OCP.gp import gp_Trsf
    from OCP.TopLoc import TopLoc_Location

    pose = gp_Trsf()
    pose.SetValues(*np.column_stack((rotation, position)).ravel().tolist())
    return shape.Moved(TopLoc_Location(pose))


def _point_inside(outer: TopoDS_Shape, inner: TopoDS_Shape) -> Vec3 | None:
    """A point of a part of `inner` that is within a solid of `outer`, or None. Where their surfaces do not touch, one point tells for the whole part."""
    from OCP.BRep import BRep_Tool
    from OCP.BRepClass3d import BRepClass3d_SolidClassifier
    from OCP.Precision import Precision
    from OCP.TopAbs import TopAbs_ShapeEnum, TopAbs_State
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS, TopoDS_Iterator

    points = []
    parts = TopoDS_Iterator(inner)
    while parts.More():
        vertices = TopExp_Explorer(parts.Value(), TopAbs_ShapeEnum.TopAbs_VERTEX)
        if vertices.More():
            points.append(BRep_Tool.Pnt_s(TopoDS.Vertex(vertices.Current())))
        parts.Next()

    solids = TopExp_Explorer(outer, TopAbs_ShapeEnum.TopAbs_SOLID)
    while solids.More():
        classifier = BRepClass3d_SolidClassifier(solids.Current())
        for point in points:
            classifier.Perform(point, Precision.Confusion_s())
            if classifier.State() == TopAbs_State.TopAbs_IN:
                return np.array(point.Coord())
        solids.Next()
    return None


def closest_points(
    shape_1: TopoDS_Shape, shape_2: TopoDS_Shape
) -> tuple[float, Vec3, Vec3]:
    """The minimum distance between two shapes and the nearest point on each. It is zero where they overlap, or where one solid is inside the other."""
    from OCP.BRepExtrema import BRepExtrema_DistShapeShape

    query = BRepExtrema_DistShapeShape(shape_1, shape_2)
    if not query.IsDone() or query.NbSolution() == 0:
        msg = "OpenCASCADE could not measure the distance between the CAD shapes"
        logger.error(msg)
        raise RuntimeError(msg)

    # OpenCASCADE only looks inside a shape that is a bare solid, and these are compounds of parts
    if query.Value() > 0:
        for outer, inner in ((shape_1, shape_2), (shape_2, shape_1)):
            point = _point_inside(outer, inner)
            if point is not None:
                return 0.0, point, point

    return (
        query.Value(),
        np.array(query.PointOnShape1(1).Coord()),
        np.array(query.PointOnShape2(1).Coord()),
    )
