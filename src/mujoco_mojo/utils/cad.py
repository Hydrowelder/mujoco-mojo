"""Exact geometry from CAD files through OpenCASCADE, which needs the `cad` extra."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from mujoco_mojo.typing import Mat3, Vec3
from mujoco_mojo.utils.log import get_logger

if TYPE_CHECKING:
    from OCP.TopoDS import TopoDS_Shape

logger = get_logger(__name__)

__all__ = ["bounds", "closest_points", "placed", "read_step", "transformed"]


def read_step(path: Path) -> TopoDS_Shape:
    """The surfaces of every part of a STEP file as one shape, placed where the file puts them, in millimeters whatever unit the file is written in."""
    try:
        from OCP.BRep import BRep_Builder
        from OCP.IFSelect import IFSelect_ReturnStatus
        from OCP.STEPControl import STEPControl_Reader
        from OCP.TopAbs import TopAbs_ShapeEnum
        from OCP.TopExp import TopExp_Explorer
        from OCP.TopoDS import TopoDS_Compound
    except ModuleNotFoundError:
        msg = "The `cadquery-ocp-novtk` package is required to measure CAD shapes. Install with `uv add mujoco-mojo[cad]` or `pip install mujoco-mojo[cad]`"
        logger.exception(msg)
        raise ModuleNotFoundError(msg)

    reader = STEPControl_Reader()
    if (
        reader.ReadFile(str(path)) != IFSelect_ReturnStatus.IFSelect_RetDone
        or reader.TransferRoots() == 0
    ):
        msg = f"Could not read a shape from the CAD file {path}"
        logger.error(msg)
        raise ValueError(msg)
    shape = reader.OneShape()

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
