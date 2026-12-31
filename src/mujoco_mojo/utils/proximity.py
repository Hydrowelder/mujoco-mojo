# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""Measuring the distance between volumes as a simulation runs."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from time import perf_counter
from typing import TYPE_CHECKING, Annotated, Any, Literal, Self, cast

import mujoco
import numpy as np
from pydantic import (
    Discriminator,
    Field,
    PrivateAttr,
    Tag,
    ValidationInfo,
    field_validator,
    model_validator,
)

from mujoco_mojo.base import MojoBaseModel
from mujoco_mojo.mj_state import MjState
from mujoco_mojo.mjcf.mujoco_attr.body import Body
from mujoco_mojo.mjcf.mujoco_attr.body_attr.geom import GeomMesh
from mujoco_mojo.mjcf.mujoco_attr.body_attr.site import SiteMesh
from mujoco_mojo.settings import MujocoMojoSettings, VisualizationSettings
from mujoco_mojo.typing import (
    GeomName,
    MeshName,
    ProximityType,
    SignalCategory,
    Vec3,
)
from mujoco_mojo.utils.cad import closest_points, placed
from mujoco_mojo.utils.color import Color
from mujoco_mojo.utils.column import Column, fan_out
from mujoco_mojo.utils.log import get_logger
from mujoco_mojo.utils.utils import norm
from mujoco_mojo.utils.signal_metadata import (
    ColumnMetadata,
    Dimension,
    MetadataLike,
    MetadataOverrides,
    TransformType,
    dim,
    merge_signal_metadata,
)
from mujoco_mojo.visualization import LineConfig, line_radius

if TYPE_CHECKING:
    from mujoco_mojo.runtime.runtime_manager import RuntimeManager
    from mujoco_mojo.runtime.signal_manager import SignalManager

logger = get_logger(__name__)

__all__ = ["Proximity"]


def _proximityable_discriminator(v: Any) -> str:
    """Distinguishes the members of `Proximityable`'s discriminated union.

    `GeomMesh` and `SiteMesh` both declare `type: Literal[GeomType.MESH]` - it's the only way either spells "I'm the mesh variant" - so they share the exact same discriminator value, and a plain `Field(discriminator="type")` can't tell them apart: pydantic requires each union member to map to a unique tag, and raises at schema-build time otherwise. This checks the actual Python type instead. Only handles already-constructed instances, matching how `Proximity` is actually used throughout the codebase - direct object construction, never raw dict/JSON validation.

    Returns:
        The tag.

    """
    if isinstance(v, Body):
        return "body"
    return "site" if isinstance(v, SiteMesh) else "geom"


Proximityable = Annotated[
    Annotated[GeomMesh, Tag("geom")]
    | Annotated[SiteMesh, Tag("site")]
    | Annotated[Body, Tag("body")],
    Discriminator(_proximityable_discriminator),
]

_REQUEST_CHANNEL_METADATA: dict[str, ColumnMetadata] = {
    "dist": dim(Dimension.LENGTH) | TransformType.SCALAR.metadata,
    "fromto": dim(Dimension.LENGTH) | TransformType.POINT.metadata,
    "prox_type": ColumnMetadata.from_enum(ProximityType)
    | TransformType.SCALAR.metadata,
    "calc_time": dim(Dimension.TIME) | TransformType.SCALAR.metadata,
}


class Proximity(MojoBaseModel):
    """Provide high-precision triangle-level distance queries."""

    volume_1: Proximityable
    """First volume to perform proximity calculations for. A `Body` stands for all the mesh geoms on it, and not for those of its child bodies. The distance is the smallest between a geom of one volume and a geom of the other."""

    volume_2: Proximityable
    """Second volume to perform proximity calculations for, as `volume_1`."""

    dist_max: float
    """How close the volumes have to be before `fine_method` runs, as estimated by a sphere to sphere test. Further apart than this, `coarse_method` gives the distance."""

    fine_method: ProximityType = ProximityType.CONVEX_HULL
    """The method that measures the distance once the volumes are close."""

    coarse_method: Literal[
        ProximityType.SPHERE_TO_SPHERE, ProximityType.CONVEX_HULL
    ] = ProximityType.SPHERE_TO_SPHERE
    """The cheaper method that gives the distance while a pair is too far apart to need `fine_method`. `SPHERE_TO_SPHERE` does so past `dist_max` only. `CONVEX_HULL` also does so while the hulls are more than `dist_max` apart, so `fine_method` only runs once the hulls are that close. It needs `coarse_dist_max`, two geoms, and a `fine_method` of `VERTEX_TO_FACE`, `FACE_TO_FACE` or `CAD_TO_CAD`."""

    coarse_dist_max: float | None = None
    """The cutoff of a `CONVEX_HULL` coarse method, no smaller than `dist_max`. Further apart than this, as estimated by a sphere to sphere test, the sphere to sphere estimate is returned."""

    visualize: bool = True
    """Wheter or not to visualize this proximity in the MuJoCo viewer."""

    active: bool = True
    """Whether this pair is being measured. An inactive pair is not drawn, logged or calculated, so a pair that no longer matters costs nothing. A direct call to `get_proximity` still works."""

    width_scale: float | None = Field(default=None, ge=0)
    """Width multiplier for this pair's clearance line. `None` falls back to `VisualizationSettings.clearance_line_width_scale`."""

    name: str = Field(default="", validate_default=True)
    """What the pair's signals and messages go by. Left empty, it is `<volume_1>_to_<volume_2>`."""

    label: str | Callable[[MjState], str] | None = None
    """Text drawn at the middle of the clearance line, in viewers and videos. A function is called with the `MjState` each time the line is drawn, and returns the text."""

    _last_result: tuple[float, Vec3, Vec3, ProximityType] | None = PrivateAttr(
        default=None
    )
    _last_inputs: tuple[Any, ...] | None = PrivateAttr(default=None)
    """What `_last_result` was measured from."""

    _body_geoms: dict[int, tuple[list[GeomMesh], np.ndarray]] = PrivateAttr(
        default_factory=dict
    )
    """The mesh geoms of a `Body` volume and their ids, keyed by 0 for `volume_1` or 1 for `volume_2`."""

    _geom_pairs: dict[tuple[int, int], Proximity] = PrivateAttr(default_factory=dict)
    """One proximity for each pair of geoms that a `Body` pair has had to measure."""

    _geom_pairs_settings: tuple[Any, ...] | None = PrivateAttr(default=None)
    """The settings `_geom_pairs` were made with."""

    _vis: VisualizationSettings = PrivateAttr(default_factory=VisualizationSettings)
    _vis_loaded: bool = PrivateAttr(default=False)

    _requested: bool = PrivateAttr(default=False)
    _warned_unrequested: bool = PrivateAttr(default=False)

    _calc_time: float = PrivateAttr(default=np.nan)

    @property
    def calc_time(self) -> float:
        """Computer time the latest calculation took, in the model's time unit (seconds if it states none), which a read of the cached result does not change. `nan` until the pair has been calculated."""
        return self._calc_time

    @field_validator("volume_1", "volume_2")
    @classmethod
    def validate_volume_named(cls, v: Proximityable) -> Proximityable:
        """Requires the volume to have a name."""
        if v.name is None:
            msg = "Unable to determine proximity to since volume is unamed"
            logger.error(msg)
            raise ValueError(msg)
        return v

    @field_validator("name")
    @classmethod
    def validate_pair_name(cls, v: str, info: ValidationInfo) -> str:
        """Names the pair after its volumes when no name is given."""
        if not v:
            # the volumes are declared first, so they are here unless one of them was refused
            return "_to_".join(
                str(info.data[side].name)
                for side in ("volume_1", "volume_2")
                if side in info.data
            )
        # the name is a part of each signal's column name, where these two separate the parts
        if "/" in v or ":" in v:
            msg = f"A proximity's `name` cannot contain `/` or `:`, not {v!r}"
            logger.error(msg)
            raise ValueError(msg)
        return v

    @model_validator(mode="after")
    def validate_names(self) -> Self:
        """Rejects a volume measured against itself."""
        # MuJoCo only requires a name to be unique among elements of one kind
        same_kind = type(self.volume_1) is type(self.volume_2)
        if same_kind and self.volume_1.name == self.volume_2.name:
            msg = "Unable to determine proximity to volume (volume_1 and volume_2 have the same name)"
            logger.error(msg)
            raise ValueError(msg)
        return self

    @model_validator(mode="after")
    def validate_coarse_method(self) -> Self:
        """Rejects `coarse_dist_max` without the convex hull method."""
        if self.coarse_method != ProximityType.CONVEX_HULL:
            if self.coarse_dist_max is None:
                return self
            msg = "`coarse_dist_max` only applies to `coarse_method=ProximityType.CONVEX_HULL`"
        elif self.fine_method in (
            ProximityType.SPHERE_TO_SPHERE,
            ProximityType.CONVEX_HULL,
        ):
            msg = f"A CONVEX_HULL coarse method only applies to a `fine_method` of VERTEX_TO_FACE, FACE_TO_FACE or CAD_TO_CAD, not {self.fine_method.name}"
        elif self.coarse_dist_max is None or self.coarse_dist_max < self.dist_max:
            msg = f"A CONVEX_HULL coarse method needs a `coarse_dist_max` of at least `dist_max` ({self.dist_max}), not {self.coarse_dist_max}"
        elif isinstance(self.volume_1, SiteMesh) or isinstance(self.volume_2, SiteMesh):
            msg = "A CONVEX_HULL coarse method only supports geoms, not sites"
        else:
            return self
        logger.error(msg)
        raise ValueError(msg)

    def _settings(self) -> tuple[Any, ...]:
        return (
            self.fine_method,
            self.coarse_method,
            self.dist_max,
            self.coarse_dist_max,
        )

    def _geoms_of(
        self, state: MjState, body: Body, side: int
    ) -> tuple[list[GeomMesh], np.ndarray]:
        """The mesh geoms of `body`, and their ids."""
        if side in self._body_geoms:
            return self._body_geoms[side]

        # the compiled model also has the geoms of frames and unnamed geoms
        model = state.model
        on_body = np.flatnonzero(model.geom_bodyid == body.get_id(model))
        ids = on_body[model.geom_type[on_body] == mujoco.mjtGeom.mjGEOM_MESH]
        if ids.size == 0:
            msg = f"Proximity {self.name} needs body {body.name} to have a mesh geom"
            logger.error(msg)
            raise ValueError(msg)
        if ids.size < on_body.size:
            logger.warning(
                f"Proximity {self.name} only measures mesh geoms, so the other geoms of body {body.name} are left out"
            )

        geoms = []
        for geom_id in ids:
            geom = GeomMesh(
                name=GeomName(model.geom(geom_id).name or f"{body.name}_{geom_id}"),
                mesh=MeshName(model.mesh(model.geom_dataid[geom_id]).name),
            )
            # an unnamed geom cannot be looked up by name
            geom._id_cache = int(geom_id)
            geoms.append(geom)

        logger.info(
            f"Proximity {self.name} measures {', '.join(str(g.name) for g in geoms)} of body {body.name}"
        )
        self._body_geoms[side] = (geoms, ids)
        return self._body_geoms[side]

    def _shapes(self, state: MjState, side: int) -> Sequence[GeomMesh | SiteMesh]:
        """What is measured for one volume: the volume itself, or the geoms of a body."""
        volume = (self.volume_1, self.volume_2)[side]
        if isinstance(volume, Body):
            return self._geoms_of(state, volume, side)[0]
        return [volume]

    def _poses(self, state: MjState, side: int) -> tuple[np.ndarray, np.ndarray]:
        """World positions and rotations of what is measured for one volume, a row for each shape."""
        volume = (self.volume_1, self.volume_2)[side]
        if isinstance(volume, Body):
            ids = self._geoms_of(state, volume, side)[1]
            return state.data.geom_xpos[ids], state.data.geom_xmat[ids]
        return volume.rt_pos(state), volume.rt_xmat(state)

    def _inputs(self, state: MjState) -> tuple[Any, ...]:
        """Everything a distance depends on: where the volumes are, and how they are measured."""
        # not the time, which `mj_step` moves on while the positions are still those from before the step
        # `tobytes` copies, since the positions are views of arrays MuJoCo writes over
        poses = tuple(
            array.tobytes() for side in (0, 1) for array in self._poses(state, side)
        )
        return (poses, *self._settings())

    def _mesh_volumes(self) -> tuple[GeomMesh | SiteMesh, GeomMesh | SiteMesh]:
        """The two volumes, for the methods that measure one mesh against another."""
        if isinstance(self.volume_1, Body) or isinstance(self.volume_2, Body):
            msg = f"Proximity {self.name} has a `Body`, which only `get_proximity` measures"
            logger.error(msg)
            raise TypeError(msg)
        return self.volume_1, self.volume_2

    def register_to_rm(self, runtime_manager: RuntimeManager | None = None) -> Self:
        """Adds the proximity to a runtime manager, the current one by default."""
        from mujoco_mojo.runtime.runtime_manager import RuntimeManager

        (runtime_manager or RuntimeManager.current()).add_proximity(self)
        return self

    def get_sphere_to_sphere_proximity(
        self,
        state: MjState,
    ) -> tuple[float, Vec3, Vec3, bool]:
        """Calculates the shortest distance between two volumes using their bounding spheres.

        Args:
            state: The paired MuJoCo model and data instance.

        Returns:
            tuple[float, Vec3, Vec3, bool]: Unsigned (`>= 0`) minimum distance from volume_1 to volume_2, world location of minimum distance on volume_1, world location of minimum distance on volume_2, and if the estimated distance exceeds dist_max.

        """
        volume_1, volume_2 = self._mesh_volumes()

        # get world orientations and origins
        origin_volume_1 = volume_1.rt_pos(state)
        mat_volume_1 = volume_1.rt_xmat(state)

        origin_volume_2 = volume_2.rt_pos(state)
        mat_volume_2 = volume_2.rt_xmat(state)

        if np.isnan(volume_1._rad):
            volume_1._rad, volume_1._local_centroid = volume_1.vertex_max_norm(
                state.model
            )

        if np.isnan(volume_2._rad):
            volume_2._rad, volume_2._local_centroid = volume_2.vertex_max_norm(
                state.model
            )

        # shift centers to pre-calculated centroids
        pos_volume_1 = origin_volume_1 + (mat_volume_1 @ volume_1._local_centroid)
        pos_volume_2 = origin_volume_2 + (mat_volume_2 @ volume_2._local_centroid)

        rad_volume_1 = volume_1._rad
        rad_volume_2 = volume_2._rad

        vec_volume_1_to_volume_2 = pos_volume_2 - pos_volume_1
        d_centers = norm(vec_volume_1_to_volume_2)
        dist = d_centers - (rad_volume_1 + rad_volume_2)

        dist = max(0.0, dist)  # clip to zero
        exceeds_dist_max = dist > self.dist_max

        if d_centers > 1e-9:
            unit_vec = vec_volume_1_to_volume_2 / d_centers
            p1 = pos_volume_1 + (unit_vec * rad_volume_1)
            p2 = pos_volume_2 - (unit_vec * rad_volume_2)
        else:
            p1 = pos_volume_1
            p2 = pos_volume_2

        return dist, p1, p2, exceeds_dist_max

    def get_convex_hull_proximity(
        self,
        state: MjState,
    ) -> tuple[float, Vec3, Vec3, ProximityType]:
        """Calculates the shortest distance between two volumes using their convex hull.

        Args:
            state: The paired MuJoCo model and data instance.

        Returns:
            tuple[float, Vec3, Vec3, ProximityType]: Unsigned (`>= 0`) minimum distance from volume_1 to volume_2, world location of minimum distance on volume_1, world location of minimum distance on volume_2, and which phase the exit occurred in.

        Raises:
            TypeError: If either volume is a `SiteMesh` and the broadphase sphere-to-sphere check doesn't already resolve the query. The narrowphase below is MuJoCo's native `mj_geomDistance`, which only operates on geoms - it indexes `mjModel`'s geom arrays by geom id, a completely separate namespace from a site's id. Use `ProximityType.VERTEX_TO_FACE` or `FACE_TO_FACE` instead, which compute distance via mojo's own trimesh-based BVH query rather than this native call.

        """
        return self._measure_hull(state, self.dist_max)

    def _measure_hull(
        self,
        state: MjState,
        cutoff: float,
    ) -> tuple[float, Vec3, Vec3, ProximityType]:
        """The convex hull distance, or the sphere-to-sphere estimate where the bounding spheres are further apart than `cutoff`."""
        # ========== BROADPHASE ==========
        d_est, p1, p2, _skip = self.get_sphere_to_sphere_proximity(state)

        if d_est > cutoff:
            return d_est, p1, p2, ProximityType.SPHERE_TO_SPHERE

        volume_1, volume_2 = self._mesh_volumes()
        if isinstance(volume_1, SiteMesh) or isinstance(volume_2, SiteMesh):
            msg = "CONVEX_HULL proximity's narrowphase uses MuJoCo's native mj_geomDistance, which only supports geoms, not sites. Use ProximityType.VERTEX_TO_FACE or FACE_TO_FACE instead for a SiteMesh."
            logger.error(msg)
            raise TypeError(msg)

        # ========== NARROWPHASE ==========
        # temp buffer for MuJoCo's 6-element output [x1,y1,z1, x2,y2,z2]
        mj_fromto = np.zeros(6)
        # MuJoCo gives no points past `distmax`, so it gets one that hulls inside these spheres cannot exceed
        reach = d_est + 2 * (volume_1._rad + volume_2._rad)
        min_dist = mujoco.mj_geomDistance(
            m=state.model,
            d=state.data,
            geom1=volume_1.get_id(state.model),
            geom2=volume_2.get_id(state.model),
            distmax=reach,
            fromto=mj_fromto,
        )

        min_dist = max(0.0, min_dist)  # clip from below to zero

        p1 = mj_fromto[:3].copy()
        p2 = mj_fromto[3:6].copy()
        return min_dist, p1, p2, ProximityType.CONVEX_HULL

    def _hull_coarse_method(
        self,
        state: MjState,
    ) -> tuple[float, Vec3, Vec3, ProximityType] | None:
        """What a `CONVEX_HULL` coarse method gives in place of `fine_method`, or `None` where `fine_method` has to run."""
        if self.coarse_method != ProximityType.CONVEX_HULL:
            return None
        if self.coarse_dist_max is None:
            raise ValueError("The CONVEX_HULL coarse method needs coarse_dist_max")

        # a hull is never further off than the surface inside it, so hulls further apart than `dist_max` rule out a closer surface
        result = self._measure_hull(state, self.coarse_dist_max)
        return result if result[0] > self.dist_max else None

    def get_vertex_to_face_proximity(
        self,
        state: MjState,
    ) -> tuple[float, Vec3, Vec3, ProximityType]:
        """Calculates the vertex to face distance using a multi-phase Bounding Volume Hierarchy (BVH) query.

        Phases:
            1. Broad Phase: Sphere-Sphere check (object level).
            2. Mid Phase: BVH Traversal (eliminating triangle groups). No exit here.
            3. Narrow Phase: Point-to-Face proximity.

        Args:
            state: The paired MuJoCo model and data instance.

        Returns:
            tuple[float, Vec3, Vec3, ProximityType]: Unsigned (`>= 0`) minimum distance from volume_1 to volume_2, world location of minimum distance on volume_1, world location of minimum distance on volume_2, and which phase the exit occurred in.

        Raises:
            RuntimeError: If the volumes are not baked or have no vertices.

        """
        volume_1, volume_2 = self._mesh_volumes()

        if volume_1._baked_query is None:
            volume_1.bake_proximity(state.model, ProximityType.VERTEX_TO_FACE)

        if volume_2._baked_query is None:
            volume_2.bake_proximity(state.model, ProximityType.VERTEX_TO_FACE)

        if not volume_1._baked_query or not volume_2._baked_query:
            raise RuntimeError("The volumes are not baked for vertex to face")
        if volume_1._local_verts is None or volume_2._local_verts is None:
            raise RuntimeError("The volumes have no vertices")

        # ========== BROADPHASE: Sphere-Sphere check ==========
        # find center to center to center distance and return early if broad phase
        d_est, p1, p2, skip = self.get_sphere_to_sphere_proximity(state)
        if skip:
            return d_est, p1, p2, ProximityType.SPHERE_TO_SPHERE

        # ========== COORDINATE TRANSFORMATION ==========
        pos_volume_1 = volume_1.rt_pos(state)
        pos_volume_2 = volume_2.rt_pos(state)

        mat_volume_1 = volume_1.rt_xmat(state)  # already Mat3 (3x3)
        mat_volume_2 = volume_2.rt_xmat(state)
        rel_pos = pos_volume_2 - pos_volume_1

        # ========== NARROWPHASE A: Volume_1-Surface vs. Volume_2-Vertices ==========
        # trimesh uses a BVH internall here (Mid-phase) to find closest triangles
        # combine transforms from volume_1 to volume_2: V_local_volume_1 = R_volume_1.T @ (R_volume_2 @ V_local_volume_2 + p_volume_2 - p_volume_1)
        volume_2_v_in_volume_1 = (
            volume_2._local_verts @ mat_volume_2.T + rel_pos
        ) @ mat_volume_1
        pts_on_volume_1, dist_a, _ = volume_1._baked_query.on_surface(
            volume_2_v_in_volume_1
        )
        idx_a = np.argmin(dist_a)
        min_a = dist_a[idx_a]

        # ========== NARROWPHASE B: Volume_1-Vertices vs. Volume_2-Surface  ==========
        # transform volume_1 vertices into volume_2's local frame
        volume_1_v_in_volume_2 = (
            volume_1._local_verts @ mat_volume_1.T - rel_pos
        ) @ mat_volume_2
        pts_on_volume_2, dist_b, _ = volume_2._baked_query.on_surface(
            volume_1_v_in_volume_2
        )
        idx_b = np.argmin(dist_b)
        min_b = dist_b[idx_b]

        # ========== CLEANUP ==========
        # find global min
        if min_a < min_b:
            min_dist = float(min_a)
            p1 = (pts_on_volume_1[idx_a] @ mat_volume_1.T) + pos_volume_1
            p2 = (volume_2_v_in_volume_1[idx_a] @ mat_volume_1.T) + pos_volume_1

            return min_dist, p1, p2, ProximityType.VERTEX_TO_FACE
        else:
            min_dist = float(min_b)

            # pt_on_volume_2 was calculated in volume_2's local frame
            p2 = (pts_on_volume_2[idx_b] @ mat_volume_2.T) + pos_volume_2
            p1 = (volume_1_v_in_volume_2[idx_b] @ mat_volume_2.T) + pos_volume_2

            return min_dist, p1, p2, ProximityType.VERTEX_TO_FACE

    def get_face_to_face_proximity(
        self,
        state: MjState,
    ) -> tuple[float, Vec3, Vec3, ProximityType]:
        """Calculates the face to face distance using a multi-phase Bounding Volume Hierarchy (BVH) query.

        This is more accurate than the vertex to face method, which can miss a nearest point that lies between two edges.

        Phases:
            1. Broad Phase: Sphere-Sphere check (object level).
            2. Mid Phase: BVH Traversal (eliminating triangle groups). No exit here.
            3. Narrow Phase: Face-to-Face proximity.

        Args:
            state: The paired MuJoCo model and data instance.

        Returns:
            tuple[float, Vec3, Vec3, ProximityType]: Unsigned (`>= 0`) minimum distance from volume_1 to volume_2, world location of minimum distance on volume_1, world location of minimum distance on volume_2, and which phase the exit occurred in.

        Raises:
            RuntimeError: If the volumes are not baked or the query returns no contact data.

        """
        volume_1, volume_2 = self._mesh_volumes()

        if volume_1._baked_manager is None:
            volume_1.bake_proximity(state.model, ProximityType.FACE_TO_FACE)

        if volume_2._baked_manager is None:
            volume_2.bake_proximity(state.model, ProximityType.FACE_TO_FACE)

        if not volume_1._baked_manager or not volume_2._baked_manager:
            raise RuntimeError("The volumes are not baked for face to face")

        # ========== BROADPHASE: Sphere-Sphere check ==========

        # find center to center to center distance and return early if broad phase
        d_est, p1, p2, skip = self.get_sphere_to_sphere_proximity(state)
        if skip:
            return d_est, p1, p2, ProximityType.SPHERE_TO_SPHERE

        # ========== NARROWPHASE ==========
        # set the other transformation relative to volume_1's local frame
        t_volume_1 = np.eye(4)
        t_volume_1[:3, :3] = volume_1.rt_xmat(state)
        t_volume_1[:3, 3] = volume_1.rt_pos(state)

        t_volume_2 = np.eye(4)
        t_volume_2[:3, :3] = volume_2.rt_xmat(state)
        t_volume_2[:3, 3] = volume_2.rt_pos(state)

        volume_1._baked_manager.set_transform(volume_1._manager_key, t_volume_1)
        volume_2._baked_manager.set_transform(volume_2._manager_key, t_volume_2)

        # CollisionManager returns distance and the two closest points
        result = volume_1._baked_manager.min_distance_other(
            volume_2._baked_manager, return_data=True
        )
        min_dist = float(result[0])
        min_dist = max(0.0, min_dist)  # clip to zero
        data = result[1]

        if not data:
            raise RuntimeError("The distance query returned no contact data")
        p1 = data.point(volume_1._manager_key)
        p2 = data.point(volume_2._manager_key)

        return min_dist, p1, p2, ProximityType.FACE_TO_FACE

    def _bake_cad(self, state: MjState) -> None:
        """Reads the CAD shapes that are not read yet. This runs on the first measurement, however far apart the pair is, so a missing unit system or a wrong file stops a run at its start."""
        for side in (0, 1):
            for shape in self._shapes(state, side):
                if shape._cad_shape is None:
                    shape.bake_cad(state)

    def get_cad_to_cad_proximity(
        self,
        state: MjState,
    ) -> tuple[float, Vec3, Vec3, ProximityType]:
        """Calculates the distance between the CAD shapes the two meshes were made from, using OpenCASCADE, which needs the `cad` extra.

        The surfaces are not broken into triangles, so the distance is exact. It costs far more than the mesh methods, and the cost grows with the number of faces on the shapes.

        Phases:
            1. Broad Phase: Sphere-Sphere check (object level), using the meshes.
            2. Narrow Phase: Shape-to-Shape distance.

        Args:
            state: The paired MuJoCo model and data instance.

        Returns:
            tuple[float, Vec3, Vec3, ProximityType]: Unsigned (`>= 0`) minimum distance from volume_1 to volume_2, world location of minimum distance on volume_1, world location of minimum distance on volume_2, and which phase the exit occurred in.

        Raises:
            ValueError: If the model has no unit system, which the CAD file's units are converted to, or a CAD file cannot be read or does not match its mesh.
            RuntimeError: If a volume has no CAD shape.

        """
        self._bake_cad(state)

        # ========== BROADPHASE: Sphere-Sphere check ==========
        d_est, p1, p2, skip = self.get_sphere_to_sphere_proximity(state)
        if skip:
            return d_est, p1, p2, ProximityType.SPHERE_TO_SPHERE

        shapes = []
        for volume in self._mesh_volumes():
            if volume._cad_shape is None:
                raise RuntimeError("A volume has no CAD shape")
            shapes.append(
                placed(volume._cad_shape, volume.rt_xmat(state), volume.rt_pos(state))
            )

        # ========== NARROWPHASE ==========
        min_dist, p1, p2 = closest_points(shapes[0], shapes[1])

        return min_dist, p1, p2, ProximityType.CAD_TO_CAD

    def _measure(self, state: MjState) -> tuple[float, Vec3, Vec3, ProximityType]:
        """The distance between two meshes by `coarse_method` or `fine_method`."""
        match self.fine_method:
            case ProximityType.SPHERE_TO_SPHERE:
                d_est, p1, p2, _skip = self.get_sphere_to_sphere_proximity(state)
                return d_est, p1, p2, ProximityType.SPHERE_TO_SPHERE
            case ProximityType.CONVEX_HULL:
                return self.get_convex_hull_proximity(state)
            case ProximityType.VERTEX_TO_FACE:
                return self._hull_coarse_method(
                    state
                ) or self.get_vertex_to_face_proximity(state)
            case ProximityType.FACE_TO_FACE:
                return self._hull_coarse_method(
                    state
                ) or self.get_face_to_face_proximity(state)
            case ProximityType.CAD_TO_CAD:
                self._bake_cad(state)
                return self._hull_coarse_method(state) or self.get_cad_to_cad_proximity(
                    state
                )
            case _:
                msg = f"Method for {self.fine_method.name} not implemented."
                logger.error(msg)
                raise NotImplementedError(msg)

    def _geom_pair(self, state: MjState, first: int, second: int) -> Proximity:
        """The proximity of one geom of `volume_1` and one of `volume_2`."""
        pair = self._geom_pairs.get((first, second))
        if pair is None:
            pair = Proximity(
                volume_1=self._shapes(state, 0)[first],
                volume_2=self._shapes(state, 1)[second],
                dist_max=self.dist_max,
                fine_method=self.fine_method,
                coarse_method=self.coarse_method,
                coarse_dist_max=self.coarse_dist_max,
            )
            self._geom_pairs[first, second] = pair
        return pair

    def _measure_geom_pairs(
        self, state: MjState
    ) -> tuple[float, Vec3, Vec3, ProximityType]:
        """The smallest distance between a geom of one volume and a geom of the other."""
        if self._geom_pairs_settings != self._settings():
            # a body measured against one of its own geoms would read zero for good
            first_ids, second_ids = (
                {
                    shape.get_id(state.model)
                    for shape in self._shapes(state, side)
                    if isinstance(shape, GeomMesh)
                }
                for side in (0, 1)
            )
            if first_ids & second_ids:
                msg = f"Proximity {self.name} has the same geom in both volumes"
                logger.error(msg)
                raise ValueError(msg)
            self._geom_pairs.clear()
            self._geom_pairs_settings = self._settings()

        # every shape is read on the first measurement, so that a wrong file stops a run at its start
        if self.fine_method == ProximityType.CAD_TO_CAD:
            self._bake_cad(state)

        centers, radii = [], []
        for side in (0, 1):
            shapes = self._shapes(state, side)
            for shape in shapes:
                if np.isnan(shape._rad):
                    shape._rad, shape._local_centroid = shape.vertex_max_norm(
                        state.model
                    )
            positions, rotations = self._poses(state, side)
            centroids = np.array([shape._local_centroid for shape in shapes])
            centers.append(
                positions.reshape(-1, 3)
                + np.einsum("nij,nj->ni", rotations.reshape(-1, 3, 3), centroids)
            )
            radii.append(np.array([shape._rad for shape in shapes]))

        # no method gives less than the distance between the bounding spheres, so pairs are taken nearest spheres first until the rest cannot be nearer
        reach = radii[0][:, None] + radii[1][None, :]
        bounds = np.linalg.norm(centers[0][:, None] - centers[1][None], axis=2) - reach
        # a CAD surface can bulge past its mesh, and so past the sphere, by the meshing tolerance
        if self.fine_method == ProximityType.CAD_TO_CAD:
            bounds -= 0.02 * reach

        best: tuple[float, Vec3, Vec3, ProximityType] | None = None
        for index in np.argsort(bounds, axis=None):
            first, second = divmod(int(index), bounds.shape[1])
            if best is not None and (best[0] == 0 or bounds[first, second] >= best[0]):
                break
            result = self._geom_pair(state, first, second)._measure(state)
            if best is None or result[0] < best[0]:
                best = result

        if best is None:
            raise RuntimeError("There are no geom pairs to measure")
        return best

    def get_proximity(self, state: MjState) -> tuple[float, Vec3, Vec3, ProximityType]:
        """Calculates the shortest distance between two volumes using the specified proximity method.

        This is a general dispatcher method that routes to different proximity calculation methods based on the `fine_method` parameter. Each mode offers different tradeoffs between speed and precision:

        **Modes:**
            - `SPHERE_TO_SPHERE`: Fastest. Uses bounding sphere distance only (broadphase).
            - `CONVEX_HULL`: Fast & accurate. Uses MuJoCo's convex hull-based distance (default).
            - `VERTEX_TO_FACE`: Accurate. Multi-phase BVH with vertex-to-surface queries.
            - `FACE_TO_FACE`: Most accurate of the mesh methods. Full mesh-to-mesh distance calculation.
            - `CAD_TO_CAD`: Exact, and the slowest to run on most shapes. Measures the CAD shapes the meshes were made from.

        **Phases (for non-sphere modes):**
            1. Coarse: a sphere to sphere check, and with a `CONVEX_HULL` `coarse_method` a hull check too, so the next phase only runs once the hulls are within `dist_max`.
            2. Fine: the `fine_method` distance calculation.

        Args:
            state: The paired MuJoCo model and data instance.

        Returns:
            tuple[float, ProximityType]: If fromto=False, returns the unsigned (`>= 0`) minimum distance and which method produced the result.

            tuple[tuple[float, Vec3, Vec3], ProximityType]: If fromto=True, returns the minimum distance, world location of minimum distance on volume_1, world location of minimum distance on volume_2, and which method produced the result.

        The result is kept until either volume moves, or the method or a cutoff changes, so calling this more than once (e.g. from `request()`'s telemetry sampler and again from a runtime that acts on the distance) only pays for the calculation once. A call right after `mj_step` measures the positions from before the step, as `data.xpos` holds, until the next forward pass.

        """
        inputs = self._inputs(state)
        previous = self._last_result
        if previous is not None and inputs == self._last_inputs:
            return previous

        started = perf_counter()
        if isinstance(self.volume_1, Body) or isinstance(self.volume_2, Body):
            result = self._measure_geom_pairs(state)
        else:
            result = self._measure(state)

        # the coarse method can answer instead, so which method produced the result can change
        # from one call to the next; surface that for performance debugging
        prox_type = result[3]
        if previous is not None and prox_type != previous[3]:
            logger.debug(
                f"Proximity {self.name} switched phase: "
                f"{previous[3].name} -> {prox_type.name} (t={state.data.time:.4f})"
            )
        self._last_inputs = inputs
        self._last_result = result
        # in the model's time unit, as the distance is in its length unit
        per_second = 1.0 if state.us is None else float(state.us.second)
        self._calc_time = (perf_counter() - started) * per_second

        return result

    def get_visuals(
        self, state: MjState, signal_manager: SignalManager | None = None
    ) -> LineConfig | None:
        """The line between the closest points, when it is drawn."""
        if not self._vis_loaded:
            self._vis = MujocoMojoSettings().visualization
            self._vis_loaded = True

        if not self.active or not self.visualize or not self._vis.clearance_line:
            return None

        if (
            signal_manager is not None
            and not self._requested
            and not self._warned_unrequested
        ):
            logger.warning(
                f"Proximity {self.name} is being visualized (clearance line), "
                "which runs the same expensive distance calculation as request(), "
                "but request() was never called so nothing is being logged. Call "
                "request() to log it, or set visualize=False to skip the calculation."
            )
            self._warned_unrequested = True

        # get_proximity() keeps its result, so this costs next to nothing if
        # request()'s sampler (or some other caller) already computed it here
        _dist, p1, p2, _prox_type = self.get_proximity(state)

        scale = (
            self.width_scale
            if self.width_scale is not None
            else self._vis.clearance_line_width_scale
        )
        label = self.label or ""
        if not isinstance(label, str):
            label = label(state)
        return LineConfig(
            pos1=p1,
            pos2=p2,
            color=Color.rgba_of(self._vis.clearance_line),
            width=line_radius(state.model, scale),
            label=label,
        )

    def request(
        self,
        signal_manager: SignalManager | None = None,
        channels: list[Literal["dist", "fromto", "prox_type", "calc_time"]]
        | dict[
            Literal["dist", "fromto", "prox_type", "calc_time"], MetadataLike | None
        ] = [
            "dist",
            "prox_type",
        ],
    ) -> None:
        """Registers specific channels for logging.

        | Channel     | Description                                                            | Type   |
        |:------------|:-----------------------------------------------------------------------|:-------|
        | `dist`      | minimum distance between the volume pair, per the proximity algorithm  | scalar |
        | `fromto`    | world coordinates of the nearest point on each volume                  | xyz    |
        | `prox_type` | the `ProximityType` used to compute `dist` and `fromto`, as an integer | scalar |
        | `calc_time` | computer time the calculation took, in the model's time unit           | scalar |

        `calc_time` differs between runs and machines, and its first sample also covers one-time setup.

        Each channel is posted under `subgroups=(name,)`.

        * A `scalar` is posted as a single value with `attr=channel`.
        * An `xyz` is a cartesian vector without a magnitude component, posted as 3 values (`x`, `y`, `z`). `fromto` posts one `xyz` for each volume in the pair, under `subgroups=(name, "fromto", volume_name)`. Two volumes with the same name are told apart by their kind, as in `box_geom` and `box_site`.

        Only the computations required by the requested channels are performed each timestep.

        Each signal is tagged with built-in `dimension`/`unit` metadata for its channel (`dist`/`fromto` as a length, `calc_time` as a time, `prox_type` as dimensionless).

        If `signal_manager` is omitted, the `SignalManager` of the active `RuntimeManager` `with` block is used. If that `RuntimeManager` has no `SignalManager` configured, this is a no-op.

        Args:
            signal_manager: The signal manager to register the sampler with.
            channels: The proximity data channels to log. Pass a list to select channels, or a dict mapping channel name to metadata overrides (or `None`) to select channels and attach per-channel metadata in one step.

        """
        from mujoco_mojo.runtime.signal_manager import resolve_signal_manager

        signal_manager = resolve_signal_manager(signal_manager)
        if signal_manager is None:
            return

        if isinstance(channels, dict):
            _meta = cast("MetadataOverrides", channels)
            channels = list(channels.keys())
        else:
            _meta = {}

        pair_name = self.name
        _prox_attrs = {"dist", "fromto", "prox_type", "calc_time"}
        needs_proximity = bool(set(channels) & _prox_attrs)

        if needs_proximity:
            self._requested = True

        volume_names = (str(self.volume_1.name), str(self.volume_2.name))
        if volume_names[0] == volume_names[1]:
            # their `fromto` columns would otherwise be the same ones
            volume_names = tuple(
                f"{volume.name}_{_proximityable_discriminator(volume)}"
                for volume in (self.volume_1, self.volume_2)
            )
        first, second = volume_names
        descriptions = {
            "dist": f"Minimum distance between volumes {first} and {second}",
            "prox_type": f"Proximity algorithm used to compute the distance between volumes {first} and {second}, as an integer code",
            "calc_time": f"Computer time taken to calculate the distance between volumes {first} and {second}",
        }
        columns: dict[str, tuple[Column, ...]] = {}

        def merged(channel: str, state: MjState, description: str) -> ColumnMetadata:
            builtin = _REQUEST_CHANNEL_METADATA.get(channel)
            if channel == "calc_time" and state.us is None:
                # a computer's time is in seconds, whether or not the model says what its own unit is
                builtin = _REQUEST_CHANNEL_METADATA[channel] | ColumnMetadata(unit="s")
            return merge_signal_metadata(
                builtin,
                channel,
                _meta,
                unit_system=state.us,
                description=description,
            )

        def channel_columns(channel: str, state: MjState) -> tuple[Column, ...]:
            # built on a channel's first sample (its metadata depends on the unit
            # system), then reused: this runs every timestep
            cols = columns.get(channel)
            if cols is None:
                if channel == "fromto":
                    # one x/y/z point per volume in the pair
                    cols = tuple(
                        col
                        for volume in volume_names
                        for col in fan_out(
                            SignalCategory.PROXIMITIES,
                            (pair_name, channel, volume),
                            "xyz",
                            merged(
                                channel,
                                state,
                                f"Position of the nearest point on volume {volume} of pair {pair_name}, in the world frame",
                            ),
                        )
                    )
                else:
                    cols = (
                        Column(
                            category=SignalCategory.PROXIMITIES,
                            subgroups=(pair_name,),
                            attr=channel,
                            metadata=merged(
                                channel, state, descriptions.get(channel, "")
                            ),
                        ),
                    )
                columns[channel] = cols
            return cols

        def sample(state: MjState) -> None:
            if not self.active:
                return

            dist: float = np.nan
            p1: Vec3 = np.zeros(3)
            p2: Vec3 = np.zeros(3)
            prox_type = ProximityType.SPHERE_TO_SPHERE

            if needs_proximity:
                dist, p1, p2, prox_type = self.get_proximity(state)

            for channel in channels:
                match channel:
                    case "dist":
                        (col,) = channel_columns(channel, state)
                        signal_manager.post(dist, col)
                    case "fromto":
                        signal_manager.post_many(
                            (*p1, *p2), channel_columns(channel, state)
                        )
                    case "prox_type":
                        (col,) = channel_columns(channel, state)
                        signal_manager.post(float(prox_type.value), col)
                    case "calc_time":
                        (col,) = channel_columns(channel, state)
                        signal_manager.post(self.calc_time, col)
                    case _:
                        continue

        signal_manager.register_sampler(sample)
