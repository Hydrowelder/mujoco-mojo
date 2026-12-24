from __future__ import annotations

from time import perf_counter
from typing import TYPE_CHECKING, Annotated, Any, Literal, Self, cast

import mujoco
import numpy as np
from pydantic import (
    Discriminator,
    Field,
    PrivateAttr,
    Tag,
    field_validator,
    model_validator,
)

from mujoco_mojo.base import MojoBaseModel
from mujoco_mojo.mj_state import MjState
from mujoco_mojo.mjcf.mujoco_attr.body_attr.geom import GeomMesh
from mujoco_mojo.mjcf.mujoco_attr.body_attr.site import SiteMesh
from mujoco_mojo.settings import MujocoMojoSettings, VisualizationSettings
from mujoco_mojo.typing import ProximityType, SignalCategory, Vec3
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
    """
    Distinguishes `GeomMesh` from `SiteMesh` for `Proximityable`'s discriminated union.

    Both classes declare `type: Literal[GeomType.MESH]` - it's the only way either spells "I'm the mesh variant" - so they share the exact same discriminator value, and a plain `Field(discriminator="type")` can't tell them apart: pydantic requires each union member to map to a unique tag, and raises at schema-build time otherwise. This checks the actual Python type instead. Only handles already-constructed instances, matching how `Proximity` is actually used throughout the codebase - direct object construction, never raw dict/JSON validation.

    """
    return "site" if isinstance(v, SiteMesh) else "geom"


Proximityable = Annotated[
    Annotated[GeomMesh, Tag("geom")] | Annotated[SiteMesh, Tag("site")],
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
    """First volume to perform proximity calculations for."""

    volume_2: Proximityable
    """Second volume to perform proximity calculations for."""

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

    _last_t: float = PrivateAttr(default=np.nan)
    _last_p1: Vec3 = PrivateAttr(default_factory=lambda: np.full(3, np.nan))
    _last_p2: Vec3 = PrivateAttr(default_factory=lambda: np.full(3, np.nan))
    _last_dist: float = PrivateAttr(default=np.nan)

    _vis: VisualizationSettings = PrivateAttr(default_factory=VisualizationSettings)
    _vis_loaded: bool = PrivateAttr(default=False)

    _requested: bool = PrivateAttr(default=False)
    _warned_unrequested: bool = PrivateAttr(default=False)

    _last_prox_type: ProximityType | None = PrivateAttr(default=None)
    _calc_time: float = PrivateAttr(default=np.nan)

    @property
    def calc_time(self) -> float:
        """Computer time the latest calculation took, in the model's time unit (seconds if it states none), which a read of the cached result does not change. `nan` until the pair has been calculated."""
        return self._calc_time

    @field_validator("volume_1", "volume_2")
    @classmethod
    def validate_volume_named(cls, v: Proximityable) -> Proximityable:
        if v.name is None:
            msg = "Unable to determine proximity to since volume is unamed"
            logger.error(msg)
            raise ValueError(msg)
        return v

    @model_validator(mode="after")
    def validate_names(self) -> Self:
        if self.volume_1.name == self.volume_2.name:
            msg = "Unable to determine proximity to volume (volume_1 and volume_2 have the same name)"
            logger.error(msg)
            raise ValueError(msg)
        return self

    @model_validator(mode="after")
    def validate_coarse_method(self) -> Self:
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

    def update_last(self, p1: Vec3, p2: Vec3, state: MjState) -> None:
        self._last_t = state.data.time
        self._last_p1 = p1
        self._last_p2 = p2

    def register_to_rm(self, runtime_manager: RuntimeManager | None = None) -> Self:
        from mujoco_mojo.runtime.runtime_manager import RuntimeManager

        (runtime_manager or RuntimeManager.current()).add_proximity(self)
        return self

    def get_sphere_to_sphere_proximity(
        self,
        state: MjState,
    ) -> tuple[float, Vec3, Vec3, bool]:
        """
        Calculates the shortest distance between two volumes using their bounding spheres.

        Args:
            state: The paired MuJoCo model and data instance.

        Returns:
            tuple[float, Vec3, Vec3, bool]: Unsigned (`>= 0`) minimum distance from volume_1 to volume_2, world location of minimum distance on volume_1, world location of minimum distance on volume_2, and if the estimated distance exceeds dist_max.

        """
        # get world orientations and origins
        origin_volume_1 = self.volume_1.rt_pos(state)
        mat_volume_1 = self.volume_1.rt_xmat(state)

        origin_volume_2 = self.volume_2.rt_pos(state)
        mat_volume_2 = self.volume_2.rt_xmat(state)

        if np.isnan(self.volume_1._rad):
            self.volume_1._rad, self.volume_1._local_centroid = (
                self.volume_1.vertex_max_norm(state.model)
            )

        if np.isnan(self.volume_2._rad):
            self.volume_2._rad, self.volume_2._local_centroid = (
                self.volume_2.vertex_max_norm(state.model)
            )

        # shift centers to pre-calculated centroids
        pos_volume_1 = origin_volume_1 + (mat_volume_1 @ self.volume_1._local_centroid)
        pos_volume_2 = origin_volume_2 + (mat_volume_2 @ self.volume_2._local_centroid)

        rad_volume_1 = self.volume_1._rad
        rad_volume_2 = self.volume_2._rad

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

        self.update_last(p1, p2, state)
        return dist, p1, p2, exceeds_dist_max

    def get_convex_hull_proximity(
        self,
        state: MjState,
    ) -> tuple[float, Vec3, Vec3, ProximityType]:
        """
        Calculates the shortest distance between two volumes using their convex hull.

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

        if isinstance(self.volume_1, SiteMesh) or isinstance(self.volume_2, SiteMesh):
            msg = "CONVEX_HULL proximity's narrowphase uses MuJoCo's native mj_geomDistance, which only supports geoms, not sites. Use ProximityType.VERTEX_TO_FACE or FACE_TO_FACE instead for a SiteMesh."
            logger.error(msg)
            raise TypeError(msg)

        # ========== NARROWPHASE ==========
        # temp buffer for MuJoCo's 6-element output [x1,y1,z1, x2,y2,z2]
        mj_fromto = np.zeros(6)
        # MuJoCo gives no points past `distmax`, so it gets one that hulls inside these spheres cannot exceed
        reach = d_est + 2 * (self.volume_1._rad + self.volume_2._rad)
        min_dist = mujoco.mj_geomDistance(
            m=state.model,
            d=state.data,
            geom1=self.volume_1.get_id(state.model),
            geom2=self.volume_2.get_id(state.model),
            distmax=reach,
            fromto=mj_fromto,
        )

        min_dist = max(0.0, min_dist)  # clip from below to zero

        p1 = mj_fromto[:3].copy()
        p2 = mj_fromto[3:6].copy()
        self.update_last(p1, p2, state)
        return min_dist, p1, p2, ProximityType.CONVEX_HULL

    def _hull_coarse_method(
        self,
        state: MjState,
    ) -> tuple[float, Vec3, Vec3, ProximityType] | None:
        """What a `CONVEX_HULL` coarse method gives in place of `fine_method`, or `None` where `fine_method` has to run."""
        if self.coarse_method != ProximityType.CONVEX_HULL:
            return None
        assert self.coarse_dist_max is not None

        # a hull is never further off than the surface inside it, so hulls further apart than `dist_max` rule out a closer surface
        result = self._measure_hull(state, self.coarse_dist_max)
        return result if result[0] > self.dist_max else None

    def get_vertex_to_face_proximity(
        self,
        state: MjState,
    ) -> tuple[float, Vec3, Vec3, ProximityType]:
        """
        Calculates the vertex to face distance using a multi-phase Bounding Volume Hierarchy (BVH) query.

        Phases:
            1. Broad Phase: Sphere-Sphere check (object level).
            2. Mid Phase: BVH Traversal (eliminating triangle groups). No exit here.
            3. Narrow Phase: Point-to-Face proximity.

        Args:
            state: The paired MuJoCo model and data instance.

        Returns:
            tuple[float, Vec3, Vec3, ProximityType]: Unsigned (`>= 0`) minimum distance from volume_1 to volume_2, world location of minimum distance on volume_1, world location of minimum distance on volume_2, and which phase the exit occurred in.

        """
        if self.volume_1._baked_query is None:
            self.volume_1.bake_proximity(state.model, ProximityType.VERTEX_TO_FACE)

        if self.volume_2._baked_query is None:
            self.volume_2.bake_proximity(state.model, ProximityType.VERTEX_TO_FACE)

        assert self.volume_1._baked_query and self.volume_2._baked_query
        assert (
            self.volume_2._local_verts is not None
            and self.volume_2._local_verts is not None
        )

        # ========== BROADPHASE: Sphere-Sphere check ==========
        # find center to center to center distance and return early if broad phase
        d_est, p1, p2, skip = self.get_sphere_to_sphere_proximity(state)
        if skip:
            return d_est, p1, p2, ProximityType.SPHERE_TO_SPHERE

        # ========== COORDINATE TRANSFORMATION ==========
        pos_volume_1 = self.volume_1.rt_pos(state)
        pos_volume_2 = self.volume_2.rt_pos(state)

        mat_volume_1 = self.volume_1.rt_xmat(state)  # already Mat3 (3x3)
        mat_volume_2 = self.volume_2.rt_xmat(state)
        rel_pos = pos_volume_2 - pos_volume_1

        # ========== NARROWPHASE A: Volume_1-Surface vs. Volume_2-Vertices ==========
        # trimesh uses a BVH internall here (Mid-phase) to find closest triangles
        # combine transforms from volume_1 to volume_2: V_local_volume_1 = R_volume_1.T @ (R_volume_2 @ V_local_volume_2 + p_volume_2 - p_volume_1)
        volume_2_v_in_volume_1 = (
            self.volume_2._local_verts @ mat_volume_2.T + rel_pos
        ) @ mat_volume_1
        pts_on_volume_1, dist_a, _ = self.volume_1._baked_query.on_surface(
            volume_2_v_in_volume_1
        )
        idx_a = np.argmin(dist_a)
        min_a = dist_a[idx_a]

        # ========== NARROWPHASE B: Volume_1-Vertices vs. Volume_2-Surface  ==========
        # transform volume_1 vertices into volume_2's local frame
        volume_1_v_in_volume_2 = (
            self.volume_1._local_verts @ mat_volume_1.T - rel_pos
        ) @ mat_volume_2
        pts_on_volume_2, dist_b, _ = self.volume_2._baked_query.on_surface(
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

            self.update_last(p1, p2, state)
            return min_dist, p1, p2, ProximityType.VERTEX_TO_FACE
        else:
            min_dist = float(min_b)

            # pt_on_volume_2 was calculated in volume_2's local frame
            p2 = (pts_on_volume_2[idx_b] @ mat_volume_2.T) + pos_volume_2
            p1 = (volume_1_v_in_volume_2[idx_b] @ mat_volume_2.T) + pos_volume_2

            self.update_last(p1, p2, state)
            return min_dist, p1, p2, ProximityType.VERTEX_TO_FACE

    def get_face_to_face_proximity(
        self,
        state: MjState,
    ) -> tuple[float, Vec3, Vec3, ProximityType]:
        """
        Calculates the face to face distance using a multi-phase Bounding Volume Hierarchy (BVH) query.

        This is more accurate than the vertex to face method, which can miss a nearest point that lies between two edges.

        Phases:
            1. Broad Phase: Sphere-Sphere check (object level).
            2. Mid Phase: BVH Traversal (eliminating triangle groups). No exit here.
            3. Narrow Phase: Face-to-Face proximity.

        Args:
            state: The paired MuJoCo model and data instance.

        Returns:
            tuple[float, Vec3, Vec3, ProximityType]: Unsigned (`>= 0`) minimum distance from volume_1 to volume_2, world location of minimum distance on volume_1, world location of minimum distance on volume_2, and which phase the exit occurred in.

        """
        if self.volume_1._baked_manager is None:
            self.volume_1.bake_proximity(state.model, ProximityType.FACE_TO_FACE)

        if self.volume_2._baked_manager is None:
            self.volume_2.bake_proximity(state.model, ProximityType.FACE_TO_FACE)

        assert self.volume_1._baked_manager and self.volume_2._baked_manager

        # ========== BROADPHASE: Sphere-Sphere check ==========

        # find center to center to center distance and return early if broad phase
        d_est, p1, p2, skip = self.get_sphere_to_sphere_proximity(state)
        if skip:
            return d_est, p1, p2, ProximityType.SPHERE_TO_SPHERE

        # ========== NARROWPHASE ==========
        # set the other transformation relative to volume_1's local frame
        t_volume_1 = np.eye(4)
        t_volume_1[:3, :3] = self.volume_1.rt_xmat(state)
        t_volume_1[:3, 3] = self.volume_1.rt_pos(state)

        t_volume_2 = np.eye(4)
        t_volume_2[:3, :3] = self.volume_2.rt_xmat(state)
        t_volume_2[:3, 3] = self.volume_2.rt_pos(state)

        self.volume_1._baked_manager.set_transform(self.volume_1.name, t_volume_1)
        self.volume_2._baked_manager.set_transform(self.volume_2.name, t_volume_2)

        # CollisionManager returns distance and the two closest points
        result = self.volume_1._baked_manager.min_distance_other(
            self.volume_2._baked_manager, return_data=True
        )
        min_dist = float(result[0])
        min_dist = max(0.0, min_dist)  # clip to zero
        data = result[1]

        assert data
        p1 = data.point(self.volume_1.name)
        p2 = data.point(self.volume_2.name)

        self.update_last(p1, p2, state)
        return min_dist, p1, p2, ProximityType.FACE_TO_FACE

    def _bake_cad(self, state: MjState) -> None:
        """Reads the CAD shapes that are not read yet. This runs on the first measurement, however far apart the pair is, so a missing unit system or a wrong file stops a run at its start."""
        for volume in (self.volume_1, self.volume_2):
            if volume._cad_shape is None:
                volume.bake_cad(state)

    def get_cad_to_cad_proximity(
        self,
        state: MjState,
    ) -> tuple[float, Vec3, Vec3, ProximityType]:
        """
        Calculates the distance between the CAD shapes the two meshes were made from, using OpenCASCADE, which needs the `cad` extra.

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

        """
        self._bake_cad(state)

        # ========== BROADPHASE: Sphere-Sphere check ==========
        d_est, p1, p2, skip = self.get_sphere_to_sphere_proximity(state)
        if skip:
            return d_est, p1, p2, ProximityType.SPHERE_TO_SPHERE

        shapes = []
        for volume in (self.volume_1, self.volume_2):
            assert volume._cad_shape is not None
            shapes.append(
                placed(volume._cad_shape, volume.rt_xmat(state), volume.rt_pos(state))
            )

        # ========== NARROWPHASE ==========
        min_dist, p1, p2 = closest_points(shapes[0], shapes[1])

        self.update_last(p1, p2, state)
        return min_dist, p1, p2, ProximityType.CAD_TO_CAD

    def get_proximity(self, state: MjState) -> tuple[float, Vec3, Vec3, ProximityType]:
        """
        Calculates the shortest distance between two volumes using the specified proximity method.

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

        The result is cached per-timestep (keyed on `state.data.time`), so calling this more than once during the same step (e.g. once from `request()`'s telemetry sampler and again from a user-defined runtime input/Load that reads the same `Proximity` instance) only pays for the underlying calculation once.

        """
        is_cached = (
            self._last_prox_type is not None
            and not np.isnan(self._last_dist)
            and state.data.time == self._last_t
        )
        if is_cached:
            assert self._last_prox_type is not None  # narrows for the type checker
            return self._last_dist, self._last_p1, self._last_p2, self._last_prox_type

        started = perf_counter()
        match self.fine_method:
            case ProximityType.SPHERE_TO_SPHERE:
                d_est, p1, p2, _skip = self.get_sphere_to_sphere_proximity(state)
                result = (d_est, p1, p2, ProximityType.SPHERE_TO_SPHERE)
            case ProximityType.CONVEX_HULL:
                result = self.get_convex_hull_proximity(state)
            case ProximityType.VERTEX_TO_FACE:
                result = self._hull_coarse_method(
                    state
                ) or self.get_vertex_to_face_proximity(state)
            case ProximityType.FACE_TO_FACE:
                result = self._hull_coarse_method(
                    state
                ) or self.get_face_to_face_proximity(state)
            case ProximityType.CAD_TO_CAD:
                self._bake_cad(state)
                result = self._hull_coarse_method(
                    state
                ) or self.get_cad_to_cad_proximity(state)
            case _:
                msg = f"Method for {self.fine_method.name} not implemented."
                logger.error(msg)
                raise NotImplementedError(msg)

        # the coarse method can answer instead, so which method produced the result can change
        # from one call to the next; surface that for performance debugging
        prox_type = result[3]
        if self._last_prox_type is not None and prox_type != self._last_prox_type:
            logger.debug(
                f"Proximity {self.pair_name} switched phase: "
                f"{self._last_prox_type.name} -> {prox_type.name} (t={state.data.time:.4f})"
            )
        self._last_prox_type = prox_type
        self._last_dist = result[0]
        # in the model's time unit, as the distance is in its length unit
        per_second = 1.0 if state.us is None else float(state.us.second)
        self._calc_time = (perf_counter() - started) * per_second
        # _last_t/_last_p1/_last_p2 were already set by update_last() inside whichever
        # method above produced `result`

        return result

    def get_visuals(
        self, state: MjState, signal_manager: SignalManager | None = None
    ) -> LineConfig | None:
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
                f"Proximity {self.pair_name} is being visualized (clearance line) every "
                "step, which runs the same expensive distance calculation as request(), "
                "but request() was never called so nothing is being logged. Call "
                "request() to log it, or set visualize=False to skip the calculation."
            )
            self._warned_unrequested = True

        # get_proximity() caches per-timestep internally, so this is a no-op if
        # request()'s sampler (or some other caller) already computed it this step
        _dist, p1, p2, _prox_type = self.get_proximity(state)

        scale = (
            self.width_scale
            if self.width_scale is not None
            else self._vis.clearance_line_width_scale
        )
        return LineConfig(
            pos1=p1,
            pos2=p2,
            color=Color.rgba_of(self._vis.clearance_line),
            width=line_radius(state.model, scale),
        )

    @property
    def pair_name(self) -> str:
        return f"{self.volume_1.name}_to_{self.volume_2.name}"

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
        """
        Registers specific channels for logging.

        | Channel     | Description                                                            | Type   |
        |:------------|:-----------------------------------------------------------------------|:-------|
        | `dist`      | minimum distance between the volume pair, per the proximity algorithm  | scalar |
        | `fromto`    | world coordinates of the nearest point on each volume                  | xyz    |
        | `prox_type` | the `ProximityType` used to compute `dist` and `fromto`, as an integer | scalar |
        | `calc_time` | computer time the calculation took, in the model's time unit           | scalar |

        `calc_time` differs between runs and machines, and its first sample also covers one-time setup.

        Each channel is posted under `subgroups=(pair_name,)`, where `pair_name` is `f"{volume_1.name}_to_{volume_2.name}"`.

        * A `scalar` is posted as a single value with `attr=channel`.
        * An `xyz` is a cartesian vector without a magnitude component, posted as 3 values (`x`, `y`, `z`). `fromto` posts one `xyz` for each volume in the pair, under `subgroups=(pair_name, "fromto", volume_name)`.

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

        pair_name = self.pair_name
        _prox_attrs = {"dist", "fromto", "prox_type", "calc_time"}
        needs_proximity = bool(set(channels) & _prox_attrs)

        if needs_proximity:
            self._requested = True

        volume_names = (str(self.volume_1.name), str(self.volume_2.name))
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
