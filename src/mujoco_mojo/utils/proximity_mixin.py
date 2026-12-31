# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""What an object needs to have its distance measured."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

import mujoco
import numpy as np
from pydantic import PrivateAttr

from mujoco_mojo.base import MojoBaseModel
from mujoco_mojo.typing import MatN, ProximityType, Vec3
from mujoco_mojo.utils.log import get_logger

if TYPE_CHECKING:
    from OCP.TopoDS import TopoDS_Shape

    # imported by name: this class has a method called `trimesh`, which inside the class body
    # would hide a `trimesh` module in the annotations below
    from trimesh import Trimesh
    from trimesh.collision import CollisionManager
    from trimesh.proximity import ProximityQuery

    from mujoco_mojo.mj_state import MjState

logger = get_logger(__name__)


class ProximityMixin(MojoBaseModel, ABC):
    """An object with a surface that distances can be measured to."""

    _baked_mesh: Trimesh | None = PrivateAttr(default=None)
    """Internal trimesh representation of the volume."""

    _baked_query: ProximityQuery | None = PrivateAttr(default=None)
    """Pre-computed BVH query object for fast distance lookups."""

    _baked_manager: CollisionManager | None = PrivateAttr(default=None)
    """Collision manager for face to face path."""

    _cad_shape: TopoDS_Shape | None = PrivateAttr(default=None)
    """The CAD shape of the mesh, in the frame of the volume."""

    _local_verts: MatN | None = PrivateAttr(default=None)
    _local_faces: MatN | None = PrivateAttr(default=None)
    _local_centroid: Vec3 = PrivateAttr(default_factory=lambda: np.full(3, np.nan))
    _rad: float = PrivateAttr(default=np.nan)

    @abstractmethod
    def _mesh_dataid(self, mj_model: mujoco.MjModel) -> int:
        """The compiled model's mesh-asset index for this element (`mj_model.geom_dataid` for a `GeomMesh`, `site_dataid` for a `SiteMesh`), or -1 if none is associated."""

    @abstractmethod
    def _proximity_name(self) -> str | None:
        """The element's `name`, which error messages use."""

    @property
    def _manager_key(self) -> str:
        """What a collision manager keys the mesh by. A geom and a site can share a name, so their kind is part of it."""
        return f"{type(self).__name__}:{self._proximity_name()}"

    def vertex_max_norm(self, mj_model: mujoco.MjModel) -> tuple[float, Vec3]:
        """Calculates the tightest sphere that encompasses all vertices, centered at the mesh's bounding box center.

        Returns:
            tuple[float, Vec3]: Tight radius and the local centroid offset.

        Raises:
            TypeError: If the volume has no mesh data.

        """
        if self._local_verts is None:
            mesh_id = self._mesh_dataid(mj_model)
            if mesh_id == -1:
                raise TypeError(
                    f"Volume '{self._proximity_name()}' does not have mesh data."
                )

            adr = mj_model.mesh_vertadr[mesh_id]
            num = mj_model.mesh_vertnum[mesh_id]
            self._local_verts = mj_model.mesh_vert[adr : adr + num].copy()

        # find the centroid of the volume
        v_min = np.asarray(np.min(self._local_verts, axis=0))
        v_max = np.asarray(np.max(self._local_verts, axis=0))
        centroid = (v_min + v_max) / 2

        # find furthest distance reletive to the centroid
        distances = np.linalg.norm(self._local_verts - centroid, axis=1)
        radius = float(np.max(distances))

        return radius, centroid

    @abstractmethod
    def trimesh(self, mj_model: mujoco.MjModel) -> Trimesh:
        """Generates a trimesh object to be used with proximity calculations."""

    def bake_proximity(
        self, mj_model: mujoco.MjModel, proximity_type: ProximityType
    ) -> None:
        """Builds the BVH tree from the comiled MuJoCo mesh data."""
        import trimesh

        # cache bounding radius
        self._rad, self._local_centroid = self.vertex_max_norm(mj_model)

        match proximity_type:
            case ProximityType.SPHERE_TO_SPHERE | ProximityType.CONVEX_HULL:
                return

        self.trimesh(mj_model)
        if (
            not self._baked_mesh
            or self._local_faces is None
            or self._local_verts is None
        ):
            raise RuntimeError("The mesh could not be read from the model")

        match proximity_type:
            case ProximityType.FACE_TO_FACE:
                name = self._proximity_name()
                if not name:
                    msg = "To perform face to face proximity calculations, volume must have a name"
                    logger.error(msg)
                    raise ValueError(msg)
                self._baked_manager = trimesh.collision.CollisionManager()
                self._baked_manager.add_object(self._manager_key, self._baked_mesh)
            case _:
                self._baked_query = trimesh.proximity.ProximityQuery(self._baked_mesh)

        logger.debug(
            f"Baked proximity mesh for {self._proximity_name()} ({len(self._local_faces)} faces)"
        )

    def bake_cad(self, state: MjState) -> None:
        """Reads the CAD file of the volume's mesh and puts the shape where MuJoCo put the mesh, in the frame of the volume.

        Raises:
            ValueError: If the model has no unit system, the mesh has no `cad_file`, or the file cannot be read or does not have the extents of the compiled mesh.

        """
        from mujoco_mojo.utils.cad import bounds, read_shape, transformed

        mj_model = state.model
        mesh_id = self._mesh_dataid(mj_model)
        mesh_name = mj_model.mesh(mesh_id).name
        mesh = state.cad_meshes.get(mesh_name)
        if state.us is None:
            msg = f"CAD_TO_CAD needs the model's unit system (`mojo_model.us`), which the CAD file of {self._proximity_name()} is converted to"
            logger.error(msg)
            raise ValueError(msg)
        if mesh is None or mesh.cad_file is None:
            msg = f"CAD_TO_CAD needs mesh {mesh_name} of {self._proximity_name()} to have a `cad_file` (`Mesh.new_from_cad` sets it), in a state from `prep_for_sim`"
            logger.error(msg)
            raise ValueError(msg)

        # a bundled model names the file from the folder of its XML, as it does the meshes
        path = (
            mesh.cad_file
            if state.model_dir is None
            else state.model_dir / mesh.cad_file
        )

        def rotation(quat: np.ndarray) -> np.ndarray:
            mat = np.empty(9)
            mujoco.mju_quat2Mat(mat, quat / np.linalg.norm(quat))
            return mat.reshape(3, 3)

        # MuJoCo takes `refpos` from a vertex, turns it back by `refquat`, scales it, and then centers and turns the mesh by `mesh_pos` and `mesh_quat`
        to_centered = rotation(mj_model.mesh_quat[mesh_id]).T
        linear = (
            to_centered
            @ np.diag(mj_model.mesh_scale[mesh_id])
            @ rotation(np.asarray(mesh.refquat, dtype=float)).T
        )
        offset = -(linear @ mesh.refpos) - to_centered @ mj_model.mesh_pos[mesh_id]

        shape = transformed(
            read_shape(path), linear * float(state.us.millimeter), offset
        )

        # a mesh made from the shape has its extents to within the meshing tolerance. A file that was changed since, or a mesh made in another unit, does not
        adr = mj_model.mesh_vertadr[mesh_id]
        vertices = mj_model.mesh_vert[adr : adr + mj_model.mesh_vertnum[mesh_id]]
        lower, upper = bounds(shape)
        gap = max(
            np.abs(vertices.min(axis=0) - lower).max(),
            np.abs(vertices.max(axis=0) - upper).max(),
        )
        size = np.linalg.norm(upper - lower)
        if gap > 0.02 * size:
            msg = f"The CAD file {path} does not match mesh {mesh.name} of {self._proximity_name()}: their extents differ by {gap:.3g}, on a shape {size:.3g} across. Check that `new_from_cad` was given the model's unit system and that the file has not changed since."
            logger.error(msg)
            raise ValueError(msg)

        self._cad_shape = shape
        logger.debug(f"Read the CAD shape of {self._proximity_name()}")

    def clear_unpickleable(self) -> None:
        """Clear the collision managers and other unpicklable objects.

        This should be called before serializing/pickling the self for multiprocessing.
        """
        self._baked_manager = None
        self._baked_query = None
        self._baked_mesh = None
        self._cad_shape = None
