# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""Arrows and lines drawn into a MuJoCo scene."""

from dataclasses import dataclass
from typing import ClassVar, Protocol, runtime_checkable

import mujoco
import numpy as np

from mujoco_mojo.mj_state import MjState
from mujoco_mojo.typing import Vec3, Vec4
from mujoco_mojo.utils.log import get_logger
from mujoco_mojo.utils.utils import norm

logger = get_logger(__name__)

# a line's radius at a width scale of 1, as a share of the model's mean body size
_LINE_RADIUS = 0.01


@runtime_checkable
class Traceable(Protocol):
    """Anything with a world position that can be followed by a `Tracer`, e.g. a `Body`, `Site`, or `Geom`."""

    def rt_pos(self, state: MjState) -> Vec3:
        """The object's position now."""
        ...


@dataclass
class ArrowConfig:
    """An arrow to draw."""

    pos: Vec3
    """World position of the arrow's tail."""

    vec: Vec3
    """The force or torque in the world frame, which sets the arrow's direction and length."""

    color: Vec4
    """RGBA color, each from 0 to 1."""

    is_torque: bool
    """Whether `vec` is a torque, which MuJoCo's torque scale and joint width size, rather than its force scale and force width."""

    length_scale: float = 1.0
    """Extra multiplier applied on top of MuJoCo's native length scaling, for stretching or shrinking this arrow's length independently of the others."""
    width_scale: float = 1.0
    """Extra multiplier applied on top of MuJoCo's native width scaling, for thickening or thinning this arrow's shaft independently of the others."""

    # the arrow head consumes a fixed fraction of the shaft width regardless of length, so a fixed
    # width (e.g. jointwidth) on a short vector renders as a flattened disk rather than an arrow.
    # capping the width relative to the resolved length keeps the head/shaft proportions sane at
    # any magnitude.
    _MAX_WIDTH_TO_LENGTH_RATIO: ClassVar[float] = 0.25

    def fill_geom(self, geom: mujoco.MjvGeom, mj_model: mujoco.MjModel) -> None:
        """Turns `geom` into this arrow. It can be a slot in a scene or a standalone `MjvGeom`, which is what a viewer that keeps its own list of decorative geoms wants."""
        # initialize with default
        mujoco.mjv_initGeom(
            geom=geom,
            type=mujoco.mjtGeom.mjGEOM_ARROW,
            size=np.zeros(3),
            pos=np.zeros(3),
            mat=np.zeros(9),
            rgba=np.asarray(self.color, dtype=np.float32),
        )

        # calculate native scaling
        start, end, width = self.resolve_arrow_coords(mj_model)

        # use connector to solve pos and rot. mat.
        mujoco.mjv_connector(
            geom=geom,
            type=mujoco.mjtGeom.mjGEOM_ARROW,
            width=width,
            from_=start,
            to=end,
        )
        geom.rgba = self.color

    def draw_in_scene(self, mj_model: mujoco.MjModel, scene: mujoco.MjvScene) -> None:
        """Adds the arrow to the scene."""
        if scene.ngeom >= scene.maxgeom:
            logger.warning("Unable to draw arrow due to geom. quantity limit")
            return

        self.fill_geom(scene.geoms[scene.ngeom], mj_model)
        scene.ngeom += 1

    def resolve_arrow_coords(
        self, mj_model: mujoco.MjModel
    ) -> tuple[Vec3, Vec3, float]:
        """Calculates the 'from' and 'to' points and width for an arrow."""
        # calculate native scaling
        v_map = mj_model.vis.map
        v_scale = mj_model.vis.scale
        stat = mj_model.stat

        if self.is_torque:
            mag_scale = v_map.torque
            width = v_scale.jointwidth * stat.meansize
        else:
            mag_scale = v_map.force
            width = v_scale.forcewidth * stat.meansize

        # normalize length by mean body mass, then apply the caller's custom length scale
        scaled_vec = (
            self.vec * (mag_scale / max(stat.meanmass, 1e-6)) * self.length_scale
        )
        start = np.asarray(self.pos)
        end = start + scaled_vec

        # apply the caller's custom width scale, then cap it so a short vector doesn't render as
        # a disk (see _MAX_WIDTH_TO_LENGTH_RATIO)
        length = norm(scaled_vec)
        width = min(width * self.width_scale, length * self._MAX_WIDTH_TO_LENGTH_RATIO)

        return start, end, width


def line_radius(mj_model: mujoco.MjModel, width_scale: float) -> float:
    """The radius of a `LineConfig` at `width_scale`, sized from the model's mean body size as the force arrows are, so it suits any unit system."""
    return _LINE_RADIUS * float(mj_model.stat.meansize) * width_scale


@dataclass
class LineConfig:
    """A line between two points, drawn as a thin cylinder: MuJoCo's flat line has no surface to light, so the browser viewer draws it black."""

    pos1: Vec3
    """World position of one end."""

    pos2: Vec3
    """World position of the other end."""

    color: Vec4
    """RGBA color, each from 0 to 1."""

    width: float
    """Radius in the model's length units, normally from `line_radius`."""

    label: str = ""
    """Text drawn at the middle of the line. MuJoCo keeps its first 99 characters."""

    def fill_geom(self, geom: mujoco.MjvGeom) -> None:
        """Turns `geom` into this line. It can be a slot in a scene or a standalone `MjvGeom`."""
        # initialize with default
        mujoco.mjv_initGeom(
            geom=geom,
            type=mujoco.mjtGeom.mjGEOM_ARROW,
            size=np.zeros(3),
            pos=np.zeros(3),
            mat=np.zeros(9),
            rgba=np.asarray(self.color, dtype=np.float32),
        )

        # use connector to solve pos and rot. mat.
        mujoco.mjv_connector(
            geom=geom,
            type=mujoco.mjtGeom.mjGEOM_CYLINDER,
            width=self.width,
            from_=self.pos1,
            to=self.pos2,
        )
        geom.rgba = self.color
        # a geom's label is drawn at its center, and a longer one is refused
        geom.label = self.label[:99]

    def draw_in_scene(self, scene: mujoco.MjvScene) -> None:
        """Adds the line to the scene."""
        if scene.ngeom >= scene.maxgeom:
            logger.warning("Unable to draw line due to geom. quantity limit")
            return

        self.fill_geom(scene.geoms[scene.ngeom])
        scene.ngeom += 1
