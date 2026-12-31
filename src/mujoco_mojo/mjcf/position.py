# SPDX-FileCopyrightText: 2021 DeepMind Technologies Limited
# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0
# SPDX-License-Identifier: CC-BY-4.0

"""A position in 3D."""

from __future__ import annotations

from typing import Any, Self

import numpy as np
from numpy.typing import DTypeLike

from mujoco_mojo.mjcf.xml_model import XMLModel
from mujoco_mojo.typing import Vec3
from mujoco_mojo.utils.log import get_logger

logger = get_logger(__name__)

__all__ = ["Pos"]


class Pos(XMLModel):
    """Defines a model for positions."""

    tag = ""

    attributes = ("pos",)

    pos: Vec3 = np.array((0, 0, 0))
    """Position (in (x, y, z))"""

    def __init__(self, pos: Vec3 | None = None, **kwargs: Any) -> None:
        """Allows positional construction, e.g. `Pos(my_vec)` instead of `Pos(pos=my_vec)`."""
        # passing the default on would mark it as set, and a default class could then not give it
        if pos is not None:
            kwargs["pos"] = pos
        super().__init__(**kwargs)

    def with_pos(self, pos: Pos | Vec3 | list[float] | tuple[float, ...]) -> Self:
        """Returns a copy of this object with a new position, keeping all other fields."""
        pos_val = pos.pos if isinstance(pos, Pos) else np.asarray(pos, dtype=float)
        return self.model_copy(update={"pos": pos_val})

    def distance_to(self, other: Pos | Vec3 | list[float] | tuple[float, ...]) -> float:
        """Returns the euclidian distance to another position."""
        return float(np.linalg.norm(self - other))

    def lerp(
        self, other: Pos | Vec3 | list[float] | tuple[float, ...], t: float
    ) -> Pos:
        """Linearly interpolates between this position and another.

        Args:
            other: The target position.
            t: The interpolation factor (0.0 = self, 1.0 = other).

        Returns:
            The interpolated position.

        """
        return self * (1.0 - t) + Pos(np.asarray(other, dtype=float) * t)

    def __eq__(self, other: object) -> bool:
        """Whether both are at the same position."""
        if not isinstance(other, Pos):
            return NotImplemented
        return np.array_equal(self.pos, other.pos)

    def __getitem__(self, key: Any) -> Any:
        """A coordinate or slice of the position."""
        return self.pos[key]

    def __len__(self) -> int:
        """The number of coordinates."""
        return 3

    def _array(self) -> np.ndarray:
        """This position as an array, for the arithmetic below."""
        if not isinstance(self.pos, np.ndarray):
            raise TypeError("pos is not an array")
        return self.pos

    def __add__(self, other: Pos | Vec3 | list[float] | tuple[float, ...]) -> Pos:
        """Adds another position or vecotr to this one."""
        other_val = (
            other.pos if isinstance(other, Pos) else np.asarray(other, dtype=float)
        )
        return Pos(self._array() + other_val)

    def __sub__(self, other: Pos | Vec3 | list[float] | tuple[float, ...]) -> Pos:
        """Subtracts another position or vector from this one."""
        other_val = (
            other.pos if isinstance(other, Pos) else np.asarray(other, dtype=float)
        )
        return Pos(self._array() - other_val)

    def __mul__(self, scalar: float, /) -> Pos:
        """Multiplies the position by a scalar."""
        return Pos(self._array() * scalar)

    def __rmul__(self, scalar: float) -> Pos:
        """Handles scalar * Pos (required for the m1 * p1 logic)."""
        return self.__mul__(scalar)

    def __truediv__(self, scalar: float) -> Pos:
        """Divides the position by a scalar."""
        return Pos(self._array() / scalar)

    def __array__(
        self, dtype: DTypeLike | None = None, copy: bool | None = None
    ) -> np.ndarray:
        """Allows np.asarray(my_pos) to work seamlessly."""
        return np.array(self.pos, dtype=dtype, copy=copy)

    @property
    def x(self) -> float:
        """The x coordinate."""
        return float(self.pos[0])

    @property
    def y(self) -> float:
        """The y coordinate."""
        return float(self.pos[1])

    @property
    def z(self) -> float:
        """The z coordinate."""
        return float(self.pos[2])
