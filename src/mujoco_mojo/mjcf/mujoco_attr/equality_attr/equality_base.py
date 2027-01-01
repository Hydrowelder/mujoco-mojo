# SPDX-FileCopyrightText: 2021 DeepMind Technologies Limited
# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0
# SPDX-License-Identifier: CC-BY-4.0

"""What every equality constraint has in common."""

from abc import ABC
from collections.abc import Mapping
from typing import ClassVar

import mujoco

from pydantic import Field

from mujoco_mojo.mj_state import MjState
from mujoco_mojo.mjcf.defaults import SOLIMP_DEFAULT, SOLREF_DEFAULT
from mujoco_mojo.mjcf.xml_model import XMLModel
from mujoco_mojo.typing import EqualityName, PartialVec2, PartialVec5


class EqualityBase(XMLModel, ABC):
    """The base of the equality constraints."""

    tag = ""

    attributes = ("name", "class_", "active", "solref", "solimp")

    _mjt_obj: ClassVar[mujoco.mjtObj | None] = mujoco.mjtObj.mjOBJ_EQUALITY

    name: EqualityName | None = Field(default=None, strict=True)
    """Name of the equality constraint."""

    class_: str | None = None
    """Defaults class for setting unspecified attributes."""

    active: bool = True
    """If this attribute is set to "true", the constraint is active and the constraint solver will try to enforce it. The field mjModel.eq_active0 corresponds to this value, and is used to initialize mjData.eq_active, which is user-settable at runtime."""

    solref: PartialVec2 = SOLREF_DEFAULT
    """Constraint solver parameters for equality constraint simulation. See Solver parameters."""

    solimp: PartialVec5 = SOLIMP_DEFAULT
    """Constraint solver parameters for equality constraint simulation. See Solver parameters."""

    @classmethod
    def _xml_variant(cls, attrs: Mapping[str, str]) -> object:
        # a connect or a weld joins either two sites or two bodies
        return "site" if "site1" in attrs else "body"

    def set_active(self, mj_state: MjState, active: bool) -> None:
        """Sets the runtime activation state of the equality constraint.

        Args:
            mj_state: The paired MuJoCo model and data instance.
            active: True to enable the constraint, False to disable it.

        """
        eq_id = self.get_id(mj_state.model)
        mj_state.data.eq_active[eq_id] = 1 if active else 0
        self.active = active

    def enable(self, mj_state: MjState) -> None:
        """Convenience method to enable the constraint at runtime."""
        self.set_active(mj_state, True)

    def disable(self, mj_state: MjState) -> None:
        """Convenience method to disable the constraint at runtime."""
        self.set_active(mj_state, False)

    def is_active(self, mj_state: MjState) -> bool:
        """Returns the current runtime activation state."""
        eq_id = self.get_id(mj_state.model)
        return bool(mj_state.data.eq_active[eq_id])
