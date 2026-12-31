# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""The MuJoCo model and data of a run, with the values derived from them."""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import mujoco

if TYPE_CHECKING:
    from mujoco_mojo.mjcf.mujoco_attr.asset_attr.mesh import Mesh
    from mujoco_mojo.stochas import UnitSystem

__all__ = ["MjState"]


@dataclass
class MjState:
    """Pairs MjModel and MjData for passing through runtime methods."""

    model: mujoco.MjModel
    """The compiled MuJoCo model."""
    data: mujoco.MjData
    """The MuJoCo simulation data."""
    us: UnitSystem | None = field(default=None, repr=False, compare=False)
    """Physical unit system declared on the model. Set automatically from `mojo_model.us` at simulation startup. When set, telemetry channels report concrete units (e.g. `"meter"`) instead of abstract Pint dimensions (e.g. `"[length]"`)."""

    model_dir: Path | None = field(default=None, repr=False, compare=False)
    """The folder of the XML file the model was compiled from, which relative asset paths are read from. `None` for a model compiled from text."""

    cad_meshes: dict[str, Mesh] = field(default_factory=dict, repr=False, compare=False)
    """The model's meshes that have a `cad_file`, by name, which the `CAD_TO_CAD` proximity algorithm reads."""

    _rne_post_constraint_fresh: bool = field(
        default=False, init=False, repr=False, compare=False
    )

    _rne_post_constraint_requested: bool = field(
        default=False, init=False, repr=False, compare=False
    )

    _in_rk4_stage: bool = field(default=False, init=False, repr=False, compare=False)

    @property
    def reactions_requested(self) -> bool:
        """Whether `ensure_rne_post_constraint()` has been called since `begin_step()`, that is, whether anything this step reads `cfrc_int`/`cfrc_ext`/`cacc`."""
        return self._rne_post_constraint_requested

    def begin_step(self) -> None:
        """Marks the start of a step: `invalidate_rne_post_constraint()`, and forgets which reads of `cfrc_int`/`cfrc_ext`/`cacc` the last step made."""
        self._rne_post_constraint_fresh = False
        self._rne_post_constraint_requested = False

    @contextmanager
    def rk4_stage(self) -> Generator[None]:
        """Marks that loads are being evaluated inside a stage of an RK4 step, where `data` holds that stage's state but MuJoCo has not yet solved its contacts.

        `cfrc_int`/`cfrc_ext`/`cacc` cannot be computed there, so `ensure_rne_post_constraint()` keeps the values it computed before the step and raises if it has none.
        """
        self._in_rk4_stage = True
        try:
            yield
        finally:
            self._in_rk4_stage = False

    def invalidate_rne_post_constraint(self) -> None:
        """Marks `data.cfrc_int`/`cfrc_ext`/`cacc` as stale, so the next `ensure_rne_post_constraint()` call recomputes them.

        Call this whenever `qpos`/`qvel`/`qacc` change (e.g. before `mj_forward`/`mj_step`), since those quantities are otherwise left holding values computed against the previous state.
        """
        self._rne_post_constraint_fresh = False

    def ensure_rne_post_constraint(self) -> None:
        """Calls `mujoco.mj_rnePostConstraint` if it hasn't already run since the last `invalidate_rne_post_constraint()`, refreshing `data.cfrc_int`/`cfrc_ext`/`cacc`.

        MuJoCo does not populate these via `mj_forward`/`mj_step` alone, only as a side effect of certain sensor types. Accessors that read them (e.g. `Joint.rt_cfrc_int`, `Site.rt_acc`, `Geom.rt_xacc`) call this themselves, and the freshness flag means repeated reads within the same step only pay for the call once.

        Raises:
            RuntimeError: If first read inside a stage of an RK4 step, where the forces cannot be computed.

        """
        self._rne_post_constraint_requested = True
        if not self._rne_post_constraint_fresh:
            if self._in_rk4_stage:
                msg = "The reaction forces (`cfrc_int`, `cfrc_ext`, `cacc`) were first read inside a stage of an RK4 step, where MuJoCo has not solved the contacts yet and cannot compute them. A load that reads them has to read them every time it is evaluated, including at the start of the step, or the model has to use another integrator."
                raise RuntimeError(msg)
            mujoco.mj_rnePostConstraint(self.model, self.data)
            self._rne_post_constraint_fresh = True
