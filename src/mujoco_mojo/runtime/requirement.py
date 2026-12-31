# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""A requirement is a pass/fail check of a trial. `RuntimeManager.requirement` registers one."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import inspect

from pydantic import ConfigDict, model_validator
from stochas.mixins import MetadataMixin

from mujoco_mojo.mj_state import MjState
from mujoco_mojo.mojo_model import MojoModel
from mujoco_mojo.utils.column import Column
from mujoco_mojo.utils.dataframe import MojoDataFrame
from mujoco_mojo.utils.log import get_logger

logger = get_logger(__name__)

__all__ = ["CheckOutcome", "RequirementSpec"]


@dataclass(frozen=True)
class CheckOutcome:
    """What one call of a requirement or metric gave."""

    passed: bool | None
    """Whether it passed, or `None` while undetermined."""

    message: str
    """What the verdict says."""

    value: float | None = None
    """A metric's number, in its unit."""

    note: str = ""
    """What a metric's result records beside its number."""


class RequirementSpec(MetadataMixin):
    """A registered requirement and how its live checks behave. It has the metadata every named value has, such as its `comment`."""

    model_config = ConfigDict(frozen=True, use_attribute_docstrings=True)

    name: str
    """Label of the requirement in results and telemetry."""

    fn: Callable[[MojoModel, MjState, MojoDataFrame | None], Any]
    """The function behind the check."""

    every: int | None = None
    """`None` to check only at the end of the trial, or N to also check live every N steps."""

    terminate_on_fail: bool = False
    """Whether a failed live check ends the trial."""

    terminate_on_pass: bool = False
    """Whether a passed live check ends the trial early as a success."""

    latch_on_fail: bool = True
    """Whether a live failure is final."""

    latch_on_pass: bool = False
    """Whether a live pass is final."""

    post_result: bool = True
    """Whether the live checks are posted to telemetry."""

    use_docstring: bool = True
    """Whether the function's docstring is the `comment` when none is given, as pydantic's `use_attribute_docstrings` makes a field's docstring its description. The Dojo reads it as markdown. Only a function or method has one, not a lambda or a `functools.partial`."""

    column: Column | None = None
    """The telemetry column of the live verdict, or `None` to post none."""

    @model_validator(mode="before")
    @classmethod
    def _comment_from_docstring(cls, data: Any) -> Any:
        if not isinstance(data, dict) or data.get("comment"):
            return data
        fn = data.get("fn")
        if data.get("use_docstring", True) and (
            inspect.isfunction(fn) or inspect.ismethod(fn)
        ):
            if doc := inspect.getdoc(fn):
                return {**data, "comment": doc}
        return data

    @property
    def noun(self) -> str:
        """What to call this in a message."""
        return "requirement"

    @property
    def decides(self) -> bool:
        """Whether this has a pass/fail verdict."""
        return True

    def check(
        self, mojo_model: MojoModel, state: MjState, df: MojoDataFrame | None
    ) -> CheckOutcome:
        """Calls the function. One that raises has failed."""
        try:
            passed, message = self.fn(mojo_model, state, df)
        except Exception as e:
            logger.warning(
                f"Requirement {self.name} raised an exception during its evaluation: {e}"
            )
            return CheckOutcome(False, f"requirement raised {type(e).__name__}: {e}")
        return CheckOutcome(passed, message or "")

    def undetermined_message(self, message: str) -> str:
        """The message of a check that was still undetermined at the end of the trial."""
        return f"undetermined at end of trial ({message})"
