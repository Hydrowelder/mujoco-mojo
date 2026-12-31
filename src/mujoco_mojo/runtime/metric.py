# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""A metric is a requirement that also gives a number, with an optional unit. Its verdict comes from optional pass/fail limits. `RuntimeManager.metric` registers one."""

from __future__ import annotations

import json
import math
from collections.abc import Callable
from pathlib import Path

from pydantic import FiniteFloat, field_validator, model_validator

from mujoco_mojo.mj_state import MjState
from mujoco_mojo.mojo_model import MojoModel
from mujoco_mojo.runtime.requirement import CheckOutcome, RequirementSpec
from mujoco_mojo.stochas import UnitDescriptor, UnitSystem, ureg
from mujoco_mojo.typing import Direction
from mujoco_mojo.utils.column import Column
from mujoco_mojo.utils.dataframe import MojoDataFrame
from mujoco_mojo.utils.log import get_logger
from mujoco_mojo.utils.statusing import METRICS_FNAME, MetricResult

type MetricFn = Callable[
    [MojoModel, MjState, MojoDataFrame | None],
    float | tuple[float | None, str] | None,
]
"""A metric measurement. Returns a number in model units, or `None` when there is none to give. It can return `(value, message)` instead, to say something about the number."""

logger = get_logger(__name__)

__all__ = ["MetricFn", "MetricSpec", "load_metrics"]


def load_metrics(
    path: Path, unit_system: UnitSystem | None = None
) -> dict[str, MetricResult]:
    """Reads the metrics a trial saved, keyed by name. Each value is in its metric's `unit`.

    Args:
        path: The trial's folder, or a file in it such as the `telemetry` path an objective is given.
        unit_system: The model's unit system, such as `mojo_model.us`, so that `value * unit` converts back to model units. Only a unit's name is saved, so without it a `unit` cannot convert.

    Returns:
        The results, empty for a trial that saved none.

    """
    folder = path if path.is_dir() else path.parent
    saved = folder / METRICS_FNAME
    if not saved.exists():
        return {}
    metrics: dict[str, MetricResult] = {}
    for entry in json.loads(saved.read_text(encoding="utf-8")):
        result = MetricResult.model_validate(entry)
        if unit_system is not None and result.unit is not None:
            result = result.model_copy(update={"unit": unit_system[result.unit.name]})
        metrics[result.name] = result
    return metrics


class MetricSpec(RequirementSpec):
    """A registered metric."""

    unit: UnitDescriptor | None = None
    """Unit the result is recorded in. `None` records the numbers as they are."""

    lower: FiniteFloat | None = None
    """Least passing value, in model units."""

    upper: FiniteFloat | None = None
    """Greatest passing value, in model units."""

    direction: Direction | None = None
    """Which way is better for this number. It is only recorded, for the Dojo to compare metrics by, and has no effect on the verdict."""

    value_column: Column | None = None
    """The telemetry column of the live number, or `None` to post none."""

    @field_validator("unit")
    @classmethod
    def _unit_parses(cls, v: UnitDescriptor | None) -> UnitDescriptor | None:
        # a result stores its unit by name alone, so the name has to be one Pint can convert from
        if v is not None:
            try:
                ureg.parse_units(v.name)
            except Exception as e:
                raise ValueError(f"Invalid metric unit {v.name!r}: {e}") from e
        return v

    @model_validator(mode="after")
    def _limits_are_ordered(self) -> MetricSpec:
        if (
            self.lower is not None
            and self.upper is not None
            and self.lower > self.upper
        ):
            raise ValueError(
                f"Metric {self.name!r} has a lower limit ({self.lower}) above its upper limit ({self.upper})"
            )
        return self

    @property
    def noun(self) -> str:
        """What messages call this spec."""
        return "metric"

    @property
    def has_limits(self) -> bool:
        """Whether the metric has a pass/fail limit."""
        return self.lower is not None or self.upper is not None

    @property
    def decides(self) -> bool:
        """Whether the metric can pass or fail, which it can with limits."""
        return self.has_limits

    def resolved(self, unit_system: UnitSystem | None) -> MetricSpec:
        """This metric with `unit` converting from `unit_system`, since the descriptor it was given may belong to another."""
        if self.unit is None:
            return self
        unit = self.unit if unit_system is None else unit_system[self.unit.name]
        # raises for a descriptor with no conversion now, and not once the run is over
        float(unit)
        return self.model_copy(update={"unit": unit})

    def _in_unit(self, number: float) -> float:
        if self.unit is None:
            return number
        # a descriptor converts into model units as `scale * x + offset`, so this undoes that
        return (number - self.unit.offset) / float(self.unit)

    def result(
        self, value: float | None, message: str, verdict: bool | None = None
    ) -> MetricResult:
        """The record of `value`, which is already in `unit`, with the limits converted to match."""
        return MetricResult(
            name=self.name,
            value=value,
            unit=self.unit,
            lower=None if self.lower is None else self._in_unit(self.lower),
            upper=None if self.upper is None else self._in_unit(self.upper),
            direction=self.direction,
            comment=self.comment,
            message=message,
            verdict=verdict,
        )

    def check(
        self, mojo_model: MojoModel, state: MjState, df: MojoDataFrame | None
    ) -> CheckOutcome:
        """Calls the function and holds its number to the limits. No number is undetermined, while an exception or a number that is not finite fails."""
        value: float | None = None
        said = ""
        missing = ""
        broken = False
        try:
            given = self.fn(mojo_model, state, df)
            if isinstance(given, tuple):
                given, said = given
                said = str(said)
            if given is None:
                missing = "metric gave no value"
            elif math.isfinite(number := float(given)):
                value = self._in_unit(number)
            else:
                # nan and inf do not survive JSON, so they are kept in words
                missing = f"metric gave {number}"
                broken = True
        except Exception as e:
            logger.warning(
                f"Metric {self.name} raised an exception during its evaluation: {e}"
            )
            said = ""
            missing = f"metric raised {type(e).__name__}: {e}"
            broken = True

        note = said or missing
        if not self.has_limits:
            return CheckOutcome(None, note, value, note)
        result = self.result(value, note)
        passed = False if broken else None if value is None else result.passed
        return CheckOutcome(passed, said or self._describe(result), value, note)

    def undetermined_message(self, message: str) -> str:
        """The message for a metric with no verdict."""
        # the message already says there was no number
        return message

    def _describe(self, result: MetricResult) -> str:
        """A requirement message for a metric that gave none, such as `9.8 inch (must be <= 12 inch)`."""
        unit = "" if result.unit is None else f" {result.unit}"
        limits = " and ".join(
            f"{sign} {limit:g}{unit}"
            for sign, limit in ((">=", result.lower), ("<=", result.upper))
            if limit is not None
        )
        measured = result.message if result.value is None else f"{result.value:g}{unit}"
        return f"{measured} (must be {limits})"
