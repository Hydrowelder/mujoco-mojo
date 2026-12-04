"""A metric is a number measured at the end of a trial, with an optional unit and optional pass/fail limits. `RuntimeManager.metric` registers one."""

from __future__ import annotations

import math
from collections.abc import Callable

from pydantic import (
    BaseModel,
    ConfigDict,
    FiniteFloat,
    field_validator,
    model_validator,
)

from mujoco_mojo.mj_state import MjState
from mujoco_mojo.mojo_model import MojoModel
from mujoco_mojo.stochas import UnitDescriptor, UnitSystem, ureg
from mujoco_mojo.utils.dataframe import MojoDataFrame
from mujoco_mojo.utils.log import get_logger
from mujoco_mojo.utils.statusing import MetricResult, RequirementResult

type MetricFn = Callable[
    [MojoModel, MjState, MojoDataFrame | None],
    float | tuple[float | None, str] | None,
]
"""A metric measurement. Returns a number in model units, or `None` when the trial has none to give. It can return `(value, message)` instead, to say something about the number."""

logger = get_logger(__name__)

__all__ = ["MetricFn", "MetricSpec"]


class MetricSpec(BaseModel):
    """A registered metric."""

    model_config = ConfigDict(frozen=True, use_attribute_docstrings=True)

    name: str
    """Name of the metric."""

    fn: MetricFn
    """The measurement."""

    unit: UnitDescriptor | None = None
    """Unit the result is recorded in. `None` records the numbers as they are."""

    lower: FiniteFloat | None = None
    """Least passing value, in model units."""

    upper: FiniteFloat | None = None
    """Greatest passing value, in model units."""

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
    def has_limits(self) -> bool:
        """Whether the metric is also a requirement."""
        return self.lower is not None or self.upper is not None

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

    def evaluate(
        self, mojo_model: MojoModel, state: MjState, df: MojoDataFrame | None
    ) -> tuple[MetricResult, RequirementResult | None]:
        """Calls the function and returns what it gave, along with the limits, in `unit`. A metric with limits also gets a requirement result."""
        value: float | None = None
        said = ""
        missing = ""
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
        except Exception as e:
            logger.warning(
                f"Metric {self.name} raised an exception during its evaluation: {e}"
            )
            said = ""
            missing = f"metric raised {type(e).__name__}: {e}"
        result = MetricResult(
            name=self.name,
            value=value,
            unit=self.unit,
            lower=None if self.lower is None else self._in_unit(self.lower),
            upper=None if self.upper is None else self._in_unit(self.upper),
            message=said or missing,
        )
        if (passed := result.passed) is None:
            return result, None
        return result, RequirementResult(
            name=self.name,
            passed=passed,
            message=said or self._describe(result),
            decided_at=state.data.time,
        )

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
