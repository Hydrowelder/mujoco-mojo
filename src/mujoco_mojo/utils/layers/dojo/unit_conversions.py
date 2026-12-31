# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""How the Dojo shows a metric in another unit. The page picks which units to offer from the unit filter's groups, as the filter's own menu does, and this gives it the conversion into each of them, taken from their stochas descriptors."""

from __future__ import annotations

from functools import lru_cache

from pint.util import UnitsContainer
from pydantic import BaseModel, Field

from mujoco_mojo.stochas import UnitSystem, ureg
from mujoco_mojo.utils.filters.filters import UNIT_GROUPS

__all__ = ["UnitConversion", "UnitConversions", "unit_conversions"]

# where two units meet: it cancels out of the conversion between them
_SI = UnitSystem.si()


class UnitConversion(BaseModel):
    """A conversion into `unit`: `converted = value * scale + offset`."""

    unit: str
    """The unit converted to."""
    scale: float
    """The factor to multiply by."""
    offset: float
    """The offset to add."""


class UnitConversions(BaseModel):
    """What a value recorded in one unit can be shown in."""

    dimension: str | None = None
    """Pint dimensionality of the recorded unit, which picks the groups to offer it, or `None` when Pint cannot parse it."""

    conversions: list[UnitConversion] = Field(default_factory=list)
    """A conversion into each unit of the unit filter's groups that the recorded one converts to."""


def _dimensionality(unit: str) -> UnitsContainer | None:
    # compared as an object, since its string's term order depends on how the unit was written
    try:
        return ureg.parse_units(unit).dimensionality
    except Exception:
        return None


def _conversion(unit: str, target: str) -> UnitConversion:
    # a descriptor is `si = scale * value + offset`: apply the recorded unit's, then undo the target's
    source, into = _SI[unit], _SI[target]
    return UnitConversion(
        unit=target,
        scale=float(source) / float(into),
        offset=(source.offset - into.offset) / float(into),
    )


@lru_cache(maxsize=256)
def unit_conversions(unit: str) -> UnitConversions:
    """The conversions from `unit` into the units of the unit filter's groups."""
    dimension = _dimensionality(unit)
    if dimension is None:
        return UnitConversions()
    targets = dict.fromkeys(name for _, names in UNIT_GROUPS for name in names)
    return UnitConversions(
        dimension=str(dimension),
        conversions=[
            _conversion(unit, t) for t in targets if _dimensionality(t) == dimension
        ],
    )
