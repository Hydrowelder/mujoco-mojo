# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""Pinning a named value in Reloaded: reading a typed value into a pin that fits the value it replaces, and writing a stored value the way it is typed."""

from pathlib import Path
from typing import Any

import numpy as np
from numpydantic import NDArray

from mujoco_mojo.stochas import NamedValue, NamedValueDict, ValueName

__all__ = ["overrides_in", "pinned_value", "shown_value"]

_KIND_WORDS = {"b": "True or False", "i": "whole numbers", "u": "whole numbers"}
"""What a value of each NumPy kind takes, for saying why a pin does not fit it."""


def overrides_in(path: Path) -> NamedValueDict[NDArray]:
    """The named values the JSON file `path` holds. Raises `OSError` for a file that cannot be read and `ValueError` for one that is not named values."""
    return NamedValueDict[NDArray].model_validate_json(path.read_text(encoding="utf-8"))


def shown_value(stored: Any) -> Any:
    """A named value's stored value as the plain Python it is typed as: one number as itself, and an array as a (nested) list."""
    array = np.asarray(stored)
    return array.item() if array.size == 1 else array.tolist()


def pinned_value(
    name: str, value: Any, drawn: NamedValue[NDArray] | None
) -> NamedValue[NDArray]:
    """A named value held at `value`, for the overrides of the next generation.

    It takes the shape, number type, unit, and other details of `drawn`, the value it replaces, and one number fills every place. With no `drawn` it is an array of what was given.

    Returns:
        The pinned value.

    Raises:
        ValueError: Saying why, for a value that is not numbers or does not fit.

    """
    try:
        array = np.asarray(value)
    except ValueError:
        # a ragged list, such as [1, [2, 3]]
        array = np.asarray(None)
    if array.dtype.kind not in "biuf":
        raise ValueError(f"{name} takes numbers, not {value!r}.")
    if drawn is None:
        return NamedValue[NDArray](
            name=ValueName(name), stored_value=np.atleast_1d(array)
        )

    held = np.asarray(drawn.stored_value)
    try:
        fitted = np.broadcast_to(array, held.shape)
    except ValueError:
        count = held.size
        more = "" if count == 1 else f" or {count}"
        raise ValueError(
            f"{name} has {count} value{'s' if count != 1 else ''}, so give one number{more}."
        ) from None
    try:
        fitted = fitted.astype(held.dtype, casting="same_kind")
    except TypeError:
        takes = _KIND_WORDS.get(held.dtype.kind, f"{held.dtype} values")
        raise ValueError(f"{name} takes {takes}.") from None
    return drawn.model_copy(update={"stored_value": fitted})
