# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest

from mujoco_mojo.stochas import NamedValue, ValueName
from mujoco_mojo.utils.layers.reloaded.named_values import pinned_value, shown_value


def drawn(name: str, stored: np.ndarray) -> NamedValue[np.ndarray]:
    return NamedValue[np.ndarray](name=ValueName(name), stored_value=stored)


def held(named: NamedValue[np.ndarray]) -> object:
    """What a named value holds, as a list."""
    return np.asarray(named.stored_value).tolist()


def test_a_pin_takes_the_shape_of_the_value_it_replaces() -> None:
    one = drawn("mu", np.array([0.5]))
    three = drawn("v", np.array([1.0, 2.0, 3.0]))

    assert held(pinned_value("mu", 0.3, one)) == [0.3]
    assert held(pinned_value("v", 2, three)) == [2.0, 2.0, 2.0]
    assert held(pinned_value("v", [4, 5, 6], three)) == [4.0, 5.0, 6.0]
    # the drawn value is left as it was
    assert held(one) == [0.5]


def test_a_pin_of_a_value_not_drawn_yet_is_an_array_of_what_was_given() -> None:
    assert held(pinned_value("new", 1.5, None)) == [1.5]


@pytest.mark.parametrize(
    ("value", "stored", "reason"),
    [
        ([1, 2], np.array([1.0, 2.0, 3.0]), "has 3 values, so give one number or 3"),
        ([1, 2], np.array([1.0]), "has 1 value, so give one number"),
        ("fast", np.array([1.0]), "takes numbers"),
        ([1, [2, 3]], np.array([1.0]), "takes numbers"),
        (0.5, np.array([3]), "takes whole numbers"),
    ],
)
def test_a_pin_that_does_not_fit_says_why(
    value: object, stored: np.ndarray, reason: str
) -> None:
    with pytest.raises(ValueError, match=reason):
        pinned_value("x", value, drawn("x", stored))


def test_a_value_is_shown_as_it_is_typed() -> None:
    assert shown_value(np.array([0.5])) == 0.5
    assert shown_value(np.asarray(2.0)) == 2.0
    assert shown_value(np.array([1, 2])) == [1, 2]
