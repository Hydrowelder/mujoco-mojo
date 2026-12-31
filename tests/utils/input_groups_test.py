# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for the search for groups of inputs."""

import numpy as np
import pytest
from numpy.typing import NDArray

from mujoco_mojo.utils import input_groups
from mujoco_mojo.utils.input_groups import GroupSearch

TRIALS = 120


def draws(names: str, seed: int = 1) -> dict[str, NDArray[np.float64]]:
    rng = np.random.default_rng(seed)
    return {name: rng.normal(size=TRIALS) for name in names}


def search(
    inputs: dict[str, NDArray[np.float64]], values: NDArray[np.float64], size: int
) -> GroupSearch:
    found = GroupSearch(inputs=inputs, values=values, size=size, chance=0.05)
    found.advance()
    return found


def test_three_inputs_that_only_matter_together_are_found() -> None:
    # evenly spread draws, since a few far ones would let a pair seem to explain a product
    rng = np.random.default_rng(1)
    inputs = {name: rng.uniform(-1, 1, size=TRIALS) for name in "abcde"}
    values = inputs["a"] * inputs["b"] * inputs["c"]

    top = search(inputs, values, 3).best(1)[0]

    assert set(top.inputs) == {"a", "b", "c"}
    assert top.shares[1] < 0.5
    assert top.shares[2] == pytest.approx(1.0)
    assert top.beyond_chance


def test_a_size_with_too_many_groups_is_grown_from_the_best_below(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(input_groups, "EVERY_GROUP_UP_TO", 30)
    inputs = draws("abcdefgh")
    values = 4 * inputs["g"] + 3 * inputs["b"] + 2 * inputs["e"] + inputs["a"]

    found = search(inputs, values, 4)
    top = found.best(1)[0]

    assert not found.every
    assert found.searched < found.possible == 70
    # in the order of what each is missed
    assert top.inputs == ["g", "b", "e", "a"]
    assert top.shares == sorted(top.shares)
    assert found.done == found.total


def test_unrelated_inputs_do_not_pass_for_adding_something() -> None:
    inputs = draws("abcdefgh")
    values = np.random.default_rng(9).normal(size=TRIALS)

    assert not any(group.beyond_chance for group in search(inputs, values, 3).best(8))


def test_a_search_can_be_taken_a_fit_at_a_time() -> None:
    inputs = draws("abc")
    found = GroupSearch(inputs=inputs, values=inputs["a"], size=2, chance=0.05)

    assert not found.advance(0)
    assert found.done == 1
    assert found.best(1) == []
    while not found.advance(0):
        pass

    assert found.done == found.total == 6


@pytest.mark.parametrize("size", [1, 7])
def test_a_group_has_two_to_six_inputs(size: int) -> None:
    with pytest.raises(ValueError, match="2 to 6"):
        GroupSearch(inputs=draws("ab"), values=np.zeros(TRIALS), size=size, chance=0.05)
