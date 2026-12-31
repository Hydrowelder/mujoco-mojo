# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for the measure of any dependence between two columns."""

from collections.abc import Callable

import numpy as np
import pytest
from numpy.typing import NDArray

from mujoco_mojo.utils.dependence import MAX_TRIALS, MIN_TRIALS, any_effects

ROWS = 200

type Numbers = NDArray[np.float64]


@pytest.mark.parametrize(
    "make",
    [
        pytest.param(lambda x, e: x + 0.3 * e, id="a trend"),
        pytest.param(lambda x, e: x**2 + 0.1 * e, id="a best value in the middle"),
        pytest.param(lambda x, e: e * (1.05 + x), id="only the scatter changes"),
        pytest.param(
            lambda x, e: (np.abs(x) > 0.8).astype(float), id="failures at both ends"
        ),
    ],
)
def test_each_kind_of_dependence_stands_out_and_an_unrelated_input_does_not(
    make: Callable[[Numbers, Numbers], Numbers],
) -> None:
    rng = np.random.default_rng(3)
    related, unrelated = rng.uniform(-1, 1, (2, ROWS))

    found, other = any_effects(
        [related, unrelated], make(related, rng.normal(0, 1, ROWS))
    )

    assert found is not None and other is not None
    assert found.p_value < 0.001
    assert other.p_value > 0.05
    assert found.strength > 3 * other.strength
    assert found.trials == ROWS


def test_unrelated_columns_stand_out_about_one_time_in_twenty() -> None:
    rng = np.random.default_rng(0)
    repeats = 400

    standouts = 0
    for _ in range(repeats):
        (found,) = any_effects([rng.normal(size=50)], rng.exponential(size=50))
        assert found is not None
        standouts += found.p_value < 0.05

    assert 0.02 < standouts / repeats < 0.09


def test_too_few_rows_or_a_column_that_never_changes_gives_nothing() -> None:
    few = np.arange(MIN_TRIALS - 1.0)
    enough = np.arange(float(MIN_TRIALS))

    assert any_effects([few], few) == [None]
    assert any_effects([np.ones_like(enough)], enough) == [None]
    assert any_effects([enough], np.ones_like(enough)) == [None]


def test_rows_missing_either_value_are_left_out() -> None:
    x = np.arange(40.0)
    y = x.copy()
    x[0] = np.nan
    y[1:3] = np.nan

    (found,) = any_effects([x], y)

    assert found is not None
    assert found.trials == 37


def test_a_large_job_is_sampled_the_same_way_every_time() -> None:
    rng = np.random.default_rng(1)
    x = rng.normal(size=MAX_TRIALS + 500)
    y = x + rng.normal(size=x.size)

    (first,) = any_effects([x], y)
    (second,) = any_effects([x], y)

    assert first == second
    assert first is not None
    assert first.trials == MAX_TRIALS


def test_only_the_order_of_each_columns_values_matters() -> None:
    rng = np.random.default_rng(2)
    x = rng.normal(size=60)
    y = x**2 + rng.normal(size=60)

    assert any_effects([x], y) == any_effects([np.exp(x)], 1000 * y + 5)
