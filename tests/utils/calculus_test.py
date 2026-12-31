# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for the derivative and integral shared by the plot's filters and the Signal Lab."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from mujoco_mojo.utils.filters.calculus import derivative, integral
from mujoco_mojo.utils.filters.filters import DerivativeFilter

# uneven on purpose
TIME = pl.Series("time", [0.0, 0.1, 0.25, 0.3, 0.5, 0.6])


def square(series: pl.Series) -> pl.Series:
    return (series**2).rename("y")


class TestDerivative:
    def test_uneven_time_steps_are_allowed_for(self) -> None:
        rate = derivative(square(TIME), time=TIME)

        # exact for a parabola everywhere but the two ends, which have one side only
        assert rate[1:-1].to_list() == pytest.approx((2 * TIME[1:-1]).to_list())

    def test_against_another_signal_it_is_the_ratio_of_the_two_rates(self) -> None:
        x = 3 * TIME
        rate = derivative(12 * TIME, wrt=x, time=TIME)

        assert rate.to_list() == pytest.approx([4.0] * len(TIME))

    def test_it_is_missing_where_the_other_signal_stands_still(self) -> None:
        x = pl.Series([0.0, 1.0, 2.0, 2.0, 2.0, 2.0])

        rate = derivative(pl.Series("y", range(6)), wrt=x, dt=0.1)

        assert rate.name == "y"
        assert rate.is_null().to_list() == [False, False, False, True, True, True]

    def test_a_missing_sample_is_bridged_and_stays_missing(self) -> None:
        y = pl.Series("y", [0.0, 1.0, None, 3.0, 4.0])

        rate = derivative(y, dt=1.0)

        assert rate.is_null().to_list() == [False, False, True, False, False]
        assert rate.drop_nulls().to_list() == pytest.approx([1.0] * 4)

    def test_one_sample_has_no_rate(self) -> None:
        assert derivative(pl.Series("y", [2.0]), dt=1.0).to_list() == [0.0]

    def test_the_plot_filter_uses_the_time_column(self) -> None:
        df = pl.DataFrame({"time": TIME, "x": 3 * TIME, "y": 12 * TIME})

        rate = DerivativeFilter(wrt_col="x").apply_with_context(df["y"], df)

        assert rate is not None
        assert rate.to_list() == pytest.approx([4.0] * len(TIME))


class TestIntegral:
    def test_it_is_exact_for_a_straight_line(self) -> None:
        area = integral((2 * TIME).rename("y"), time=TIME)

        assert area.to_list() == pytest.approx((TIME**2).to_list())

    def test_against_another_signal_that_turns_back(self) -> None:
        x = pl.Series(np.concatenate((np.linspace(0, 2, 5), np.linspace(2, 0, 5))))

        area = integral(pl.Series("y", [3.0] * 10), wrt=x)

        assert area[4] == pytest.approx(6.0)
        assert area[-1] == pytest.approx(0.0)

    def test_nothing_is_added_across_a_gap(self) -> None:
        y = pl.Series("y", [1.0, 1.0, None, None, 1.0, 1.0])

        assert integral(y, dt=1.0).to_list() == [0.0, 1.0, None, None, 1.0, 2.0]

    def test_it_starts_from_zero_at_the_first_sample_there_is(self) -> None:
        y = pl.Series("y", [None, None, 1.0, 1.0])

        assert integral(y, dt=1.0).to_list() == [None, None, 0.0, 1.0]
