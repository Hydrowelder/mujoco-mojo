# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for the curves fitted to the pairs of a correlation."""

import numpy as np
import pytest

from mujoco_mojo.utils.curve_fits import (
    CURVE_SAMPLES,
    FitKind,
    FitPoint,
    Level,
    explained_share,
    fit_curves,
    fit_surface,
)

X = np.linspace(0.5, 3.0, 30)


@pytest.mark.parametrize(
    ("kind", "y", "equation"),
    [
        (FitKind.LINEAR, 2 * X - 1, "y = 2x - 1"),
        (FitKind.QUADRATIC, X**2 - 3 * X + 4, "y = 1x² - 3x + 4"),
        (FitKind.CUBIC, 0.5 * X**3 + X + 2, None),
        (FitKind.EXPONENTIAL, 3 * np.exp(0.8 * X), "y = 3·e^(0.8x)"),
        (FitKind.LOGARITHMIC, 4 * np.log(X) + 1, "y = 4·ln(x) + 1"),
        (FitKind.POWER, 5 * X**1.5, "y = 5·x^1.5"),
    ],
)
def test_each_kind_recovers_a_curve_of_its_own_shape(
    kind: FitKind, y: np.ndarray, equation: str | None
) -> None:
    (fit,) = fit_curves(X, y, [kind]).fits

    assert fit.r2 == pytest.approx(1.0)
    assert fit.adjusted_r2 == pytest.approx(1.0)
    assert fit.free_r2 is None
    assert len(fit.x) == CURVE_SAMPLES
    np.testing.assert_allclose(fit.y, np.interp(fit.x, X, y), rtol=1e-2, atol=1e-2)
    if equation:
        assert fit.equation == equation


@pytest.mark.parametrize("kind", list(FitKind))
def test_a_curve_held_to_a_point_passes_through_it(kind: FitKind) -> None:
    noise = np.random.default_rng(2).normal(0, 0.3, X.size)
    y = 2 * X + 5 + noise
    point = FitPoint(x=1.0, y=6.0)

    (fit,) = fit_curves(X, y, [kind], through=point).fits

    assert np.interp(point.x, fit.x, fit.y) == pytest.approx(point.y, abs=1e-3)
    assert fit.r2 is not None and fit.free_r2 is not None
    # holding a curve to a point can only cost it
    assert fit.r2 <= fit.free_r2 + 1e-9


def test_a_forced_intercept_the_data_has_agrees_with_the_free_fit() -> None:
    y = 3 * X + np.random.default_rng(3).normal(0, 0.05, X.size)

    (fit,) = fit_curves(X, y, [FitKind.LINEAR], through=FitPoint(x=0, y=0)).fits

    assert fit.r2 == pytest.approx(fit.free_r2, abs=1e-3)
    assert fit.x[0] == 0.0
    assert fit.y[0] == 0.0


def test_a_point_the_data_disagrees_with_gives_a_poor_r2() -> None:
    (fit,) = fit_curves(X, 3 * X, [FitKind.LINEAR], through=FitPoint(x=0, y=20)).fits

    assert fit.r2 is not None and fit.r2 < 0
    assert fit.free_r2 == pytest.approx(1.0)


def test_a_forced_exponential_keeps_its_value_at_zero() -> None:
    (fit,) = fit_curves(
        X, 2 * np.exp(0.5 * X), [FitKind.EXPONENTIAL], through=FitPoint(x=0, y=2)
    ).fits

    assert fit.equation == "y = 2·e^(0.5x)"


def test_a_rising_power_law_passes_through_the_origin_on_its_own() -> None:
    origin = FitPoint(x=0, y=0)

    (fit,) = fit_curves(X, 5 * X**0.5, [FitKind.POWER], through=origin).fits

    assert fit.equation == "y = 5·x^0.5"
    assert (fit.x[0], fit.y[0]) == (0.0, 0.0)
    assert fit.r2 == pytest.approx(fit.free_r2)
    falling = fit_curves(X, 5 / X, [FitKind.POWER], through=origin)
    assert "rise with the input" in falling.unavailable[FitKind.POWER]


def test_adjusted_r2_pays_for_each_parameter() -> None:
    y = X + np.random.default_rng(4).normal(0, 0.5, X.size)

    fits = {f.kind: f for f in fit_curves(X, y, [FitKind.LINEAR, FitKind.CUBIC]).fits}

    linear, cubic = fits[FitKind.LINEAR], fits[FitKind.CUBIC]
    assert linear.r2 is not None and cubic.r2 is not None
    assert cubic.r2 >= linear.r2
    assert linear.adjusted_r2 == pytest.approx(1 - (1 - linear.r2) * 29 / 28)
    assert cubic.adjusted_r2 == pytest.approx(1 - (1 - cubic.r2) * 29 / 26)


@pytest.mark.parametrize(
    ("x", "y", "through", "kind", "reason"),
    [
        (X - 1, X, None, FitKind.LOGARITHMIC, "needs every input above zero"),
        (X, X - 1, None, FitKind.EXPONENTIAL, "needs every value above zero"),
        (X, X - 1, None, FitKind.POWER, "needs every value above zero"),
        (
            X,
            X,
            FitPoint(x=0, y=1),
            FitKind.LOGARITHMIC,
            "needs a point whose input is above zero",
        ),
        (
            X,
            X,
            FitPoint(x=1, y=0),
            FitKind.EXPONENTIAL,
            "needs a point whose value is above zero",
        ),
        ([1.0, 1.0, 2.0], [1.0, 2.0, 3.0], None, FitKind.QUADRATIC, "needs more"),
        ([1.0, 2.0], [1.0, 2.0], None, FitKind.LINEAR, "needs more"),
    ],
)
def test_a_kind_the_data_cannot_take_says_why(
    x: list[float],
    y: list[float],
    through: FitPoint | None,
    kind: FitKind,
    reason: str,
) -> None:
    report = fit_curves(x, y, [kind], through=through)

    assert report.fits == []
    assert report.unavailable[kind].startswith(reason)


def test_what_cannot_be_fitted_is_listed_whether_asked_for_or_not() -> None:
    report = fit_curves(X - 1, X, [])

    assert set(report.unavailable) == {FitKind.LOGARITHMIC, FitKind.POWER}


@pytest.mark.parametrize(
    ("kind", "y", "level", "at"),
    [
        (FitKind.LINEAR, 2 * X, 4.0, 2.0),
        (FitKind.QUADRATIC, X**2, 4.0, 2.0),
        (FitKind.EXPONENTIAL, np.exp(X), float(np.e**2), 2.0),
        (FitKind.LOGARITHMIC, np.log(X), float(np.log(2)), 2.0),
        (FitKind.POWER, 3 * X**2, 12.0, 2.0),
    ],
)
def test_a_curve_says_where_it_reaches_a_level(
    kind: FitKind, y: np.ndarray, level: float, at: float
) -> None:
    (fit,) = fit_curves(X, y, [kind], levels=[Level(name="upper limit", y=level)]).fits

    (crossing,) = fit.crossings
    assert (crossing.level, crossing.y) == ("upper limit", level)
    assert crossing.x == [pytest.approx(at)]


def test_a_level_outside_the_data_is_not_reached() -> None:
    (fit,) = fit_curves(
        X, 2 * X, [FitKind.LINEAR], levels=[Level(name="l", y=100)]
    ).fits

    assert fit.crossings[0].x == []


@pytest.mark.parametrize(
    ("kind", "y", "tex"),
    [
        (FitKind.QUADRATIC, X**2 - 3 * X + 4, "y = 1x^{2} - 3x + 4"),
        (FitKind.EXPONENTIAL, 3 * np.exp(0.8 * X), r"y = 3\, e^{0.8x}"),
        (FitKind.LOGARITHMIC, 4 * np.log(X) + 1, r"y = 4\, \ln x + 1"),
        (FitKind.POWER, 5 * X**1.5, r"y = 5\, x^{1.5}"),
    ],
)
def test_a_curve_is_also_written_as_tex(kind: FitKind, y: np.ndarray, tex: str) -> None:
    (fit,) = fit_curves(X, y, [kind]).fits

    assert fit.tex == tex


def test_a_curve_held_to_a_point_is_written_about_it() -> None:
    (fit,) = fit_curves(
        X, 4 * np.log(X / 2) + 1, [FitKind.LOGARITHMIC], through=FitPoint(x=2, y=1)
    ).fits

    assert fit.tex == r"y = 4\, \ln\left(\frac{x}{2}\right) + 1"


def test_values_that_never_change_have_no_r2() -> None:
    (fit,) = fit_curves(X, np.full(X.size, 2.0), [FitKind.LINEAR]).fits

    assert (fit.r2, fit.adjusted_r2) == (None, None)


# a grid whose columns are centered on 1
ACROSS, UP = (
    side.ravel() for side in np.meshgrid(np.linspace(0, 2, 9), np.linspace(0, 2, 9))
)


def test_a_surface_recovers_a_plane_and_traces_where_it_is_at_a_level() -> None:
    fit = fit_surface(
        ACROSS,
        UP,
        1 + 2 * ACROSS + 3 * UP,
        [Level(name="target", y=6.0), Level(name="far", y=100.0)],
    )

    assert fit is not None
    assert fit.explained == pytest.approx(1.0)
    assert fit.equation == "z = 6 + 2·(x - 1) + 3·(y - 1)"
    assert fit.tex == ["z = 6", r"{} + 2 \cdot (x - 1)", r"{} + 3 \cdot (y - 1)"]
    target, far = fit.contours
    assert (target.level, target.value) == ("target", 6.0)
    assert target.x
    for x, y in zip(target.x, target.y):
        np.testing.assert_allclose(1 + 2 * np.array(x) + 3 * np.array(y), 6.0)
    assert (far.x, far.y) == ([], [])


def test_a_surfaces_lines_stay_among_the_points() -> None:
    x, y = np.random.default_rng(4).uniform(0, 1, (2, 400))
    below = x + y < 1

    fit = fit_surface(x[below], y[below], x[below], [Level(name="target", y=0.5)])

    assert fit is not None
    (line,) = fit.contours
    heights = np.concatenate(line.y)
    assert heights.min() < 0.05
    assert heights.max() == pytest.approx(0.5, abs=0.05)


def test_two_inputs_that_multiply_are_explained_only_together() -> None:
    x = ACROSS - 1
    y = UP - 1

    assert explained_share(np.column_stack([x, y]), x * y) == pytest.approx(1.0)
    assert explained_share(x[:, None], x * y) == pytest.approx(0.0, abs=0.02)
    assert explained_share(y[:, None], y**2) == pytest.approx(1.0)


def test_an_input_of_two_values_still_gets_a_surface() -> None:
    switch = np.tile([0.0, 1.0], 20)
    other = np.linspace(0, 1, 40)

    fit = fit_surface(switch, other, 3 * switch + other)

    assert fit is not None
    assert fit.explained == pytest.approx(1.0)


def test_too_few_points_or_a_value_that_never_changes_fit_no_surface() -> None:
    few = np.arange(5.0)

    assert fit_surface(few, few**2, few) is None
    assert explained_share(ACROSS[:, None], np.ones_like(ACROSS)) is None
