# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""Least squares fits of curves to pairs of numbers, which the Mosaic overlays on a correlation's plot, and of surfaces over inputs, which it ranks groups of inputs by and draws a pair's trade-off from. A curve can be held to a point that physics fixes.

Every fit minimizes the squared error of the numbers as they are, not of their logarithms, so R² compares across kinds of curve. R² is taken about the mean even for a curve held to a point, so a point the data disagrees with shows as a low or negative R².
"""

from __future__ import annotations

import itertools
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import StrEnum
from functools import cache

import numpy as np
from numpy.polynomial import Polynomial
from numpy.typing import ArrayLike, NDArray
from pydantic import BaseModel, Field

from mujoco_mojo.utils.tex import tex_number, tex_sum

__all__ = [
    "Contour",
    "Crossing",
    "Fit",
    "FitKind",
    "FitPoint",
    "FitReport",
    "Level",
    "SurfaceFit",
    "added_p_value",
    "explained_share",
    "fit_curves",
    "fit_surface",
]

CURVE_SAMPLES = 200

MAX_SURFACE_DEGREE = 3

# a lower degree this close to the best is taken, which keeps the equation short
_SIMPLER_WITHIN = 0.005

# points along each side of the grid a surface's lines are traced on
_GRID = 150

type Numbers = NDArray[np.float64]


class FitKind(StrEnum):
    """The shapes of curve that can be fitted."""

    LINEAR = "linear"
    """A straight line."""
    QUADRATIC = "quadratic"
    """A second degree polynomial."""
    CUBIC = "cubic"
    """A third degree polynomial."""
    EXPONENTIAL = "exponential"
    """An exponential curve."""
    LOGARITHMIC = "logarithmic"
    """A logarithmic curve."""
    POWER = "power"
    """A power law."""


_DEGREES = {FitKind.LINEAR: 1, FitKind.QUADRATIC: 2, FitKind.CUBIC: 3}
_POSITIVE_X = (FitKind.LOGARITHMIC, FitKind.POWER)
_POSITIVE_Y = (FitKind.EXPONENTIAL, FitKind.POWER)


class FitPoint(BaseModel):
    """A point a curve is held to."""

    x: float
    """The x value of the point."""
    y: float
    """The y value of the point."""


class Level(BaseModel):
    """A value worth knowing where a curve or surface reaches, such as a limit."""

    name: str
    """What the level is called."""
    y: float
    """The y value of the level."""


class Crossing(BaseModel):
    """Where a curve reaches a level."""

    level: str
    """The name of the level crossed."""
    y: float
    """The y value of the level."""

    x: list[float]
    """Each x within the data's range at which the curve is at `y`, which is none when it does not get there."""


class Fit(BaseModel):
    """One curve fitted to the data."""

    kind: FitKind
    """The kind of curve."""
    equation: str
    """The fitted curve as text."""
    tex: str
    """The equation as TeX."""

    r2: float | None
    """The share of the variance of y the curve explains, or `None` when y never changes."""

    adjusted_r2: float | None
    """R² lowered for the number of parameters fitted, which is what to compare curves of different kinds by."""

    free_r2: float | None = None
    """For a curve held to a point, the R² of the same kind of curve without it, or `None` otherwise."""

    x: list[float]
    """The x values the curve is drawn at."""
    y: list[float]
    """Points along the curve, over the data and out to the point it is held to."""

    crossings: list[Crossing] = Field(default_factory=list)
    """Where the curve crosses the levels."""


class FitReport(BaseModel):
    """The curves asked for, and which kinds the data cannot take."""

    fits: list[Fit] = Field(default_factory=list)
    """One fit for each kind of curve that could be fitted."""

    unavailable: dict[FitKind, str] = Field(default_factory=dict)
    """Why each kind that cannot be fitted cannot."""


class Contour(BaseModel):
    """The line along which a surface is at one level."""

    level: str
    """The name of the level."""
    value: float
    """The value along the contour."""

    x: list[list[float]] = Field(default_factory=list)
    """Each separate piece of the line, among the points. None when the surface does not reach `value` there."""

    y: list[list[float]] = Field(default_factory=list)
    """The y values of the contour's lines."""


class SurfaceFit(BaseModel):
    """A surface `z` fitted over two inputs, `x` and `y`."""

    equation: str
    """The fitted surface as text."""
    tex: list[str]
    """The equation as TeX, in pieces it can be broken between."""

    explained: float
    """The share of the variance of z the surface explains, from 0 to 1, adjusted for its number of coefficients."""

    contours: list[Contour] = Field(default_factory=list)
    """The contours of the surface."""


@dataclass(frozen=True)
class _Surface:
    """A polynomial fitted over columns of inputs."""

    explained: float

    powers: list[tuple[int, ...]]
    """The power of each input in each term."""

    coefficients: Numbers
    """Of each term, for inputs measured from `centers` in units of `spreads`."""

    centers: Numbers
    spreads: Numbers

    def predict(self, inputs: Numbers) -> Numbers:
        scaled = (inputs - self.centers) / self.spreads
        return _design(scaled, self.powers) @ self.coefficients


@dataclass(frozen=True)
class _Curve:
    """A fitted curve."""

    predict: Callable[[Numbers], Numbers]
    solve: Callable[[float], list[float]]
    """Every x at which the curve is at a given y."""
    equation: str
    tex: str
    parameters: int


def fit_curves(
    x: ArrayLike,
    y: ArrayLike,
    kinds: Sequence[FitKind],
    *,
    through: FitPoint | None = None,
    levels: Sequence[Level] = (),
) -> FitReport:
    """Fits each of `kinds` to the points, leaving out the ones the data cannot take.

    Args:
        x: The values across.
        y: The values up, one for each of `x`. All of both have to be finite.
        kinds: The curves to fit.
        through: A point every curve has to pass through, such as an intercept physics requires, which is `FitPoint(x=0, y=...)`.
        levels: Values of y to report where each curve reaches.

    Returns:
        The fits.

    """
    across = np.asarray(x, dtype=np.float64)
    up = np.asarray(y, dtype=np.float64)
    report = FitReport()
    for kind in FitKind:
        if reason := _cannot(kind, across, up, through):
            report.unavailable[kind] = reason
    for kind in dict.fromkeys(kinds):
        if kind in report.unavailable:
            continue
        curve = _fit(kind, across, up, through)
        r2 = _r2(up, curve.predict(across))
        free_r2 = None
        if through is not None and not _cannot(kind, across, up, None):
            free_r2 = _r2(up, _fit(kind, across, up, None).predict(across))
        along_x, along_y = _along(curve, across, through)
        report.fits.append(
            Fit(
                kind=kind,
                equation=curve.equation,
                tex=curve.tex,
                r2=r2,
                adjusted_r2=_adjusted(r2, up.size, curve.parameters),
                free_r2=free_r2,
                x=along_x,
                y=along_y,
                crossings=[_crossing(curve, level, across) for level in levels],
            )
        )
    return report


def _parameters(kind: FitKind, through: FitPoint | None) -> int:
    """How many numbers are fitted, one fewer for a curve held to a point."""
    return _DEGREES.get(kind, 1) + (1 if through is None else 0)


def _own_origin(kind: FitKind, through: FitPoint | None) -> bool:
    """Whether the point asked for is one `kind` passes through on its own, as a rising power law does the origin."""
    return (
        kind == FitKind.POWER
        and through is not None
        and through.x == 0
        and through.y == 0
    )


def _cannot(kind: FitKind, x: Numbers, y: Numbers, through: FitPoint | None) -> str:
    """Why `kind` cannot be fitted to this data, or empty."""
    if _own_origin(kind, through):
        if reason := _cannot(kind, x, y, None):
            return reason
        if np.polyfit(np.log(x), np.log(y), 1)[0] <= 0:
            return "needs values that rise with the input to pass through zero"
        return ""
    if kind in _POSITIVE_X:
        if np.any(x <= 0):
            return "needs every input above zero"
        if through is not None and through.x <= 0:
            return "needs a point whose input is above zero"
    if kind in _POSITIVE_Y:
        if np.any(y <= 0):
            return "needs every value above zero"
        if through is not None and through.y <= 0:
            return "needs a point whose value is above zero"
    needed = _parameters(kind, through)
    distinct = np.unique(x if through is None else x[x != through.x]).size
    if distinct < needed or x.size <= needed:
        return "needs more trials with different inputs"
    return ""


def _fit(kind: FitKind, x: Numbers, y: Numbers, through: FitPoint | None) -> _Curve:
    if _own_origin(kind, through):
        through = None
    if kind in _DEGREES:
        return _polynomial(x, y, _DEGREES[kind], through)
    if kind == FitKind.EXPONENTIAL:
        return _exponential(x, y, through)
    if kind == FitKind.LOGARITHMIC:
        return _logarithmic(x, y, through)
    return _power(x, y, through)


def _number(value: float) -> str:
    return f"{value:.4g}"


def _signed(value: float) -> str:
    """A term added to an expression, such as ` - 2`."""
    return f" {'-' if value < 0 else '+'} {_number(abs(value))}"


def _signed_tex(value: float) -> str:
    return f" {'-' if value < 0 else '+'} {tex_number(abs(value))}"


def _polynomial_equation(
    coefficients: Numbers,
    number: Callable[[float], str] = _number,
    powers: Sequence[str] = ("", "x", "x²", "x³"),
) -> str:
    """`y = ...` of coefficients from the constant up, highest power first."""
    text = ""
    for power in range(len(coefficients) - 1, -1, -1):
        value = float(coefficients[power])
        if value == 0:
            continue
        term = number(abs(value)) + powers[power]
        if text:
            text += f" {'-' if value < 0 else '+'} {term}"
        else:
            text = f"-{term}" if value < 0 else term
    return f"y = {text or '0'}"


def _polynomial_tex(coefficients: Numbers) -> str:
    return _polynomial_equation(coefficients, tex_number, ("", "x", "x^{2}", "x^{3}"))


def _real_roots(polynomial: Polynomial) -> list[float]:
    roots = np.atleast_1d(polynomial.trim().roots())
    return [float(root.real) for root in roots if abs(root.imag) < 1e-9]


def _polynomial(
    x: Numbers, y: Numbers, degree: int, through: FitPoint | None
) -> _Curve:
    if through is None:
        # fitted on a scaled domain, which keeps the powers of a large x apart
        fitted = Polynomial.fit(x, y, degree)
        coefficients = np.asarray(fitted.convert().coef, dtype=np.float64)
        return _Curve(
            predict=lambda at: np.asarray(fitted(at), dtype=np.float64),
            solve=lambda level: _real_roots(fitted - level),
            equation=_polynomial_equation(coefficients),
            tex=_polynomial_tex(coefficients),
            parameters=degree + 1,
        )

    # without a constant, in the distance from the point, so the curve cannot miss it
    about, height = through.x, through.y
    away = x - about
    scale = float(np.max(np.abs(away))) or 1.0
    terms = np.column_stack([(away / scale) ** k for k in range(1, degree + 1)])
    found = np.linalg.lstsq(terms, y - height, rcond=None)[0]
    shifted = Polynomial([height, *(c / scale ** (k + 1) for k, c in enumerate(found))])
    expanded = np.asarray(shifted(Polynomial([-about, 1.0])).coef, dtype=np.float64)
    return _Curve(
        predict=lambda at: np.asarray(shifted(at - about), dtype=np.float64),
        solve=lambda level: [r + about for r in _real_roots(shifted - level)],
        equation=_polynomial_equation(expanded),
        tex=_polynomial_tex(expanded),
        parameters=degree,
    )


def _refine(
    model: Callable[[Numbers], Numbers], start: Sequence[float], y: Numbers
) -> Numbers:
    """The parameters of `model` with the least squared error, searched from `start`."""
    from scipy import optimize

    def residuals(parameters: Numbers) -> Numbers:
        with np.errstate(over="ignore", invalid="ignore"):
            error = model(parameters) - y
        # a step into overflow is made worse than any other, so the search backs off
        return np.nan_to_num(error, nan=1e150, posinf=1e150, neginf=-1e150)

    first = np.asarray(start, dtype=np.float64)
    with np.errstate(over="ignore", invalid="ignore"):
        found = optimize.least_squares(residuals, first, x_scale="jac").x
        better = np.sum(residuals(found) ** 2) <= np.sum(residuals(first) ** 2)
    return found if better else first


def _exponential(x: Numbers, y: Numbers, through: FitPoint | None) -> _Curve:
    """`y = a e^(bx)`, fitted about the point it is held to, or about the middle of x."""
    if through is None:
        middle = float(np.mean(x))
        away = x - middle
        slope, height = np.polyfit(away, np.log(y), 1)
        scale, rate = _refine(
            lambda p: p[0] * np.exp(p[1] * away), [np.exp(height), slope], y
        )
    else:
        middle, scale = through.x, through.y
        away = x - middle
        start = np.sum(away * np.log(y / scale)) / np.sum(away**2)
        (rate,) = _refine(lambda p: scale * np.exp(p[0] * away), [start], y)

    def solve(level: float) -> list[float]:
        if rate == 0 or level / scale <= 0:
            return []
        return [float(middle + np.log(level / scale) / rate)]

    with np.errstate(over="ignore"):
        at_zero = float(scale * np.exp(-rate * middle))
    factor, shift = scale, middle
    if through is None and np.isfinite(at_zero):
        factor, shift = at_zero, 0.0
    if shift == 0:
        equation = f"y = {_number(factor)}·e^({_number(rate)}x)"
        tex = rf"y = {tex_number(factor)}\, e^{{{tex_number(rate)}x}}"
    else:
        equation = f"y = {_number(factor)}·e^({_number(rate)}(x{_signed(-shift)}))"
        tex = rf"y = {tex_number(factor)}\, e^{{{tex_number(rate)}(x{_signed_tex(-shift)})}}"
    return _Curve(
        predict=lambda at: scale * np.exp(rate * (at - middle)),
        solve=solve,
        equation=equation,
        tex=tex,
        parameters=2 if through is None else 1,
    )


def _logarithmic(x: Numbers, y: Numbers, through: FitPoint | None) -> _Curve:
    """`y = a ln(x) + c`, which is linear in its parameters."""
    if through is None:
        rate, height = (float(v) for v in np.polyfit(np.log(x), y, 1))
        about = 1.0
    else:
        about, height = through.x, through.y
        logs = np.log(x / about)
        rate = float(np.sum(logs * (y - height)) / np.sum(logs**2))
    inside = "x" if about == 1 else f"x/{_number(about)}"
    equation = f"y = {_number(rate)}·ln({inside}){_signed(height)}"
    logarithm = (
        r"\ln x"
        if about == 1
        else rf"\ln\left(\frac{{x}}{{{tex_number(about)}}}\right)"
    )
    tex = rf"y = {tex_number(rate)}\, {logarithm}{_signed_tex(height)}"

    def solve(level: float) -> list[float]:
        if rate == 0:
            return []
        with np.errstate(over="ignore"):
            return [float(about * np.exp((level - height) / rate))]

    return _Curve(
        predict=lambda at: rate * np.log(at / about) + height,
        solve=solve,
        equation=equation,
        tex=tex,
        parameters=2 if through is None else 1,
    )


def _power(x: Numbers, y: Numbers, through: FitPoint | None) -> _Curve:
    """`y = a x^b`, fitted about the point it is held to, or about the geometric middle of x."""
    if through is None:
        about = float(np.exp(np.mean(np.log(x))))
        ratio = x / about
        exponent, height = np.polyfit(np.log(ratio), np.log(y), 1)
        scale, exponent = _refine(
            lambda p: p[0] * ratio ** p[1], [np.exp(height), exponent], y
        )
    else:
        about, scale = through.x, through.y
        ratio = x / about
        logs = np.log(ratio)
        start = np.sum(logs * np.log(y / scale)) / np.sum(logs**2)
        (exponent,) = _refine(lambda p: scale * ratio ** p[0], [start], y)

    def solve(level: float) -> list[float]:
        if exponent == 0 or level / scale <= 0:
            return []
        with np.errstate(over="ignore"):
            return [float(about * (level / scale) ** (1 / exponent))]

    with np.errstate(over="ignore"):
        at_one = float(scale * about**-exponent)
    if through is None and np.isfinite(at_one):
        equation = f"y = {_number(at_one)}·x^{_number(exponent)}"
        tex = rf"y = {tex_number(at_one)}\, x^{{{tex_number(exponent)}}}"
    else:
        equation = f"y = {_number(scale)}·(x/{_number(about)})^{_number(exponent)}"
        tex = rf"y = {tex_number(scale)} \left(\frac{{x}}{{{tex_number(about)}}}\right)^{{{tex_number(exponent)}}}"
    return _Curve(
        predict=lambda at: scale * (at / about) ** exponent,
        solve=solve,
        equation=equation,
        tex=tex,
        parameters=2 if through is None else 1,
    )


def _r2(y: Numbers, predicted: Numbers) -> float | None:
    total = float(np.sum((y - np.mean(y)) ** 2))
    if total == 0:
        return None
    return 1 - float(np.sum((y - predicted) ** 2)) / total


def _adjusted(r2: float | None, points: int, parameters: int) -> float | None:
    if r2 is None or points <= parameters:
        return None
    return 1 - (1 - r2) * (points - 1) / (points - parameters)


def _along(
    curve: _Curve, x: Numbers, through: FitPoint | None
) -> tuple[list[float], list[float]]:
    ends = [float(x.min()), float(x.max()), *([] if through is None else [through.x])]
    at = np.linspace(min(ends), max(ends), CURVE_SAMPLES)
    with np.errstate(over="ignore"):
        values = curve.predict(at)
    finite = np.isfinite(values)
    return [float(v) for v in at[finite]], [float(v) for v in values[finite]]


def _crossing(curve: _Curve, level: Level, x: Numbers) -> Crossing:
    # outside the data the curve is a guess, so only what is within it is given
    reached = sorted(r for r in curve.solve(level.y) if x.min() <= r <= x.max())
    return Crossing(level=level.name, y=level.y, x=reached)


def explained_share(inputs: ArrayLike, y: ArrayLike) -> float | None:
    """The share of the variance of `y` that a low order polynomial over the columns of `inputs` explains, adjusted for its number of coefficients.

    Args:
        inputs: A column for each input, with a row for each of `y`. All of both have to be finite.
        y: The values explained.

    Returns:
        From 0 to 1, or `None` with too few points to fit, or a `y` that never changes.

    """
    surface = _surface(
        np.asarray(inputs, dtype=np.float64), np.asarray(y, dtype=np.float64)
    )
    return None if surface is None else surface.explained


def added_p_value(inputs: ArrayLike, y: ArrayLike) -> float | None:
    """How likely an unrelated last column of `inputs` would be to add as much as it does, by an F test of the surface `explained_share` fits against the same one without that column.

    Args:
        inputs: A column for each input, two or more, with a row for each of `y`. All of both have to be finite.
        y: The values explained.

    Returns:
        From 0 to 1, or `None` with too few points to fit, or a `y` that never changes.

    """
    from scipy import stats

    across = np.asarray(inputs, dtype=np.float64)
    values = np.asarray(y, dtype=np.float64)
    surface = _surface(across, values)
    if surface is None:
        return None
    scaled = (across - surface.centers) / surface.spreads

    def unexplained(powers: Sequence[tuple[int, ...]]) -> tuple[float, int]:
        design = _design(scaled, powers)
        coefficients, _, rank, _ = np.linalg.lstsq(design, values, rcond=None)
        residual = values - design @ coefficients
        return float(residual @ residual), int(rank)

    full, full_rank = unexplained(surface.powers)
    less, less_rank = unexplained([term for term in surface.powers if not term[-1]])
    total = float(np.sum((values - np.mean(values)) ** 2))
    added = full_rank - less_rank
    if added <= 0 or less - full <= 1e-12 * total:
        return 1.0
    if full <= 1e-12 * total:
        return 0.0
    spare = values.size - full_rank
    return float(stats.f.sf((less - full) / added / (full / spare), added, spare))


def fit_surface(
    x: ArrayLike, y: ArrayLike, z: ArrayLike, levels: Sequence[Level] = ()
) -> SurfaceFit | None:
    """Fits a low order polynomial surface to `z` over two inputs, and traces where it is at each of `levels`.

    Args:
        x: The first input.
        y: The second input, one for each of `x`.
        z: The values fitted, one for each of `x`. All of the three have to be finite.
        levels: Values of z to trace, such as limits. Only the part of each line among the points is given.

    Returns:
        The surface, or `None` with too few points to fit, or a `z` that never changes.

    """
    across = np.asarray(x, dtype=np.float64)
    up = np.asarray(y, dtype=np.float64)
    surface = _surface(np.column_stack([across, up]), np.asarray(z, dtype=np.float64))
    if surface is None:
        return None
    return SurfaceFit(
        equation=_surface_equation(surface),
        tex=_surface_tex(surface),
        explained=surface.explained,
        contours=_contours(surface, across, up, levels),
    )


def _design(scaled: Numbers, powers: Sequence[tuple[int, ...]]) -> Numbers:
    return np.column_stack([np.prod(scaled ** np.asarray(p), axis=1) for p in powers])


@cache
def _terms(columns: int, degree: int) -> tuple[tuple[int, ...], ...]:
    """The power of each column in each term of a polynomial up to `degree`, the lowest terms first."""
    return tuple(
        sorted(
            (
                term
                for term in itertools.product(range(degree + 1), repeat=columns)
                if sum(term) <= degree
            ),
            key=lambda term: (sum(term), [-p for p in term]),
        )
    )


def _surface(inputs: Numbers, y: Numbers) -> _Surface | None:
    points, columns = inputs.shape
    total = float(np.sum((y - np.mean(y)) ** 2))
    if total == 0:
        return None
    # rounded, so the equation can name them exactly
    centers = np.array([float(_number(m)) for m in inputs.mean(axis=0)])
    spreads = inputs.std(axis=0)
    spreads[spreads == 0] = 1.0
    scaled = (inputs - centers) / spreads
    # an input with n different values determines no power of it from n up
    distinct = [np.unique(column).size for column in inputs.T]

    found: list[_Surface] = []
    for degree in range(1, MAX_SURFACE_DEGREE + 1):
        powers = [
            term
            for term in _terms(columns, degree)
            if all(p < n for p, n in zip(term, distinct))
        ]
        if points <= 2 * len(powers):
            break
        design = _design(scaled, powers)
        coefficients, _, rank, _ = np.linalg.lstsq(design, y, rcond=None)
        residual = y - design @ coefficients
        adjusted = 1 - float(residual @ residual) / total * (points - 1) / (
            points - int(rank)
        )
        found.append(
            _Surface(
                explained=min(max(adjusted, 0.0), 1.0),
                powers=powers,
                coefficients=coefficients,
                centers=centers,
                spreads=spreads,
            )
        )
    if not found:
        return None
    best = max(surface.explained for surface in found)
    return next(s for s in found if s.explained >= best - _SIMPLER_WITHIN)


def _surface_terms(
    surface: _Surface,
) -> list[tuple[float, list[tuple[str, float, int]]]]:
    """Each term a surface has: its coefficient with each input measured from its center, and the name, center and power of each input in it."""
    largest = float(np.max(np.abs(surface.coefficients)))
    own = surface.coefficients / np.prod(
        surface.spreads ** np.asarray(surface.powers), axis=1
    )
    return [
        (
            float(value),
            [
                (name, center, power)
                for name, center, power in zip("xy", surface.centers.tolist(), term)
                if power
            ],
        )
        for term, scaled, value in zip(surface.powers, surface.coefficients, own)
        # what is left of a term the data has none of is passed over
        if abs(scaled) > 1e-10 * largest
    ]


def _surface_equation(surface: _Surface) -> str:
    """`z = ...`, with each input measured from the center it was fitted about."""
    text = ""
    for value, inputs in _surface_terms(surface):
        factors = [
            (name if center == 0 else f"({name}{_signed(-center)})")
            + ("", "", "²", "³")[power]
            for name, center, power in inputs
        ]
        size = "·".join([_number(abs(value)), *factors])
        if text:
            text += f" {'-' if value < 0 else '+'} {size}"
        else:
            text = f"-{size}" if value < 0 else size
    return f"z = {text or '0'}"


def _surface_tex(surface: _Surface) -> list[str]:
    products = [
        (
            value,
            r" \cdot ".join(
                (name if center == 0 else f"({name}{_signed_tex(-center)})")
                + ("", "", "^{2}", "^{3}")[power]
                for name, center, power in inputs
            ),
        )
        for value, inputs in _surface_terms(surface)
    ]
    pieces = tex_sum(products) or ["0"]
    pieces[0] = f"z = {pieces[0]}"
    return pieces


def _among(
    x: Numbers, y: Numbers, grid_x: Numbers, grid_y: Numbers
) -> NDArray[np.bool_]:
    """Which points of a grid are inside the outline of the data, past which a surface is a guess."""
    from scipy.spatial import Delaunay, QhullError

    def unit_square(a: Numbers, b: Numbers) -> Numbers:
        return np.column_stack(
            [(a - x.min()) / np.ptp(x), (b - y.min()) / np.ptp(y)]
        ).astype(np.float64)

    try:
        outline = Delaunay(unit_square(x, y))
    except QhullError:
        # points along a line have no inside
        return np.zeros(grid_x.shape, dtype=bool)
    inside = outline.find_simplex(unit_square(grid_x.ravel(), grid_y.ravel())) >= 0
    return np.asarray(inside).reshape(grid_x.shape)


def _contours(
    surface: _Surface, x: Numbers, y: Numbers, levels: Sequence[Level]
) -> list[Contour]:
    lines = [Contour(level=level.name, value=level.y) for level in levels]
    if not lines or np.ptp(x) == 0 or np.ptp(y) == 0:
        return lines
    across = np.linspace(x.min(), x.max(), _GRID)
    up = np.linspace(y.min(), y.max(), _GRID)
    grid_x, grid_y = np.meshgrid(across, up)
    heights = surface.predict(
        np.column_stack([grid_x.ravel(), grid_y.ravel()])
    ).reshape(grid_x.shape)
    among = _among(x, y, grid_x, grid_y)
    if not among.any():
        return lines
    low, high = float(heights[among].min()), float(heights[among].max())
    wanted = sorted({line.value for line in lines if low < line.value < high})
    if not wanted:
        return lines

    # slow to import, and only a trade-off's lines need it
    from matplotlib.figure import Figure

    traced = (
        Figure()
        .subplots()
        .contour(across, up, np.ma.array(heights, mask=~among), levels=wanted)
    )
    pieces = dict(zip(wanted, traced.allsegs))
    for line in lines:
        for piece in pieces.get(line.value, []):
            if len(piece) > 1:
                corners = np.asarray(piece, dtype=np.float64)
                line.x.append([float(v) for v in corners[:, 0]])
                line.y.append([float(v) for v in corners[:, 1]])
    return lines
