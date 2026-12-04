"""
Least squares fits of curves to pairs of numbers, which the Mosaic overlays on a correlation's plot. A curve can be held to a point that physics fixes.

Every fit minimizes the squared error of the numbers as they are, not of their logarithms, so R² compares across kinds of curve. R² is taken about the mean even for a curve held to a point, so a point the data disagrees with shows as a low or negative R².
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import StrEnum

import numpy as np
from numpy.polynomial import Polynomial
from numpy.typing import ArrayLike, NDArray
from pydantic import BaseModel, Field
from scipy import optimize

__all__ = [
    "Crossing",
    "Fit",
    "FitKind",
    "FitPoint",
    "FitReport",
    "Level",
    "fit_curves",
]

CURVE_SAMPLES = 200

type Numbers = NDArray[np.float64]


class FitKind(StrEnum):
    """The shapes of curve that can be fitted."""

    LINEAR = "linear"
    QUADRATIC = "quadratic"
    CUBIC = "cubic"
    EXPONENTIAL = "exponential"
    LOGARITHMIC = "logarithmic"
    POWER = "power"


_DEGREES = {FitKind.LINEAR: 1, FitKind.QUADRATIC: 2, FitKind.CUBIC: 3}
_POSITIVE_X = (FitKind.LOGARITHMIC, FitKind.POWER)
_POSITIVE_Y = (FitKind.EXPONENTIAL, FitKind.POWER)


class FitPoint(BaseModel):
    """A point a curve is held to."""

    x: float
    y: float


class Level(BaseModel):
    """A value of y worth knowing where a curve reaches, such as a limit."""

    name: str
    y: float


class Crossing(BaseModel):
    """Where a curve reaches a level."""

    level: str
    y: float

    x: list[float]
    """Each x within the data's range at which the curve is at `y`, which is none when it does not get there."""


class Fit(BaseModel):
    """One curve fitted to the data."""

    kind: FitKind
    equation: str

    r2: float | None
    """The share of the variance of y the curve explains, or `None` when y never changes."""

    adjusted_r2: float | None
    """R² lowered for the number of parameters fitted, which is what to compare curves of different kinds by."""

    free_r2: float | None = None
    """For a curve held to a point, the R² of the same kind of curve without it, or `None` otherwise."""

    x: list[float]
    y: list[float]
    """Points along the curve, over the data and out to the point it is held to."""

    crossings: list[Crossing] = Field(default_factory=list)


class FitReport(BaseModel):
    """The curves asked for, and which kinds the data cannot take."""

    fits: list[Fit] = Field(default_factory=list)

    unavailable: dict[FitKind, str] = Field(default_factory=dict)
    """Why each kind that cannot be fitted cannot."""


@dataclass(frozen=True)
class _Curve:
    """A fitted curve."""

    predict: Callable[[Numbers], Numbers]
    solve: Callable[[float], list[float]]
    """Every x at which the curve is at a given y."""
    equation: str
    parameters: int


def fit_curves(
    x: ArrayLike,
    y: ArrayLike,
    kinds: Sequence[FitKind],
    *,
    through: FitPoint | None = None,
    levels: Sequence[Level] = (),
) -> FitReport:
    """
    Fits each of `kinds` to the points, leaving out the ones the data cannot take.

    Args:
        x: The values across.
        y: The values up, one for each of `x`. All of both have to be finite.
        kinds: The curves to fit.
        through: A point every curve has to pass through, such as an intercept physics requires, which is `FitPoint(x=0, y=...)`.
        levels: Values of y to report where each curve reaches.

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


def _polynomial_equation(coefficients: Numbers) -> str:
    """`y = ...` of coefficients from the constant up, highest power first."""
    text = ""
    for power in range(len(coefficients) - 1, -1, -1):
        value = float(coefficients[power])
        if value == 0:
            continue
        term = _number(abs(value)) + ("", "x", "x²", "x³")[power]
        if text:
            text += f" {'-' if value < 0 else '+'} {term}"
        else:
            text = f"-{term}" if value < 0 else term
    return f"y = {text or '0'}"


def _real_roots(polynomial: Polynomial) -> list[float]:
    roots = np.atleast_1d(polynomial.trim().roots())
    return [float(root.real) for root in roots if abs(root.imag) < 1e-9]


def _polynomial(
    x: Numbers, y: Numbers, degree: int, through: FitPoint | None
) -> _Curve:
    if through is None:
        # fitted on a scaled domain, which keeps the powers of a large x apart
        fitted = Polynomial.fit(x, y, degree)
        return _Curve(
            predict=lambda at: np.asarray(fitted(at), dtype=np.float64),
            solve=lambda level: _real_roots(fitted - level),
            equation=_polynomial_equation(
                np.asarray(fitted.convert().coef, dtype=np.float64)
            ),
            parameters=degree + 1,
        )

    # without a constant, in the distance from the point, so the curve cannot miss it
    about, height = through.x, through.y
    away = x - about
    scale = float(np.max(np.abs(away))) or 1.0
    terms = np.column_stack([(away / scale) ** k for k in range(1, degree + 1)])
    found = np.linalg.lstsq(terms, y - height, rcond=None)[0]
    shifted = Polynomial([height, *(c / scale ** (k + 1) for k, c in enumerate(found))])
    expanded = shifted(Polynomial([-about, 1.0]))
    return _Curve(
        predict=lambda at: np.asarray(shifted(at - about), dtype=np.float64),
        solve=lambda level: [r + about for r in _real_roots(shifted - level)],
        equation=_polynomial_equation(np.asarray(expanded.coef, dtype=np.float64)),
        parameters=degree,
    )


def _refine(
    model: Callable[[Numbers], Numbers], start: Sequence[float], y: Numbers
) -> Numbers:
    """The parameters of `model` with the least squared error, searched from `start`."""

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
    if through is None and np.isfinite(at_zero):
        equation = f"y = {_number(at_zero)}·e^({_number(rate)}x)"
    elif middle == 0:
        equation = f"y = {_number(scale)}·e^({_number(rate)}x)"
    else:
        equation = f"y = {_number(scale)}·e^({_number(rate)}(x{_signed(-middle)}))"
    return _Curve(
        predict=lambda at: scale * np.exp(rate * (at - middle)),
        solve=solve,
        equation=equation,
        parameters=2 if through is None else 1,
    )


def _logarithmic(x: Numbers, y: Numbers, through: FitPoint | None) -> _Curve:
    """`y = a ln(x) + c`, which is linear in its parameters."""
    if through is None:
        rate, height = (float(v) for v in np.polyfit(np.log(x), y, 1))
        about = 1.0
        equation = f"y = {_number(rate)}·ln(x){_signed(height)}"
    else:
        about, height = through.x, through.y
        logs = np.log(x / about)
        rate = float(np.sum(logs * (y - height)) / np.sum(logs**2))
        inside = "x" if about == 1 else f"x/{_number(about)}"
        equation = f"y = {_number(rate)}·ln({inside}){_signed(height)}"

    def solve(level: float) -> list[float]:
        if rate == 0:
            return []
        with np.errstate(over="ignore"):
            return [float(about * np.exp((level - height) / rate))]

    return _Curve(
        predict=lambda at: rate * np.log(at / about) + height,
        solve=solve,
        equation=equation,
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
    else:
        equation = f"y = {_number(scale)}·(x/{_number(about)})^{_number(exponent)}"
    return _Curve(
        predict=lambda at: scale * (at / about) ** exponent,
        solve=solve,
        equation=equation,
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
