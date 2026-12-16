"""
Trimming and logic on sampled signals, shared by the plot's filters and the Signal Lab.

A sample is true when it is not zero, and missing when it is null or NaN.
"""

from __future__ import annotations

import numpy as np
import polars as pl

from .calculus import values_of

__all__ = [
    "OPERATORS",
    "combine",
    "edge",
    "held",
    "invert",
    "latch",
    "select",
    "stretches",
    "trim",
]

OPERATORS = ("and", "or", "xor")
"""The ways `combine` can join signals."""

_ROUNDING = 1e-9
"""Sample times are floats, so a duration this much short of the one asked for counts."""


def _series(name: str, values: np.ndarray) -> pl.Series:
    return pl.Series(name, values, dtype=pl.Float64).fill_nan(None)


def _truth(signal: pl.Series) -> tuple[np.ndarray, np.ndarray]:
    """Which samples are true, and which are missing. A missing one is not true."""
    values = values_of(signal)
    missing = np.isnan(values)
    return (values != 0) & ~missing, missing


def _flags(name: str, truth: np.ndarray, missing: np.ndarray) -> pl.Series:
    return _series(name, np.where(missing, np.nan, truth.astype(float)))


def stretches(present: np.ndarray) -> list[tuple[int, int]]:
    """The first row and the row past the last of each run of True."""
    padded = np.concatenate(([False], present, [False]))
    bounds = np.flatnonzero(padded[1:] != padded[:-1]).tolist()
    return list(zip(bounds[::2], bounds[1::2], strict=True))


def trim(
    signal: pl.Series,
    time: pl.Series | None = None,
    start: float | None = None,
    end: float | None = None,
    where: pl.Series | None = None,
    equals: float | None = None,
) -> pl.Series:
    """
    `signal` with the samples that are not wanted made missing.

    A sample is kept from `start` to `end`, both in the units of `time`, and where `where` equals `equals`, or is true when there is no `equals`. A missing condition removes the sample. Without `time` the bounds are not applied.
    """
    values = values_of(signal)
    keep = np.ones(len(values), dtype=bool)
    if time is not None:
        t = values_of(time)
        if start is not None:
            keep &= t >= start
        if end is not None:
            keep &= t <= end
    if where is not None:
        if equals is None:
            keep &= _truth(where)[0]
        else:
            keep &= values_of(where) == equals
    return _series(signal.name, np.where(keep, values, np.nan))


def combine(operator: str, signals: list[pl.Series]) -> pl.Series:
    """
    Whether all (`and`), any (`or`) or an odd number (`xor`) of the signals are true at each sample.

    A sample missing from any of them is missing from the result.
    """
    pairs = [_truth(signal) for signal in signals]
    truth = np.array([pair[0] for pair in pairs])
    missing = np.array([pair[1] for pair in pairs]).any(axis=0)
    match operator:
        case "or":
            result = truth.any(axis=0)
        case "xor":
            result = truth.sum(axis=0) % 2 == 1
        case _:
            result = truth.all(axis=0)
    return _flags(signals[0].name, result, missing)


def invert(signal: pl.Series) -> pl.Series:
    """True where `signal` is not."""
    truth, missing = _truth(signal)
    return _flags(signal.name, ~truth, missing)


def select(condition: pl.Series, then: pl.Series, otherwise: pl.Series) -> pl.Series:
    """`then` where `condition` is true and `otherwise` where it is not. Missing where the condition or the chosen sample is."""
    truth, missing = _truth(condition)
    chosen = np.where(truth, values_of(then), values_of(otherwise))
    return _series(then.name, np.where(missing, np.nan, chosen))


def latch(signal: pl.Series) -> pl.Series:
    """True from the first time `signal` is."""
    truth, missing = _truth(signal)
    return _flags(signal.name, np.logical_or.accumulate(truth), missing)


def held(signal: pl.Series, time: pl.Series, seconds: float) -> pl.Series:
    """True once `signal` has been true for `seconds` without a break. A false or missing sample starts the count again."""
    truth, missing = _truth(signal)
    t = values_of(time)
    result = np.zeros(len(truth), dtype=bool)
    for first, past in stretches(truth):
        result[first:past] = t[first:past] - t[first] >= seconds - _ROUNDING
    return _flags(signal.name, result, missing)


def edge(signal: pl.Series) -> pl.Series:
    """True on the samples where `signal` turns true, going by the last sample there was, so never on the first."""
    truth, missing = _truth(signal)
    known = truth[~missing]
    turned = np.zeros(len(known), dtype=bool)
    turned[1:] = known[1:] & ~known[:-1]
    result = np.zeros(len(truth), dtype=bool)
    result[~missing] = turned
    return _flags(signal.name, result, missing)
