"""
The derivative and integral of sampled signals, shared by the plot's filters and the Signal Lab.

Both work over the samples that have a value, so a missing one is bridged and stays missing in the result.
"""

from __future__ import annotations

import numpy as np
import polars as pl

__all__ = ["STILL", "derivative", "integral"]

STILL = 1e-4
"""A signal changing slower than this share of its fastest rate counts as not moving, so nothing can be differentiated against it there."""


def _values(series: pl.Series) -> np.ndarray:
    return series.cast(pl.Float64).to_numpy().astype(float)


def _series(name: str, values: np.ndarray) -> pl.Series:
    values = np.where(np.isfinite(values), values, np.nan)
    return pl.Series(name, values, dtype=pl.Float64).fill_nan(None)


def derivative(
    signal: pl.Series,
    wrt: pl.Series | None = None,
    time: pl.Series | None = None,
    dt: float = 0.001,
) -> pl.Series:
    """
    The rate of change of `signal` against `wrt`, or against time when there is no `wrt`.

    Each rate is taken from the samples on both sides. Against `wrt` it is the rate of the signal over the rate of `wrt`, missing where `wrt` is not moving. Without `time` the samples are `dt` apart.
    """
    y = _values(signal)
    t = np.arange(len(y)) * dt if time is None else _values(time)
    x = None if wrt is None else _values(wrt)
    keep = np.isfinite(y) & np.isfinite(t)
    if x is not None:
        keep &= np.isfinite(x)

    result = np.full(len(y), np.nan)
    if keep.sum() < 2:
        result[keep] = 0.0
        return _series(signal.name, result)
    # repeated times divide by zero, which comes out as missing
    with np.errstate(divide="ignore", invalid="ignore"):
        rate = np.gradient(y[keep], t[keep])
        if x is not None:
            along = np.gradient(x[keep], t[keep])
            speed = np.abs(along)
            fastest = np.max(speed, initial=0.0, where=np.isfinite(speed))
            rate = np.where(speed > STILL * fastest, rate / along, np.nan)
    result[keep] = rate
    return _series(signal.name, result)


def integral(
    signal: pl.Series,
    wrt: pl.Series | None = None,
    time: pl.Series | None = None,
    dt: float = 0.001,
) -> pl.Series:
    """
    The area under `signal` over `wrt`, or over time when there is no `wrt`, from zero at the first sample.

    Uses the trapezoidal rule. With neither `wrt` nor `time` the samples are `dt` apart.
    """
    y = _values(signal)
    along = wrt if wrt is not None else time
    x = np.arange(len(y)) * dt if along is None else _values(along)
    keep = np.isfinite(y) & np.isfinite(x)

    result = np.full(len(y), np.nan)
    kept = y[keep]
    if kept.size:
        steps = (kept[1:] + kept[:-1]) / 2 * np.diff(x[keep])
        result[keep] = np.concatenate(([0.0], np.cumsum(steps)))
    return _series(signal.name, result)
