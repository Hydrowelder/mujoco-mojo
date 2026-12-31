# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""Removing spikes and drift from a signal, shared by the plot's filters and the Signal Lab.

A missing sample stays missing and counts for nothing.
"""

from __future__ import annotations

import numpy as np
import polars as pl

from .calculus import values_of
from .logic import stretches

__all__ = ["detrend", "hampel"]

MAD_SCALE = 1.4826
"""What turns the median absolute deviation into a standard deviation for a normal distribution."""


def hampel(signal: pl.Series, window: int, sigmas: float) -> pl.Series:
    """`signal` with each outlier replaced by the median around it.

    A sample is an outlier when it is more than `sigmas` scaled median absolute deviations from the median of the `window` samples centered on it. Each stretch between missing samples is taken alone.

    Returns:
        The cleaned signal.

    """
    values = values_of(signal)
    result = values.copy()
    for first, past in stretches(np.isfinite(values)):
        part = pl.Series(values[first:past])
        median = part.rolling_median(window, center=True, min_samples=1)
        deviation = (part - median).abs()
        spread = deviation.rolling_median(window, center=True, min_samples=1)
        outlier = (deviation > sigmas * MAD_SCALE * spread).to_numpy()
        result[first:past] = np.where(outlier, median.to_numpy(), part.to_numpy())
    return pl.Series(signal.name, result, dtype=pl.Float64).fill_nan(None)


def detrend(signal: pl.Series, time: pl.Series | None, order: int) -> pl.Series:
    """`signal` with a polynomial of degree `order` fitted to it against `time` subtracted, or against the sample number without one.

    Returns:
        The detrended signal.

    Raises:
        ValueError: If there are not more samples than the degree.

    """
    values = values_of(signal)
    x = np.arange(len(values), dtype=float) if time is None else values_of(time)
    known = np.isfinite(values) & np.isfinite(x)
    if known.sum() <= order:
        raise ValueError(f"A trend of degree {order} needs more than {order} samples.")
    fit = np.polynomial.Polynomial.fit(x[known], values[known], order)
    result = np.where(known, values - fit(np.where(known, x, 0.0)), np.nan)
    return pl.Series(signal.name, result, dtype=pl.Float64).fill_nan(None)
