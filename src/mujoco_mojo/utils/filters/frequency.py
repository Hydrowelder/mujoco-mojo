# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""Filters set by frequency or by width in time, and the spectrum of a signal, shared by the plot's filters and the Signal Lab.

Each stretch of a signal between missing samples is filtered on its own, and one too short to filter is left as it is. A time step that is not even is resampled to an even one and back.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Literal

import numpy as np
import polars as pl

from .calculus import values_of
from .logic import stretches

__all__ = [
    "BAND_MODES",
    "MODES",
    "frequency_filter",
    "gaussian",
    "padded_spectrum",
    "spectrum",
]

MODES = ("low_pass", "high_pass", "band_pass", "band_stop")
"""The kinds of `frequency_filter`."""

BAND_MODES = ("band_pass", "band_stop")
"""The kinds that pass or stop the frequencies between two edges."""

_BUTTER: dict[str, Literal["lowpass", "highpass", "bandpass", "bandstop"]] = {
    "low_pass": "lowpass",
    "high_pass": "highpass",
    "band_pass": "bandpass",
    "band_stop": "bandstop",
}

_WINDOWS = {
    "hann": np.hanning,
    "hamming": np.hamming,
    "blackman": np.blackman,
    "none": np.ones,
}

_EVEN = 1e-6
"""How far a step may be from the median one, as a share of it, and still count as even."""


def _series(name: str, values: np.ndarray) -> pl.Series:
    return pl.Series(name, values, dtype=pl.Float64).fill_nan(None)


def _per_stretch(
    signal: pl.Series,
    time: pl.Series,
    work: Callable[[np.ndarray, float], np.ndarray],
) -> pl.Series:
    """`signal` with `work` run over each stretch that has a value and a time at every sample, given the samples on an even step."""
    y = values_of(signal)
    t = values_of(time)
    result = y.copy()
    for first, past in stretches(np.isfinite(y) & np.isfinite(t)):
        if past - first < 2:
            continue
        times, values = t[first:past], y[first:past]
        steps = np.diff(times)
        if np.any(steps <= 0):
            raise ValueError("Time has to move forward.")
        step = float(np.median(steps))
        if np.allclose(steps, step, rtol=_EVEN, atol=0):
            result[first:past] = work(values, step)
            continue
        count = round((times[-1] - times[0]) / step) + 1
        grid = times[0] + step * np.arange(count)
        worked = work(np.interp(grid, times, values), step)
        result[first:past] = np.interp(times, grid, worked)
    return _series(signal.name, result)


def frequency_filter(
    signal: pl.Series,
    time: pl.Series,
    mode: str,
    cutoff: float,
    upper: float | None = None,
    order: int = 4,
    zero_phase: bool = True,
) -> pl.Series:
    """`signal` with the frequencies it holds above, below or between the given ones removed, by a Butterworth filter.

    `cutoff` is the one frequency of a low or high pass and the lower edge of a band, whose upper edge is `upper`, all in Hz. A zero phase filter runs forwards and backwards, so it adds no lag and has twice the steepness, and one that is not runs once, as a controller's filter does.

    Returns:
        The filtered signal.

    Raises:
        ValueError: If a frequency is not below half the sample rate, a band's edges are not in order, or time does not move forward.

    """
    from scipy.signal import butter, sosfilt, sosfiltfilt

    if mode not in MODES:
        raise ValueError(f'There is no frequency filter "{mode}".')
    band = mode in BAND_MODES
    if band and (upper is None or upper <= cutoff):
        raise ValueError(
            f"The upper edge, {upper} Hz, has to be above the lower one, {cutoff:g} Hz."
        )
    edges = [cutoff, upper] if band and upper is not None else [cutoff]

    def work(values: np.ndarray, step: float) -> np.ndarray:
        nyquist = 0.5 / step
        # a step is a float, so a frequency at the limit may be a hair under it
        if max(edges) >= nyquist * (1 - _EVEN):
            raise ValueError(
                f"{max(edges):g} Hz has to be below half the sample rate, {nyquist:g} Hz."
            )
        sos = butter(
            order,
            edges if band else edges[0],
            btype=_BUTTER[mode],
            fs=1 / step,
            output="sos",
        )
        # the filter pads its ends by this many samples
        if len(values) <= 3 * (2 * len(sos) + 1):
            return values
        return sosfiltfilt(sos, values) if zero_phase else sosfilt(sos, values)

    return _per_stretch(signal, time, work)


def gaussian(signal: pl.Series, time: pl.Series, width: float) -> pl.Series:
    """`signal` smoothed by a Gaussian whose standard deviation is `width` seconds, which adds no lag."""
    from scipy.ndimage import gaussian_filter1d

    def work(values: np.ndarray, step: float) -> np.ndarray:
        return gaussian_filter1d(values, width / step, mode="nearest")

    return _per_stretch(signal, time, work)


def spectrum(
    signal: pl.Series, time: pl.Series, window: str = "hann", remove_mean: bool = True
) -> tuple[pl.Series, pl.Series]:
    """The frequencies of a signal and the amplitude at each, so that a sine of amplitude A peaks at about A.

    An uneven time step is resampled to an even one. The transform runs from the first sample there is to the last, with any missing between them filled in from their neighbors.

    Returns:
        The frequencies and the amplitudes.

    Raises:
        ValueError: If there are fewer than two samples to work with, or time does not move forward.

    """
    t = time.cast(pl.Float64).to_numpy()
    y = signal.cast(pl.Float64).to_numpy()
    known = np.isfinite(t) & np.isfinite(y)
    if known.sum() < 2:
        raise ValueError("A spectrum needs at least two samples.")
    rows = np.flatnonzero(known)
    count = int(rows[-1] - rows[0]) + 1
    t, y = t[known], y[known]
    step = float(t[-1] - t[0]) / (count - 1)
    if step <= 0:
        raise ValueError("A spectrum needs time to move forward.")

    # an rfft takes its samples to be evenly spaced, so they are read off an even grid
    y = np.interp(t[0] + step * np.arange(count), t, y)
    if remove_mean:
        y = y - y.mean()
    weights = _WINDOWS.get(window, np.hanning)(count)
    amplitude = np.abs(np.fft.rfft(y * weights)) / weights.sum()

    # each frequency but zero, and the highest of an even count, also stands for its negative
    amplitude[1 : (count + 1) // 2] *= 2
    return (
        pl.Series("frequency", np.fft.rfftfreq(count, step)),
        pl.Series("amplitude", amplitude),
    )


def padded_spectrum(
    signal: pl.Series, time: pl.Series, window: str = "hann", remove_mean: bool = True
) -> tuple[pl.Series, pl.Series]:
    """The amplitudes and the frequencies of `spectrum`, each padded with missing samples to a row for every sample of `signal`, so that they can be saved as signals of the trial.

    Returns:
        The amplitudes and the frequencies.

    Raises:
        ValueError: As `spectrum` does.

    """
    frequencies, amplitudes = spectrum(signal, time, window, remove_mean)
    rows = len(signal)
    return (
        amplitudes.extend_constant(None, rows - len(amplitudes)),
        frequencies.extend_constant(None, rows - len(frequencies)),
    )
