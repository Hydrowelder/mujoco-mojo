"""
The frequencies in a signal, for the Signal Lab's FFT node.
"""

from __future__ import annotations

import numpy as np
import polars as pl

__all__ = ["spectrum"]

_WINDOWS = {
    "hann": np.hanning,
    "hamming": np.hamming,
    "blackman": np.blackman,
    "none": np.ones,
}


def spectrum(
    signal: pl.Series, time: pl.Series, window: str = "hann", remove_mean: bool = True
) -> tuple[pl.Series, pl.Series]:
    """
    The frequencies of a signal and the amplitude at each, so that a sine of amplitude A peaks at about A.

    An uneven time step is resampled to an even one. The transform runs from the first sample there is to the last, with any missing between them filled in from their neighbors.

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
