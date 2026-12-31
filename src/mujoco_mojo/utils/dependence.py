# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""Whether one column of numbers depends on another in any way, by the Hilbert-Schmidt independence criterion (HSIC) of their ranks, with Gaussian kernels and the gamma approximation of what chance gives (Gretton et al., 2008).

A rank correlation sees only one column rise or fall with another. This also sees a best value in the middle, a change in scatter alone, and failures at both ends of an input.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from pydantic import BaseModel

__all__ = ["CLEAR_P_VALUE", "MAX_TRIALS", "MIN_TRIALS", "AnyEffect", "any_effects"]

CLEAR_P_VALUE = 0.001
"""A p-value unrelated columns very rarely reach. Something picked out of a whole matrix is held to it, since a large one has cells that chance alone puts under the usual threshold."""

MIN_TRIALS = 20
"""The fewest rows the approximation of chance holds for."""

MAX_TRIALS = 1000
"""The most rows used, since the work and memory grow with their square. Past it a fixed random sample is taken."""

type Numbers = NDArray[np.float64]


class AnyEffect(BaseModel):
    """How much one column depends on another."""

    strength: float
    """From 0 for no dependence to 1."""

    p_value: float
    """The chance of a dependence this strong between unrelated columns."""

    trials: int
    """How many rows it was measured on."""


@dataclass(frozen=True)
class _Kernel:
    """How alike each two rows of a column are, which is worked out once for a column and used against many."""

    centered: Numbers
    """The similarities, with the mean of each row and column taken out."""

    norm: float
    mean: float
    """The mean similarity of two different rows."""

    @classmethod
    def of(cls, values: Numbers) -> _Kernel:
        from scipy import stats

        count = values.size
        ranks = (stats.rankdata(values) - 0.5) / count
        apart = (ranks[:, None] - ranks[None, :]) ** 2
        alike = np.exp(-apart / np.median(apart[apart > 0]))
        row = alike.mean(axis=0)
        centered = alike - row[None, :] - row[:, None] + row.mean()
        # every row is wholly like itself, which the mean leaves out
        mean = float((alike.sum() - count) / (count * (count - 1)))
        return cls(centered=centered, norm=float(np.linalg.norm(centered)), mean=mean)


def _compare(first: _Kernel, second: _Kernel) -> AnyEffect:
    from scipy import stats

    n = first.centered.shape[0]
    product = first.centered * second.centered
    cross = float(product.sum())
    # the variance and mean of the statistic when the columns are unrelated
    squares = (product / 6) ** 2
    variance = float(squares.sum() - np.trace(squares)) / (n * (n - 1))
    variance *= 72 * (n - 4) * (n - 5) / (n * (n - 1) * (n - 2) * (n - 3))
    expected = (1 + first.mean * second.mean - first.mean - second.mean) / n
    p_value = 1.0
    if variance > 0 and expected > 0:
        p_value = float(
            stats.gamma.sf(
                cross / n, expected**2 / variance, scale=variance * n / expected
            )
        )
    strength = cross / (first.norm * second.norm)
    return AnyEffect(strength=min(max(strength, 0.0), 1.0), p_value=p_value, trials=n)


def any_effects(
    inputs: Sequence[ArrayLike], output: ArrayLike
) -> list[AnyEffect | None]:
    """How much `output` depends on each of `inputs`, in their order.

    Each uses the rows where both it and `output` are finite, and is `None` with fewer than `MIN_TRIALS` of them or when either never changes.

    Args:
        inputs: Columns of numbers, each as long as `output`.
        output: The column they are compared with.

    Returns:
        The effect of each input, or `None`.

    """
    up = np.asarray(output, dtype=np.float64)
    # the output's kernel serves every input that is missing the same rows
    own: dict[bytes, _Kernel] = {}
    found: list[AnyEffect | None] = []
    for values in inputs:
        across = np.asarray(values, dtype=np.float64)
        rows = np.flatnonzero(np.isfinite(across) & np.isfinite(up))
        if rows.size > MAX_TRIALS:
            rows = np.sort(
                np.random.default_rng(0).choice(rows, MAX_TRIALS, replace=False)
            )
        if rows.size < MIN_TRIALS or np.ptp(across[rows]) == 0 or np.ptp(up[rows]) == 0:
            found.append(None)
            continue
        key = rows.tobytes()
        if key not in own:
            own[key] = _Kernel.of(up[rows])
        found.append(_compare(_Kernel.of(across[rows]), own[key]))
    return found
