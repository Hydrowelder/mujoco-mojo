# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""Which groups of inputs explain most of a metric, by a low order surface over each group, searched a little at a time so that a long search can be watched and left."""

from __future__ import annotations

import itertools
import math
import time
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict

from mujoco_mojo.utils.curve_fits import added_p_value, explained_share

__all__ = [
    "EVERY_GROUP_UP_TO",
    "GROWN_FROM",
    "MAX_GROUP_SIZE",
    "GroupSearch",
    "InputGroup",
]

MAX_GROUP_SIZE = 6
"""The most inputs a group can have. A surface over more has more coefficients than most jobs have trials for."""

EVERY_GROUP_UP_TO = 20_000
"""The most groups of one size that are all fitted. A size with more is grown from the best of a smaller one. Pairs are always all fitted."""

GROWN_FROM = 25
"""How many of the best groups of a size are each tried with every other input, to grow the next size."""


class InputGroup(BaseModel):
    """Inputs and how much of a metric's variation they explain together."""

    model_config = ConfigDict(frozen=True, use_attribute_docstrings=True)

    inputs: list[str]
    """Column keys. The last is the one the group loses least without, and so on back to the first."""

    shares: list[float]
    """What the first input explains, then the first two, and so on to the whole group, from 0 to 1."""

    trials: int
    """How many trials the group was fitted over."""

    beyond_chance: bool
    """Whether the last input adds more than an unrelated one would be likely to, allowing for how many groups were searched."""


@dataclass
class GroupSearch:
    """A search for the groups of `size` inputs that explain most of `values`. Nothing is fitted until `advance`, and it is for one thread at a time."""

    inputs: Mapping[str, NDArray[np.float64]]
    """The draws of each input by its key, in table order."""

    values: NDArray[np.float64]
    """What is explained, one for each draw."""

    size: int
    """How many inputs each group has."""

    chance: float
    """How often unrelated inputs may pass for adding something."""

    done: int = field(default=0, init=False)
    """The fits made so far."""

    total: int = field(default=0, init=False)
    """About how many fits the search makes, exactly once it is finished."""

    finished: bool = field(default=False, init=False)
    """Whether the search is over."""

    _fits: dict[frozenset[str], tuple[float | None, int]] = field(
        default_factory=dict, init=False
    )
    _found: list[tuple[str, ...]] = field(default_factory=list, init=False)
    _steps: Iterator[None] = field(init=False)

    def __post_init__(self) -> None:
        """Checks the group size."""
        if not 2 <= self.size <= MAX_GROUP_SIZE:
            raise ValueError(
                f"A group has 2 to {MAX_GROUP_SIZE} inputs, not {self.size}"
            )
        count = len(self.inputs)
        first = self._first_size()
        grown = sum(
            GROWN_FROM * (count - k + 1) for k in range(first + 1, self.size + 1)
        )
        self.total = count + math.comb(count, first) + grown
        self._steps = self._search()

    @property
    def possible(self) -> int:
        """How many groups of this size there are."""
        return math.comb(len(self.inputs), self.size)

    @property
    def every(self) -> bool:
        """Whether every group of this size is fitted."""
        return self._first_size() == self.size

    @property
    def searched(self) -> int:
        """How many groups of this size were fitted, once finished."""
        return len(self._found)

    def advance(self, seconds: float | None = None) -> bool:
        """Fits groups for about `seconds`, or to the end when `None`.

        Args:
            seconds: How long to fit for. At least one fit is made.

        Returns:
            Whether the search is finished.

        """
        end = None if seconds is None else time.monotonic() + seconds
        for _ in self._steps:
            if end is not None and time.monotonic() >= end:
                return False
        self.finished = True
        self.total = self.done
        return True

    def leading(
        self, count: int | None = None
    ) -> list[tuple[list[str], list[float], int]]:
        """The inputs, shares and trials of the `count` groups that explain most, or of all of them, most first. See `InputGroup` for the order of each. None until finished."""
        found: Sequence[tuple[str, ...]] = self._found
        if count is not None:
            # more than asked for, since a group is given no less than its best part explains
            found = sorted(found, key=lambda group: -self._share(group))[: 2 * count]
        rows = [self._ordered(group) for group in found]
        return sorted(rows, key=lambda row: -row[1][-1])[:count]

    def best(self, count: int) -> list[InputGroup]:
        """The `count` groups that explain most, most first, each with whether its last input could be chance. None until finished."""
        groups: list[InputGroup] = []
        for order, shares, trials in self.leading(count):
            p_value = added_p_value(*self._points(order))
            groups.append(
                InputGroup(
                    inputs=order,
                    shares=shares,
                    trials=trials,
                    beyond_chance=p_value is not None
                    and p_value * self.searched < self.chance,
                )
            )
        return groups

    def _first_size(self) -> int:
        """The largest size up to the one asked for with few enough groups to fit them all."""
        count = len(self.inputs)
        return next(
            (
                k
                for k in range(self.size, 2, -1)
                if math.comb(count, k) <= EVERY_GROUP_UP_TO
            ),
            2,
        )

    def _points(
        self, keys: Sequence[str]
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """The draws of `keys`, a column each, and the values, of the trials that have all of them."""
        across = np.column_stack([self.inputs[key] for key in keys])
        rows = np.isfinite(self.values) & np.isfinite(across).all(axis=1)
        return across[rows], self.values[rows]

    def _fit(self, group: Iterable[str]) -> tuple[float | None, int]:
        members = frozenset(group)
        found = self._fits.get(members)
        if found is None:
            across, values = self._points([k for k in self.inputs if k in members])
            found = self._fits[members] = explained_share(across, values), values.size
        return found

    def _share(self, group: Iterable[str]) -> float:
        return self._fit(group)[0] or 0.0

    def _ordered(self, group: tuple[str, ...]) -> tuple[list[str], list[float], int]:
        left = list(group)
        dropped: list[str] = []
        while len(left) > 1:
            # drop the one the others explain most without, the later of a tie
            drop = max(
                reversed(left),
                key=lambda key: self._share(k for k in left if k != key),
            )
            left.remove(drop)
            dropped.append(drop)
        order = [*left, *reversed(dropped)]
        # more inputs cannot explain less, and a shortfall is only the price of more coefficients
        shares = list(
            itertools.accumulate(
                (self._share(order[:n]) for n in range(1, len(order) + 1)), max
            )
        )
        return order, shares, self._fit(group)[1]

    def _search(self) -> Iterator[None]:
        keys = list(self.inputs)
        for key in keys:
            self._fit([key])
            self.done += 1
            yield
        first = self._first_size()
        position = {key: i for i, key in enumerate(keys)}
        groups: list[tuple[str, ...]] = list(itertools.combinations(keys, first))
        for size in range(first, self.size + 1):
            if size > first:
                best = sorted(groups, key=lambda group: -self._share(group))
                # each of the best with each other input, in table order and no group twice
                groups = list(
                    dict.fromkeys(
                        tuple(sorted((*group, other), key=position.__getitem__))
                        for group in best[:GROWN_FROM]
                        for other in keys
                        if other not in group
                    )
                )
            for group in groups:
                self._fit(group)
                self.done += 1
                yield
        self._found = [group for group in groups if self._fit(group)[0] is not None]
