"""What the record generators share: the color of each meaning, which trial of a job speaks for it, what its job status says, how many bins a count of trials gets, and the names and tags asked for."""

from __future__ import annotations

import math
from collections.abc import Collection

import trendify

from mujoco_mojo.utils.post_processing.trial_data import (
    is_first_trial,
    read_job_status,
    trial_number,
    trial_plan,
)

__all__ = [
    "DRAWN",
    "IDEAL",
    "INK",
    "LIMIT",
    "NOMINAL",
    "as_names",
    "as_tag_prefixes",
    "is_first_trial",
    "read_job_status",
    "rice_bins",
    "trial_number",
    "trial_plan",
]

# one color for each meaning, so a color reads the same on every plot
# what the trials drew or measured, and a trial that passed
DRAWN = trendify.Color.CYAN_600
# the nominal run
NOMINAL = trendify.Color.ROSE_500
# what is computed and not measured, such as an ideal distribution, a bound or a fit
IDEAL = trendify.Color.VIOLET_600
# a limit, and a trial that failed one
LIMIT = trendify.Color.AMBER_500
INK = "#191919"


def as_names(names: str | Collection[str] | None) -> frozenset[str] | None:
    """The names to select, with a lone name taken as one name and not as its letters."""
    if names is None:
        return None
    return frozenset([names] if isinstance(names, str) else names)


def as_tag_prefixes(
    tag_prefix: trendify.Tag | trendify.Tags,
) -> tuple[tuple[str | int, ...], ...]:
    """The prefixes a record generator's `tag_prefix` names. A tuple is one tag and a list is several, so each place the plots go is a tuple."""
    tags = tag_prefix if isinstance(tag_prefix, list) else [tag_prefix]
    return tuple(tag if isinstance(tag, tuple) else (tag,) for tag in tags)


def rice_bins(n_trials: int) -> int:
    """Rice's rule, twice the cube root of the trial count. It needs no data, so every trial and every continuous input of a job gets the same bins, and it grows slowly enough for a Monte Carlo of thousands of trials."""
    # the rounding keeps float noise on a perfect cube (`cbrt(27)` is a hair over 3) from adding a bin
    return max(1, math.ceil(round(2 * math.cbrt(n_trials), 9)))
