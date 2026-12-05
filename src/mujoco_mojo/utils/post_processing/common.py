"""What the record generators share: the color of each meaning, which trial of a job speaks for it, what its job status says, how many bins a count of trials gets, and the names and tags asked for."""

from __future__ import annotations

import math
import re
from collections.abc import Collection
from pathlib import Path

import trendify

from mujoco_mojo.utils.log import get_logger
from mujoco_mojo.utils.statusing import JOB_STATUS_FNAME, JobStatus

logger = get_logger(__name__)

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

TRIAL_FOLDER = re.compile(r"trial_(\d+)$")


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


def is_first_trial(trial_dir: Path) -> bool:
    """Whether `trial_dir` is the trial that adds what a plot needs only once: the lowest numbered trial of its job, which is the nominal run, trial 0, unless the job left it out."""
    trial_dir = trial_dir.resolve()
    _, first = trial_plan(trial_dir.parent.parent, warn=False)
    return first is not None and trial_number(trial_dir) == first


def read_job_status(job_dir: Path, *, warn: bool = True) -> JobStatus | None:
    """The job's `job_status.json`, or `None` when the workdir has none or it cannot be read. Only a file that is there and cannot be read is warned about, since a job without one is not wrong."""
    path = job_dir / JOB_STATUS_FNAME
    if not path.exists():
        return None
    try:
        return JobStatus.model_validate_json(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        if warn:
            logger.warning(
                f"Could not read {path} ({exc}), so the trials are counted from their folders"
            )
        return None


def rice_bins(n_trials: int) -> int:
    """Rice's rule, twice the cube root of the trial count. It needs no data, so every trial and every continuous input of a job gets the same bins, and it grows slowly enough for a Monte Carlo of thousands of trials."""
    # the rounding keeps float noise on a perfect cube (`cbrt(27)` is a hair over 3) from adding a bin
    return max(1, math.ceil(round(2 * math.cbrt(n_trials), 9)))


def trial_number(folder: Path) -> int | None:
    """The number in a trial folder's name, `None` for a folder that is not a trial's."""
    found = TRIAL_FOLDER.search(folder.name)
    return int(found[1]) if found else None


def trial_plan(job_dir: Path, *, warn: bool) -> tuple[int, int | None]:
    """How many trials the job has and the number of its first. From `job_status.json`, so a trial need not look at the others, else from the trial folders."""
    status = read_job_status(job_dir, warn=warn)
    if status is not None:
        return status.n_trial, min(status.trial_nums, default=None)
    numbers = sorted(
        n
        for folder in (job_dir / "trials").glob("trial_*")
        if (n := trial_number(folder)) is not None
    )
    return len(numbers), numbers[0] if numbers else None
