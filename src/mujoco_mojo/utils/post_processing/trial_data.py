# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""Everything a trial saved, read into one `TrialData`, so a `post_process.py` does not read each file itself. It imports nothing of Trendify, so reading a trial stays light."""

from __future__ import annotations

import re
from collections.abc import Collection, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, ConfigDict, SkipValidation, TypeAdapter

from mujoco_mojo.stochas import DistributionDict, NamedValueDict
from mujoco_mojo.utils.dataframe import MojoDataFrame
from mujoco_mojo.utils.defaults import (
    NAMED_VALUES_FNAME,
    STOCHAS_DIR_NAME,
    STOCHAS_DISTS_FNAME,
)
from mujoco_mojo.utils.log import get_logger
from mujoco_mojo.utils.signal_metadata import ColumnMetadata
from mujoco_mojo.utils.statusing import (
    JOB_STATUS_FNAME,
    METRICS_FNAME,
    REQUIREMENTS_FNAME,
    TRIAL_STATUS_FNAME,
    JobStatus,
    MetricResult,
    RequirementResult,
    TrialStatus,
)

if TYPE_CHECKING:
    import trendify

    from mujoco_mojo.utils.post_processing.input_histograms import InputColors

logger = get_logger(__name__)

__all__ = [
    "TRIAL_FOLDER",
    "TrialData",
    "is_first_trial",
    "read_job_status",
    "trial_number",
    "trial_plan",
]

TRIAL_FOLDER = re.compile(r"trial_(\d+)$")

TELEMETRY_FNAME = "telemetry.parquet"


def trial_number(folder: Path) -> int | None:
    """The number in a trial folder's name, `None` for a folder that is not a trial's."""
    found = TRIAL_FOLDER.search(folder.name)
    return int(found[1]) if found else None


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


type Stamp = tuple[int, int]

_JOB_STATUSES: dict[Path, tuple[Stamp, JobStatus]] = {}
_DISTRIBUTIONS: dict[Path, tuple[Stamp, DistributionDict]] = {}


def _stamp(path: Path) -> Stamp | None:
    """When and how big `path` is, which changes whenever a job rewrites it, or `None` when it is not there."""
    try:
        stat = path.stat()
    except OSError:
        return None
    return stat.st_mtime_ns, stat.st_size


def _shared_job_status(job_dir: Path, *, warn: bool) -> JobStatus | None:
    """`read_job_status`, parsed again only when the file changes, since every trial of a job asks. The one object goes to every caller, so none may change it."""
    path = job_dir / JOB_STATUS_FNAME
    # stamped before reading, so a write in between is read again next time
    stamp = _stamp(path)
    if stamp is not None and (hit := _JOB_STATUSES.get(path)) and hit[0] == stamp:
        return hit[1]
    status = read_job_status(job_dir, warn=warn)
    if status is not None and stamp is not None:
        _JOB_STATUSES[path] = (stamp, status)
    return status


def trial_plan(job_dir: Path, *, warn: bool) -> tuple[int, int | None]:
    """How many trials the job has and the number of its first. From `job_status.json`, so a trial need not look at the others, else from the trial folders."""
    status = _shared_job_status(job_dir, warn=warn)
    if status is not None:
        return status.n_trial, min(status.trial_nums, default=None)
    numbers = sorted(
        n
        for folder in (job_dir / "trials").glob("trial_*")
        if (n := trial_number(folder)) is not None
    )
    return len(numbers), numbers[0] if numbers else None


def is_first_trial(trial_dir: Path) -> bool:
    """Whether `trial_dir` is the trial that adds what a plot needs only once: the lowest numbered trial of its job, which is the nominal run, trial 0, unless the job left it out."""
    trial_dir = trial_dir.resolve()
    _, first = trial_plan(trial_dir.parent.parent, warn=False)
    return first is not None and trial_number(trial_dir) == first


class TrialData(BaseModel):
    """What a trial saved: its telemetry and the metadata of each signal, what it drew for each input, how it measured and which requirements it met, and its status."""

    model_config = ConfigDict(
        arbitrary_types_allowed=True, use_attribute_docstrings=True
    )

    trial_num: int
    """The trial's number."""

    trial_dir: Path
    """The trial's folder."""

    is_first: bool
    """Whether this is the trial of the job that adds what a plot needs only once: its lowest numbered one, the nominal run."""

    df: SkipValidation[MojoDataFrame]
    """The trial's telemetry, as `MojoDataFrame.read_parquet` reads it."""

    column_metadata: dict[str, ColumnMetadata]
    """The unit, dimension and other metadata each column of `df` was recorded with."""

    named_values: NamedValueDict[Any]
    """What the trial drew for each input. Empty when it saved none."""

    requirements: list[RequirementResult]
    """How each requirement came out. Empty for a job that has none."""

    metrics: list[MetricResult]
    """What the trial measured. Empty for a job that has none."""

    status: TrialStatus | None
    """The trial's status, or `None` when it saved none or it cannot be read."""

    distributions: DistributionDict
    """What the inputs were drawn from, which the job saves once for all of its trials. Empty when it saved none."""

    job: JobStatus | None
    """The job's status: its type, seed, number of trials and the rest of what `job_status.json` holds. `None` when the job saved none or it cannot be read. Every trial of the job in a process is given the same object, which holds locks and caches that cannot be copied, so read it and do not change it."""

    @classmethod
    def read(cls, trial_dir: Path | str) -> TrialData:
        """Reads a trial folder, such as `<workdir>/trials/trial_0`.

        Returns:
            The trial's data.

        Raises:
            FileNotFoundError: If the trial has no telemetry, as one that failed before its runtime saved any.
            ValueError: If the folder is not a trial's, which is named `trial_<number>`.

        """
        trial_dir = Path(trial_dir).resolve()
        number = trial_number(trial_dir)
        if number is None:
            raise ValueError(
                f"{trial_dir.name} is not a trial folder, which is named trial_<number>"
            )
        telemetry = trial_dir / TELEMETRY_FNAME
        if not telemetry.exists():
            raise FileNotFoundError(
                f"{trial_dir.name} has no {TELEMETRY_FNAME}, so it failed before its runtime saved any"
            )

        named_values = NamedValueDict[Any]()
        if (path := trial_dir / NAMED_VALUES_FNAME).exists():
            named_values = NamedValueDict[Any].model_validate_json(path.read_bytes())
        distributions = _read_distributions(
            trial_dir.parent.parent / STOCHAS_DIR_NAME / STOCHAS_DISTS_FNAME
        )
        job_dir = trial_dir.parent.parent
        job = _shared_job_status(job_dir, warn=False)
        status = None
        if (path := trial_dir / TRIAL_STATUS_FNAME).exists():
            try:
                status = TrialStatus.model_validate_json(path.read_bytes())
            except ValueError as exc:
                logger.warning(f"Could not read {path}: {exc}")

        return cls(
            trial_num=number,
            trial_dir=trial_dir,
            is_first=is_first_trial(trial_dir),
            df=MojoDataFrame.read_parquet(telemetry),
            column_metadata=MojoDataFrame.read_column_metadata(telemetry),
            named_values=named_values,
            requirements=_read_results(
                trial_dir / REQUIREMENTS_FNAME,
                TypeAdapter(list[RequirementResult]),
            ),
            metrics=_read_results(
                trial_dir / METRICS_FNAME, TypeAdapter(list[MetricResult])
            ),
            status=status,
            distributions=distributions,
            job=job,
        )

    def input_histogram_records(
        self,
        *,
        bins: int | Mapping[str, int] | None = None,
        inputs: str | Collection[str] | None = None,
        categories: str | Collection[str] | None = None,
        colors: InputColors | None = None,
        renderer: trendify.Rastered | trendify.Vector | None = None,
        grid: trendify.Grid | None = None,
        pdf_fill: trendify.FillStyle | bool = True,
        figure_size: tuple[float, float] | None = None,
        tag_prefix: trendify.Tag | trendify.Tags = "inputs",
        warn: bool = True,
    ) -> trendify.RecordList:
        """The records of this trial's draws, the histograms and the table of inputs. Takes the options of `input_histograms.generate_records`, which this calls."""
        from mujoco_mojo.utils.post_processing import input_histograms

        return input_histograms.generate_records(
            self.trial_dir,
            bins=bins,
            inputs=inputs,
            categories=categories,
            colors=colors,
            renderer=renderer,
            grid=grid,
            pdf_fill=pdf_fill,
            figure_size=figure_size,
            tag_prefix=tag_prefix,
            warn=warn,
        )

    def output_statistics_records(
        self,
        *,
        inputs: str | Collection[str] | None = None,
        categories: str | Collection[str] | None = None,
        outputs: str | Collection[str] | None = None,
        min_correlation: float | None = None,
        max_plots: int = 20,
        include_terminated: bool = False,
        coverage: float | None = None,
        confidence: float | None = None,
        errors_fail: bool = False,
        allowed_failures: int | None = None,
        renderer: trendify.Rastered | trendify.Vector | None = None,
        grid: trendify.Grid | None = None,
        tag_prefix: trendify.Tag | trendify.Tags = "outputs",
        warn: bool = True,
    ) -> trendify.RecordList:
        """The records of the whole job's statistics, which only the job's first trial gives. Takes the options of `output_statistics.generate_records`, which this calls."""
        from mujoco_mojo.utils.post_processing import output_statistics

        return output_statistics.generate_records(
            self.trial_dir,
            inputs=inputs,
            categories=categories,
            outputs=outputs,
            min_correlation=min_correlation,
            max_plots=max_plots,
            include_terminated=include_terminated,
            coverage=coverage,
            confidence=confidence,
            errors_fail=errors_fail,
            allowed_failures=allowed_failures,
            renderer=renderer,
            grid=grid,
            tag_prefix=tag_prefix,
            warn=warn,
        )


def _read_distributions(path: Path) -> DistributionDict:
    """What the job's inputs were drawn from, empty when it saved none. The file is shared by every trial, so it is parsed again only when it changes, and each trial gets its own copy to change as it likes."""
    stamp = _stamp(path)
    if stamp is None:
        return DistributionDict()
    hit = _DISTRIBUTIONS.get(path)
    if hit is None or hit[0] != stamp:
        hit = (stamp, DistributionDict.model_validate_json(path.read_bytes()))
        _DISTRIBUTIONS[path] = hit
    return hit[1].model_copy(deep=True)


def _read_results[R](path: Path, adapter: TypeAdapter[list[R]]) -> list[R]:
    """The results saved in `path`, none when the job saved none."""
    return adapter.validate_json(path.read_bytes()) if path.exists() else []
