# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""The status of trials and jobs, as saved to disk."""

from __future__ import annotations

import getpass
import math
import threading
import time
import uuid
from collections import Counter, defaultdict
from collections.abc import Callable, Generator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from enum import StrEnum
from importlib.metadata import version
from pathlib import Path
from statistics import median
from typing import Any, Literal, TypedDict

from pydantic import Field, PrivateAttr, computed_field, field_validator
from tabulate import tabulate

from mujoco_mojo.base import MojoBaseModel
from mujoco_mojo.meta import REPO_URL
from mujoco_mojo.stochas import UnitDescriptor
from mujoco_mojo.typing import Direction
from mujoco_mojo.utils.log import get_logger

__all__ = [
    "FAILED_COMPLETIONS",
    "JOB_STATUS_FNAME",
    "METRICS_FNAME",
    "REQUIREMENTS_FNAME",
    "TIMED_COMPLETIONS",
    "TRIAL_STATUS_FNAME",
    "Completion",
    "ExecutionMode",
    "JobStatus",
    "JobType",
    "MetricResult",
    "RequirementResult",
    "StepStatus",
    "TrialStatus",
    "average_metrics",
    "combine_requirements",
    "limits_text",
]

logger = get_logger(__name__)

Step = Literal["pending", "generating", "solving", "done"]
"""Steps a trial can have"""

TRIAL_STATUS_FNAME = "trial_status.json"
"""Filename of trial status files."""

JOB_STATUS_FNAME = "job_status.json"
"""Filename of job status files."""

REQUIREMENTS_FNAME = "requirements.json"
"""Filename of per-trial requirement result files."""

METRICS_FNAME = "metrics.json"
"""Filename of per-trial metric result files."""

REPORT_FOLD_AFTER = 30
"""A report names the trials of a section on a line of their own up to this many, and folds the list away beyond it."""


class JobType(StrEnum):
    """Which `mujoco-mojo run` subcommand (or the reloaded viewer) produced a job."""

    MONTE_CARLO = "monte_carlo"
    """A `mujoco-mojo run monte-carlo` job: many trials sampled from randomized parameters."""

    OPTIMIZE = "optimize"
    """A `mujoco-mojo run optimization` job: trials driven by a parameter search/optimizer."""

    RELOADED = "reloaded"
    """A `mujoco-mojo reloaded` job: interactive live-reload viewer, not a batch of trials."""


class ExecutionMode(StrEnum):
    """Where a job's trials actually run."""

    LOCAL = "local"
    """Trials run as local processes/threads on the machine that launched the job."""

    SLURM = "slurm"
    """Trials are submitted as SLURM jobs to a cluster scheduler."""


class Completion(StrEnum):
    """How a trial ended, from "still running" through the different ways it can finish."""

    INCOMPLETE = "incomplete"
    """Neither completed nor failed. Indicates the process is ongoing."""

    SUCCESS = "success"
    """Completed successfully; all requirements passed (or none were registered)."""

    FAILURE = "failure"
    """Completed without exceptions but one or more requirements failed."""

    TERMINATED = "terminated"
    """Stopped early via `SimulationStopped` (user request or terminating requirement). Counted as a requirement failure in job statistics, not an error."""

    ERROR = "error"
    """An unhandled exception was raised while processing the trial. Distinct from `FAILURE`: the run broke, it did not merely miss its requirements."""


REPORT_INTERVAL = 5.0
"""The fewest seconds between the reports a running job writes after its trials. The last one is always written."""

FAILED_COMPLETIONS = {Completion.FAILURE, Completion.TERMINATED}
"""Completion states counted as requirement failures (the trial ran, but requirements were not met)."""

TIMED_COMPLETIONS = {Completion.SUCCESS} | FAILED_COMPLETIONS
"""Completion states whose durations feed `average_trial_duration` and throughput estimates. Errored trials are excluded because a run that crashed (possibly instantly) says nothing about how long a real trial takes."""


class RequirementResult(MojoBaseModel):
    """Result of a single requirement check evaluated at the end of a trial."""

    name: str
    """Name of the requirement."""

    passed: bool
    """Whether the requirement was satisfied."""

    message: str
    """Human-readable message from the requirement function."""

    comment: str = ""
    """What the requirement checks, which the Dojo shows beside its name in the pickers. Empty when it was not described."""

    decided_at: float = 0.0
    """Simulation time at which the verdict was determined: the time of the first live failure, the time it latched, or the trial's final sim time for a plain end-of-trial verdict."""

    every: int | None = None
    """Live-check cadence the requirement was registered with (steps), or `None` if it only ran once at end-of-trial."""

    terminate_on_fail: bool = False
    """Whether a failing live check was configured to end the simulation early."""

    terminate_on_pass: bool = False
    """Whether a passing live check was configured to end the simulation early."""

    latch_on_fail: bool = False
    """Whether the check stopped being re-evaluated once it first failed."""

    latch_on_pass: bool = False
    """Whether the check stopped being re-evaluated once it first passed."""


def limits_text(lower: float | None, upper: float | None, unit: str) -> str:
    """A metric's limits, as `must be >= 2 m and <= 3 m`, or empty without any. `unit` is written after each number as it is given."""
    limits = " and ".join(
        f"{sign} {limit:g}{unit}"
        for sign, limit in ((">=", lower), ("<=", upper))
        if limit is not None
    )
    return f"must be {limits}" if limits else ""


class MetricResult(MojoBaseModel):
    """A number measured at the end of a trial."""

    name: str
    """Name of the metric."""

    value: float | None
    """The measured number, in `unit`, or `None` when the metric gave none."""

    unit: UnitDescriptor | None = None
    """Unit of `value`, `lower` and `upper`, which Pint can convert from by its name. `None` for a metric registered without one, whose numbers are as its function gave them."""

    lower: float | None = None
    """Least passing value, or `None` for no lower limit."""

    upper: float | None = None
    """Greatest passing value, or `None` for no upper limit."""

    direction: Direction | None = None
    """Which way is better for this metric, which the Dojo compares metrics by unless told otherwise. `None` for neither."""

    comment: str = ""
    """What the metric measures, which the Dojo shows beside its name in the pickers. Empty when it was not described."""

    message: str = ""
    """What the metric function said about the value. When it said nothing, why there is no value, or empty."""

    verdict: bool | None = None
    """The metric's verdict as a requirement, which live checks can decide differently from `value`. `None` without limits."""

    @property
    def passed(self) -> bool | None:
        """Whether the metric passed, or `None` for a metric without limits."""
        return self.within_limits if self.verdict is None else self.verdict

    @property
    def within_limits(self) -> bool | None:
        """Whether `value` is within the limits, or `None` for a metric without limits. A limited metric with no value is not."""
        if self.lower is None and self.upper is None:
            return None
        if self.value is None:
            return False
        return (self.lower is None or self.value >= self.lower) and (
            self.upper is None or self.value <= self.upper
        )

    @property
    def unit_suffix(self) -> str:
        """The unit as it follows a number, such as ` inch`, or empty without one."""
        return f" {self.unit}" if self.unit else ""

    @property
    def value_text(self) -> str:
        """`value` to six digits with its unit, or `no value`."""
        if self.value is None:
            return "no value"
        return f"{self.value:.6g}{self.unit_suffix}"


def average_metrics(
    evaluations: Sequence[Sequence[MetricResult]],
) -> list[MetricResult]:
    """The metrics of a trial that was evaluated several times, one result for each metric named in `evaluations`, whose value is the mean of the evaluations that gave one.

    The last evaluation that has the metric gives the rest, such as its unit, limits and direction. The verdict is left to the mean, since an evaluation's own says nothing of it. A metric no evaluation gave a number for stays as the last one had it.

    Returns:
        The averaged metrics.

    """
    averaged: list[MetricResult] = []
    for name in dict.fromkeys(
        metric.name for evaluation in evaluations for metric in evaluation
    ):
        results = [
            metric
            for evaluation in evaluations
            for metric in evaluation
            if metric.name == name
        ]
        last = results[-1]
        values = [metric.value for metric in results if metric.value is not None]
        if len(evaluations) == 1 or not values:
            averaged.append(last)
            continue
        message = (
            f"mean of {len(evaluations)} evaluations"
            if len(values) == len(evaluations)
            else f"mean of {len(values)} of {len(evaluations)} evaluations"
        )
        averaged.append(
            last.model_copy(
                update={
                    "value": math.fsum(values) / len(values),
                    "message": message,
                    "verdict": None,
                }
            )
        )
    return averaged


def combine_requirements(
    evaluations: Sequence[Sequence[RequirementResult]],
    metrics: Sequence[MetricResult],
) -> list[RequirementResult]:
    """The requirements of a trial that was evaluated several times, one result for each requirement named in `evaluations`.

    A metric's limits are judged on its mean in `metrics`, the averaged results. Any other requirement passes when it passed in every evaluation.

    Returns:
        The combined requirements.

    """
    judged = {metric.name: metric for metric in metrics if metric.passed is not None}
    combined: list[RequirementResult] = []
    for name in dict.fromkeys(
        result.name for evaluation in evaluations for result in evaluation
    ):
        results = [
            result
            for evaluation in evaluations
            for result in evaluation
            if result.name == name
        ]
        last = results[-1]
        if len(evaluations) == 1:
            combined.append(last)
        elif (metric := judged.get(name)) is not None:
            combined.append(
                last.model_copy(
                    update={"passed": bool(metric.passed), "message": metric.message}
                )
            )
        else:
            failed = [result for result in results if not result.passed]
            combined.append(
                last.model_copy(
                    update={
                        "passed": not failed,
                        "message": f"passed in {len(results) - len(failed)} of {len(results)} evaluations",
                        "decided_at": (failed or results)[-1].decided_at,
                    }
                )
            )
    return combined


class StepStatus(MojoBaseModel):
    """The timing of one step of a trial."""

    started: datetime | None = None
    """Time the step started.

    A `None` value indicates the step has not begun."""

    elapsed: float | None = None
    """Time the step took to run.

    A `None` value indicates the step has not completed. This value is not updated throughout the step's execution (i.e., if the step is in progress, this value will still report `None`)."""

    @property
    def td(self) -> timedelta | None:
        """Time delta object provided by `datetime`."""
        if self.elapsed is not None:
            return timedelta(seconds=self.elapsed)
        return None


class TimelineBin(TypedDict):
    t: float
    """The time the bin starts."""
    label: str
    """The bin's label."""
    n_success: int
    """Trials that succeeded."""
    n_failed: int
    """Trials that failed."""
    n_error: int
    """Trials that errored."""
    n_running: int
    """Trials running."""
    n_pending: int
    """Trials not yet started."""


class RequirementSummary(TypedDict):
    name: str
    """The requirement's name."""
    n_passed: int
    """Trials that passed it."""
    n_failed: int
    """Trials that failed it."""
    n_trials: int
    """Trials with a verdict."""
    pass_rate: float
    """The share that passed."""


class TrialStatus(MojoBaseModel):
    """Persistant state of a single trial, saved to disk."""

    trial_num: int
    """Trial number identifier."""

    step: Step = "pending"
    """The current step of the trial."""

    completion: Completion = Completion.INCOMPLETE
    """The overall completion type.

    Included here so that the MojoRunner can set the bulk status of the job with a try-except block."""

    pending: StepStatus = Field(default=StepStatus(started=datetime.now(UTC)))
    """Pending step.

    This is not really a real "step", it is really just an indicator the MuJoCo Mojo is waiting to run this trial."""

    generating: StepStatus = Field(default_factory=StepStatus)
    """Generation step.

    - Information on times during which the job sequencer is generating XML (not yet running MuJoCo).
    - This step must be completed before moving to `solving`.
    - It is the first step in the sequence."""

    solving: StepStatus = Field(default_factory=StepStatus)
    """Solving step.

    - Information on times during which the job sequencer is running MuJoCo.
    - This step is the second step in the sequence.
    - Completion of the step is the end of the trial."""

    requirements: list[RequirementResult] = Field(default_factory=list)
    """Results of all requirement checks evaluated at the end of this trial."""

    metrics: list[MetricResult] = Field(default_factory=list)
    """Numbers measured at the end of this trial."""

    score: float | None = None
    """What the objective gave this trial in an optimization, the mean over its evaluations. `None` for a trial that is not part of an optimization, one that had no run worth scoring, or one not scored yet."""

    generation: int | None = None
    """Which generation of a generational sampler (`cmaes`, `nsgaii`, `nsgaiii`) proposed this trial, counted from 0. `None` for any other sampler, and for the first trial, which is the nominal values and not proposed by the sampler."""

    _path: Path | None = PrivateAttr(default=None)
    """Where this status file is serialized."""

    def record_score(self, score: float) -> None:
        """Keeps `score` on the trial and saves it. A score that is not a finite number, which is what a trial with no run worth scoring gets, is not kept."""
        self.score = score if math.isfinite(score) else None
        if self._path is not None:
            self.dump_to_path(self._path)

    @computed_field
    @property
    def requirements_passed(self) -> bool | None:
        """True if all requirements passed, False if any failed, None if no requirements were registered."""
        if not self.requirements:
            return None
        return all(r.passed for r in self.requirements)

    @contextmanager
    def record_step(self, step_name: Step) -> Generator[None, Any, None]:
        """Times a step and records it in the status."""
        # get the current step to update
        self.step = step_name

        match step_name:
            case "pending":
                step = self.pending
            case "generating":
                step = self.generating
            case "solving":
                step = self.solving
            case _:
                logger.warning(f"There is no step associated with {step_name}")
                return

        if self._path is None:
            msg = "Unable to record a step for trial since no serialization path was provided."
            logger.error(msg)
            raise ValueError(msg)
        self._path.parent.mkdir(parents=True, exist_ok=True)

        # steps which are a completion state should not be updated further, they should be done
        if isinstance(step, Completion):
            raise TypeError("Status of step was Completion")

        # configure the step status
        step.started = datetime.now(UTC)
        start_time = time.perf_counter()

        self.dump_to_path(self._path)

        try:
            # run the code inside the `with` block
            yield
        finally:
            # teardown: record duration even if the block failed
            step.elapsed = time.perf_counter() - start_time
            self.dump_to_path(self._path)

    def include_earlier_run(self, earlier: TrialStatus) -> None:
        """Adds to each step the time an earlier run of this trial spent in it, and saves the result. An optimization trial runs once for each of its `evals_per_trial` but keeps one status."""
        for step, before in (
            (self.pending, earlier.pending),
            (self.generating, earlier.generating),
            (self.solving, earlier.solving),
        ):
            if before.started is None:
                continue
            if step.started is None or before.started < step.started:
                step.started = before.started
            if before.elapsed is not None:
                step.elapsed = (step.elapsed or 0.0) + before.elapsed
        if self._path is not None:
            self.dump_to_path(self._path)

    @property
    def td(self) -> timedelta:
        """The current timedelta for the trial to be completed. Incomplete steps are assumed to have 0 runtime."""
        pending = self.pending.td if self.pending.td is not None else timedelta()
        generating = (
            self.generating.td if self.generating.td is not None else timedelta()
        )
        solving = self.solving.td if self.solving.td is not None else timedelta()
        return pending + generating + solving

    @property
    def ended(self) -> datetime | None:
        """When the latest finished step of this trial ended, or `None` if no step has finished. For a trial that has completed, this is when it finished."""
        ends = [
            step.started + timedelta(seconds=step.elapsed)
            for step in (self.pending, self.generating, self.solving)
            if step.started is not None and step.elapsed is not None
        ]
        return max(ends, default=None)

    @property
    def run_started(self) -> datetime | None:
        """When the trial began generating or solving, whichever came first, or `None` if it has not begun. A trial that is only claimed (just `pending` has a start) has not begun running."""
        starts = [
            step.started
            for step in (self.generating, self.solving)
            if step.started is not None
        ]
        return min(starts, default=None)


def _json_value(value: object) -> object:
    """The value itself when it is plain JSON, so `1.5` stays a number and `'fast'` a string, and its `repr` for anything else, so the status file can always be written."""
    if value is None or isinstance(value, str | bool | int):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else repr(value)
    if isinstance(value, list | tuple):
        return [_json_value(item) for item in value]
    if isinstance(value, dict) and all(isinstance(key, str) for key in value):
        return {key: _json_value(item) for key, item in value.items()}
    return repr(value)


def describe_args(args: Sequence[object]) -> list[Any]:
    """The positional arguments as `JobStatus.args_used` records them."""
    return [_json_value(arg) for arg in args]


def describe_kwargs(kwargs: Mapping[str, object]) -> dict[str, Any]:
    """The keyword arguments as `JobStatus.kwargs_used` records them."""
    return {name: _json_value(value) for name, value in kwargs.items()}


class JobStatus(MojoBaseModel):
    """Orchestrates the global state of a job.

    This class acts as a cache and aggregator for the individual TrialStatus files on disk. It provides high-level metrics needed for dashboards and job resumption.
    """

    id: str = Field(default_factory=lambda: uuid.uuid4().hex)
    """
    Unique identifier generated each time a job is created.

    Lets the Dojo detect that `job_status.json` now belongs to a different run than the one it has cached in memory (e.g. the user deleted the workdir and reran their analysis), so it can discard its stale `JobStatus` instead of overwriting the new file with old data.
    """

    started_by: str = Field(default_factory=getpass.getuser)
    """Who owns the job."""

    job_type: JobType
    """What type of job it is."""

    execution_mode: ExecutionMode
    """What execution mode the job was run with."""

    slurm_job_id: str | None = None
    """The SLURM job id the job was submitted as. Set once `sbatch` accepts the submission, so the job can be looked up in the scheduler later (see `mujoco-mojo run watch-workdir`)."""

    workdir: Path
    """Job workdir."""

    n_proc: int
    """Number of processors used to define the job."""

    padding_style: str
    """Trial folder number padding style."""

    seed: int | None
    """Seed used to generate the job."""

    start_time: datetime = Field(default_factory=lambda: datetime.now(UTC))
    """Initial start time of the job. For a SLURM job watched by `watch_job`, it moves forward to when the job's first trial began, since the job file is created when the wizard starts, long before any trial runs."""

    elapsed: timedelta = Field(default=timedelta(0))
    """Time elapsed running the job, in this run. `start_time` and `elapsed` belong to the current run, which is what the throughput and time remaining are measured over; the time of the runs before it is `earlier_elapsed`."""

    direction: Direction | None = None
    """Which way an optimization looks for a better score. `None` for a job that is not an optimization."""

    sampler: str | None = None
    """The sampler an optimization searches with, by name. `None` for a job that is not an optimization."""

    population_size: int | None = None
    """How many trials make a generation, when the optimization set it. `None` when it is not a generational sampler or the sampler chose, in which case `generation_size` works it out from the trials."""

    earlier_elapsed: timedelta = Field(default=timedelta(0))
    """Time the job spent running in the runs before this one, which a resumed job takes over from the file it replaces (`continue_from_file`), so the total is not lost when the file is rewritten."""

    average_trial_duration: timedelta = Field(default=timedelta(0))
    """The mean duration of a finished trial."""

    generator: tuple[str, Path | None, int | None]
    """What generator was used. Name of runtime, Path to the runtime, and linenumber."""

    runtime: tuple[str, Path | None, int | None]
    """What runtime was used. Name of runtime, Path to the runtime, and linenumber."""

    objective: tuple[str, Path | None, int | None]
    """What objective function was used. Name of function, Path to the function, and linenumber."""

    args_used: list[Any] = Field(default_factory=list)
    """Each positional argument (`--arg`) passed to the generator, runtime, and objective, in order. A value that is not plain JSON is recorded as its `repr`."""

    kwargs_used: dict[str, Any] = Field(default_factory=dict)
    """Each keyword argument (`--kwarg`) passed to the generator, runtime, and objective, by name. A value that is not plain JSON is recorded as its `repr`."""

    @field_validator("args_used", mode="before")
    @classmethod
    def _read_legacy_args_flag_as_empty(cls, value: object) -> object:
        """Status files from before the arguments were listed hold a flag, which does not say what they were, so it reads as an empty list."""
        return [] if isinstance(value, bool) else value

    @field_validator("kwargs_used", mode="before")
    @classmethod
    def _read_legacy_kwargs_flag_as_empty(cls, value: object) -> object:
        """Status files from before the arguments were listed hold a flag, which does not say what they were, so it reads as no keywords."""
        return {} if isinstance(value, bool) else value

    trial_nums: list[int]
    """The exhaustive list of trial identifiers expected for this job."""

    _cache: dict[int, TrialStatus] = PrivateAttr(default_factory=dict)
    """Internal cache of TrialStatus objects to avoid redundant I/O."""

    _lock: threading.RLock = PrivateAttr(default_factory=threading.RLock)

    _timed_seen: dict[int, float] | None = PrivateAttr(default=None)
    """The duration of each trial counted in `average_trial_duration`, kept by `update_trial`. `None` until it has to be worked out from the cache, and again whenever the cache is filled some other way."""

    _report_written: float | None = PrivateAttr(default=None)
    """When the report was last written, on the monotonic clock, for `generate_report`'s `min_interval`."""

    _refresh_lock: threading.Lock = PrivateAttr(default_factory=threading.Lock)
    """Held for the whole of `refresh_from_disk`, so two refreshes of one job cannot overlap. The Dojo runs them from separate threads (its monitor loop, and its status endpoint, which forces a re-read), and a refresh that cleared the cache landed in the middle of the other's bookkeeping, which saw a finished job as unfinished and set `elapsed` to the time since the start. A finished job never gives that value back."""

    @property
    def _registry(self) -> dict[int, Completion]:
        """Provides a mapping of trial_num to its last known completion status."""
        with self._lock:
            reg = {tn: Completion.INCOMPLETE for tn in self.trial_nums}
            for tn, status in self._cache.items():
                reg[tn] = status.completion

        return reg

    @property
    def n_trial(self) -> int:
        """Number of trials used to define the job."""
        return len(self.trial_nums)

    @property
    def n_remaining(self) -> int:
        """Trials still to finish."""
        return self.n_trial - self.n_done

    def clear_cache(self) -> None:
        """Wipes the internal trial cache to force a full disk re-scan."""
        with self._lock:
            # a new dictionary, since another thread may be reading the old one
            self._cache = {}
            self._timed_seen = None

    @property
    def total_elapsed(self) -> timedelta:
        """Time the job has run in all its runs, which is `elapsed` for a job that was never resumed."""
        return self.earlier_elapsed + self.elapsed

    def continue_from_file(self, path: Path) -> None:
        """For a resumed job: takes over the running time of the earlier run that wrote `path`, which this job is about to replace. Does nothing if there is no such file, or it is this run's own."""
        try:
            earlier = JobStatus.model_validate_json(path.read_text())
        except (OSError, ValueError):
            return
        if earlier.id == self.id:
            return

        # what the file says was saved while the run went on, and nothing saves it after the last trial of a job whose trials other processes ran, or of one that was killed. Its trials say how long it really ran, as long as nobody counts the time since
        saved = earlier.elapsed
        earlier.workdir = self.workdir
        earlier.padding_style = self.padding_style
        earlier.refresh_from_disk(persist=False)
        self.earlier_elapsed = earlier.earlier_elapsed + max(
            saved, earlier._span_of_trials()
        )

    def _span_of_trials(self) -> timedelta:
        """From when the first trial of this run began to when the last one ended, which is how long the run was working. Trials from before `start_time` belong to an earlier run."""
        with self._lock:
            statuses = list(self._cache.values())

        starts = [
            step.started
            for status in statuses
            for step in (status.pending, status.generating, status.solving)
            if step.started is not None and step.started >= self.start_time
        ]
        ends = [
            end
            for status in statuses
            if (end := status.ended) is not None and end >= self.start_time
        ]
        if not starts or not ends:
            return timedelta(0)
        return max(timedelta(0), max(ends) - min(starts))

    def reload_if_new_run(self) -> JobStatus | None:
        """Checks `workdir/JOB_STATUS_FNAME` for a `run_id` different from this instance's.

        If the user reran their analysis (e.g. after deleting the workdir), the file on disk now belongs to a different run and this instance's cached state (trial cache, trial_nums, generator, etc.) is stale.

        Returns:
            A freshly-loaded `JobStatus` for the new run if so, or `None` if the file is missing, unreadable, or still belongs to this run.

        """
        path = self.workdir / JOB_STATUS_FNAME
        if not path.exists():
            return None

        try:
            on_disk = JobStatus.model_validate_json(path.read_text())
        except Exception:
            return None

        if on_disk.id == self.id:
            return None

        logger.info(f"Detected a new job run at {path} (run_id changed). Reloading.")
        return on_disk

    def get_trial_status(self, trial_num: int) -> TrialStatus | None:
        """Returns the cached status for a trial, or None if not yet loaded."""
        return self._cache.get(trial_num)

    def trial_num_to_path(self, trial_num: int) -> Path:
        """The folder of a trial."""
        return self.workdir / "trials" / f"trial_{trial_num:{self.padding_style}}"

    def record_generation(self, trial_num: int, generation: int) -> None:
        """Keeps the generation that proposed a trial on its status, and saves that. Does nothing for a trial that has no status."""
        with self._lock:
            status = self._cache.get(trial_num)
            if status is None:
                return
            status.generation = generation
            status.dump_to_path(self.trial_num_to_path(trial_num) / TRIAL_STATUS_FNAME)

    @property
    def generation_size(self) -> int | None:
        """How many trials make a generation: the `population_size` the optimization set, else the usual number of trials in the generations that are complete, else `None` when the trials show no generation that has ended."""
        if self.population_size is not None:
            return self.population_size
        with self._lock:
            counts = Counter(
                status.generation
                for status in self._cache.values()
                if status.generation is not None
            )
        if len(counts) < 2:
            return None
        last = max(counts)
        return Counter(
            n for generation, n in counts.items() if generation != last
        ).most_common(1)[0][0]

    def current_trial_status(self, trial_num: int) -> TrialStatus | None:
        """Returns a trial's status as it is now, or None if it has not started. A finished trial's status no longer changes, so only the others are read from disk."""
        cached = self.get_trial_status(trial_num)
        if cached is not None and cached.completion is not Completion.INCOMPLETE:
            return cached

        path = self.trial_num_to_path(trial_num) / TRIAL_STATUS_FNAME
        try:
            return TrialStatus.model_validate_json(path.read_text())
        except (OSError, ValueError):
            return cached

    def refresh_from_disk(
        self,
        n_proc: int = 1,
        progress_callback: Callable[[float], None] | None = None,
        force_refetch: bool = False,
        persist: bool = True,
        start_from_trials: bool = False,
    ) -> None:
        """Scans the workdir to identify which trials still need execution, but only for runs not already in the cache (i.e., completed).

        Args:
            n_proc: Number of worker threads used to scan trial status files.
            progress_callback: Optional callback invoked with scan progress (0-100).
            force_refetch: If `True`, every trial is re-read from disk into a new cache, which takes the place of the old one once the scan is done.
            persist: If `True` (default), writes the refreshed status back to `workdir/JOB_STATUS_FNAME`. Read-only consumers (e.g. the Dojo monitor) should pass `False` so they don't overwrite the file the run owner manages.
            start_from_trials: If `True`, moves `start_time` forward to when the earliest trial began (see `_move_start_to_first_trial`). For jobs whose trials are run by other processes, since the file's own start is when the job was set up, not when it ran.

        """
        with self._refresh_lock:
            # a forced scan fills a cache of its own, so that another thread sees all of the old one or all of the new one
            cache = {} if force_refetch else self._cache

            max_workers = max(1, n_proc)

            # identify work
            needed_tns = [
                tn
                for tn in self.trial_nums
                if tn not in cache or cache[tn].completion == Completion.INCOMPLETE
            ]

            if not needed_tns:
                if progress_callback:
                    return progress_callback(100.0)
                return

            def _load_status(tn: int) -> tuple[int, TrialStatus | None]:
                path = self.trial_num_to_path(tn) / TRIAL_STATUS_FNAME
                if not path.exists():
                    return tn, None
                try:
                    return tn, TrialStatus.model_validate_json(path.read_text())
                except Exception:
                    return tn, None

            # execute with real-time tracking
            total_tasks = len(needed_tns)
            completed_count = 0

            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                future_to_tn = {
                    executor.submit(_load_status, tn): tn for tn in needed_tns
                }

                # as completed yields futures as soon as done
                for future in as_completed(future_to_tn):
                    tn, status = future.result()

                    # update the cache immediately
                    if status is not None:
                        with self._lock:
                            cache[tn] = status

                    # broadcast status
                    completed_count += 1
                    if progress_callback:
                        pct = (completed_count / total_tasks) * 100
                        progress_callback(pct)

            # post calculations
            with self._lock:
                if force_refetch:
                    self._cache = cache
                self._timed_seen = None
                if start_from_trials:
                    self._move_start_to_first_trial()

                timed_durations = [
                    s.td.total_seconds()
                    for s in self._cache.values()
                    if s.completion in TIMED_COMPLETIONS
                ]
                if timed_durations:
                    avg_sec = sum(timed_durations) / len(timed_durations)
                    self.average_trial_duration = timedelta(seconds=avg_sec)

                if not self.is_done:
                    self.elapsed = datetime.now(UTC) - self.start_time
                elif (last_end := self._latest_trial_end()) is not None:
                    # a finished job has nobody left updating `elapsed` (SLURM workers never
                    # touch this file), so read it off the trials; never shorten a value a
                    # run that tracked its own time already stored
                    self.elapsed = max(self.elapsed, last_end - self.start_time)
            if persist:
                self.dump_to_path(self.workdir / JOB_STATUS_FNAME)

    def _move_start_to_first_trial(self) -> None:
        """Moves `start_time` forward to the earliest time any trial started a step, and takes the same amount off the stored `elapsed` so the two stay consistent.

        A trial that started before the job file was created belongs to an earlier run of a resumed job, so it is ignored and the start never moves earlier. Nothing changes until a trial has started.
        """
        with self._lock:
            statuses = list(self._cache.values())

        starts = [
            step.started
            for status in statuses
            for step in (status.pending, status.generating, status.solving)
            if step.started is not None and step.started >= self.start_time
        ]
        if not starts:
            return

        shift = min(starts) - self.start_time
        if shift <= timedelta(0):
            return
        self.start_time += shift
        self.elapsed = max(timedelta(0), self.elapsed - shift)

    def _latest_trial_end(self) -> datetime | None:
        """When the last finished step of any trial ended, or `None` if no step has finished."""
        with self._lock:
            statuses = list(self._cache.values())

        ends = [end for status in statuses if (end := status.ended) is not None]
        return max(ends, default=None)

    def total_runtimes(
        self,
    ) -> dict[Literal["pending", "generating", "solving", "total"], float]:
        """The time spent in each step over all trials."""
        totals: dict[Literal["pending", "generating", "solving", "total"], float] = {
            "pending": 0.0,
            "generating": 0.0,
            "solving": 0.0,
        }

        with self._lock:
            statuses = list(self._cache.values())

        for status in statuses:
            for step_name in totals.keys():
                step_obj: StepStatus = getattr(status, step_name)

                if step_obj.elapsed is not None:
                    # step is finished, add the recorded duration
                    totals[step_name] += step_obj.elapsed
                elif step_obj.started is not None:
                    # step is currently running, add time spent so far
                    now = datetime.now(UTC)
                    totals[step_name] += (now - step_obj.started).total_seconds()

        totals["total"] = sum(totals.values())
        return totals

    def get_trial_nums_with_status(
        self, *status: Completion, invert: bool = False
    ) -> list[int]:
        """Returns a list of trial numbers which have the provided status. If invert is True it will provide trial numbers which do not match."""
        to_check = [m for m in Completion if m not in status] if invert else status

        return sorted([tn for tn, comp in self._registry.items() if comp in to_check])

    @property
    def pending_trial_nums(self) -> list[int]:
        """Trial numbers which are either missing or marked as incomplete."""
        return self.get_trial_nums_with_status(Completion.INCOMPLETE)

    @property
    def time_remaining_wall_clock(self) -> timedelta:
        """Calculates the estimated time ramianing based on elapsed wall-clock time.

        For simulations which were not resumed, this property is more accurate than the time_remaining_average_success property.
        """
        elapsed = (datetime.now(UTC) - self.start_time).total_seconds()

        if self.progress <= 0 or self.progress == 1:
            return timedelta(seconds=0)

        total_est_time = elapsed / self.progress
        remaining_seconds = total_est_time - elapsed
        return timedelta(seconds=max(1, int(remaining_seconds)))

    @property
    def time_remaining_average_success(self) -> timedelta:
        """Calculates the estimated time remaining based on the average completed-trial duration (successes and requirement failures; errored trials are excluded).

        For simulations which were resumed, this property is more accurate than the time_remaining_wall_clock property.
        """
        avg_sec = self.average_trial_duration.total_seconds()
        if self.n_remaining <= 0 or avg_sec == 0:
            return timedelta(0)

        # how many trials run at once changes the estimate! see `parallelism`
        parallelism = self.parallelism
        if self.execution_mode is ExecutionMode.LOCAL:
            # a local pool starts its trials in waves of `n_proc`
            total_remaining_seconds = (
                math.ceil(self.n_remaining / parallelism) * avg_sec
            )
        else:
            # the scheduler decides when each trial starts, so there are no waves to count
            total_remaining_seconds = self.n_remaining * avg_sec / parallelism

        return timedelta(seconds=int(total_remaining_seconds))

    @property
    def parallelism(self) -> float:
        """How many trials run at once, which turns one trial's average duration into the job's throughput and time remaining.

        For a job whose trials are run by other processes, such as the array tasks of a SLURM job, `n_proc` means nothing: it is the local default unless the user happened to set it for something else, and how many tasks run at once is up to the scheduler and changes as the cluster fills and empties. So it is measured instead, as the average number of trials in flight since the job began (see `_measured_parallelism`), and is `n_proc` only until a trial has run.

        A local run has at most `n_proc` of them, and fewer when the main process has work of its own for each trial, such as an optimizer choosing the next candidate, which leaves the other slots waiting. Counting those slots as busy made an optimization's estimate several times too short, so the measured value is used here too, never above `n_proc`.
        """
        fallback = float(max(1, self.n_proc))
        measured = self._measured_parallelism()
        if measured is None:
            return fallback
        if self.execution_mode is ExecutionMode.LOCAL:
            return min(fallback, measured)
        return measured

    def _measured_parallelism(self) -> float | None:
        """The average number of trials in flight since the job began, or `None` before any trial has run.

        It is the time the trials spent running, each from its first step to its end (or to now if it has not ended), divided by how long the job has run: 20 trials that each ran for the whole of a 150 second job give 20. Only the part of a trial inside the job's span counts, so a trial from an earlier run of a resumed job does not. A finished job's span ends when it did, not now, so its value does not fade as time passes.

        Returns:
            The average, or `None`.

        """
        now = datetime.now(UTC)
        until = self.start_time + self.elapsed if self.is_done else now
        span = (until - self.start_time).total_seconds()
        if span <= 0:
            return None

        with self._lock:
            statuses = list(self._cache.values())

        busy = 0.0
        for status in statuses:
            began = status.run_started
            ended = now if status.completion == Completion.INCOMPLETE else status.ended
            if began is None or ended is None:
                continue
            inside = min(ended, until) - max(began, self.start_time)
            busy += max(0.0, inside.total_seconds())
        return busy / span if busy > 0 else None

    @property
    def n_done(self) -> int:
        """Trials finished, however they ended."""
        return self.n_success + self.n_failed + self.n_error

    @property
    def progress(self) -> float:
        """The share of trials finished, from 0 to 1."""
        return min(max(0, self.n_done / self.n_trial), 1)

    @property
    def end_time(self) -> datetime:
        """When the job ended, or is expected to."""
        if self.is_done:
            # job is done
            return self.start_time + self.elapsed
        else:
            # job is not done, predict completion time
            return datetime.now(UTC) + self.time_remaining_average_success

    @property
    def failure_rate(self) -> float:
        """Fraction of done trials that failed one or more requirements."""
        return self.n_failed / self.n_done if self.n_done else 0

    @property
    def error_rate(self) -> float:
        """Fraction of done trials that raised an unhandled exception."""
        return self.n_error / self.n_done if self.n_done else 0

    @property
    def success_rate(self) -> float:
        """The share of finished trials that succeeded."""
        return self.n_success / self.n_done if self.n_done else 0

    @property
    def progress_bar(self) -> str:
        """Visual progress bar for text-based monitoring."""
        width = 40
        p = self.progress
        filled_length = int(width * p)
        return f"|{'█' * filled_length}{'░' * (width - filled_length)}|"

    @property
    def n_success(self) -> int:
        """Trials that succeeded."""
        return len(self.success_trial_nums)

    @property
    def n_failed(self) -> int:
        """Number of done trials that failed one or more requirements (`FAILURE` or `TERMINATED`). Errored trials are counted separately in `n_error`."""
        return len(self.failed_trial_nums)

    @property
    def n_error(self) -> int:
        """Number of trials that raised an unhandled exception (`ERROR`)."""
        return len(self.get_trial_nums_with_status(Completion.ERROR))

    @property
    def success_trial_nums(self) -> list[int]:
        """The numbers of the trials that succeeded."""
        return self.get_trial_nums_with_status(Completion.SUCCESS)

    @computed_field
    @property
    def failed_trial_nums(self) -> list[int]:
        """Trials that completed but failed one or more requirements (`FAILURE` or `TERMINATED`)."""
        return self.get_trial_nums_with_status(*FAILED_COMPLETIONS)

    @computed_field
    @property
    def error_trial_nums(self) -> list[int]:
        """Trials that raised an unhandled exception (`ERROR`)."""
        return self.get_trial_nums_with_status(Completion.ERROR)

    @property
    def unsuccessful_trial_nums(self) -> list[int]:
        """Union of failed and errored trials, for anything-went-wrong checks like process exit codes."""
        return self.get_trial_nums_with_status(
            Completion.SUCCESS, Completion.INCOMPLETE, invert=True
        )

    def _timed_durations(self) -> dict[int, float]:
        """The duration in seconds of each trial whose time counts toward the average."""
        return {
            tn: s.td.total_seconds()
            for tn, s in self._cache.items()
            if s.completion in TIMED_COMPLETIONS and s.td is not None
        }

    def update_trial(self, status: TrialStatus, save: bool = True) -> None:
        """Updates the internal registry and average trial duration and optionally persists the global status."""
        with self._lock:
            # the durations are kept as they are counted, since working out every trial's again for each update made the job slower as it went on
            if self._timed_seen is None:
                self._timed_seen = self._timed_durations()
            self._timed_seen.pop(status.trial_num, None)
            self._cache[status.trial_num] = status
            if status.completion in TIMED_COMPLETIONS and status.td is not None:
                self._timed_seen[status.trial_num] = status.td.total_seconds()

            if self._timed_seen:
                self.average_trial_duration = timedelta(
                    seconds=sum(self._timed_seen.values()) / len(self._timed_seen)
                )

            self.elapsed = datetime.now(UTC) - self.start_time

            if save:
                self.dump_to_path(self.workdir / JOB_STATUS_FNAME)

    @property
    def is_done(self) -> bool:
        """Whether every trial has finished."""
        return self.progress == 1

    @staticmethod
    def _utc_to_local(utc_aware: datetime) -> datetime:
        return utc_aware.astimezone()

    @property
    def local_tzabbr(self) -> str:
        """The abbreviation of the local time zone."""
        name = self._utc_to_local(datetime.now(UTC)).tzname() or ""

        # If the name is long (Windows style), take the first letter of each word
        if len(name) > 5 and " " in name:
            return "".join([word[0] for word in name.split() if word[0].isupper()])

        return name

    @property
    def _metrics_series(self) -> list[tuple[str, str]]:
        def _parse_func(name: str, path: Path | None, line: int | None) -> str:
            if path is None or line is None:
                return name

            uri = path.as_uri()
            return f"`{name}` at [`{'/'.join(path.parts[-2:])}:{line}`]({uri})"

        def _format_arguments(items: list[str]) -> str:
            if not items:
                return "none"
            # a pipe would end the table cell
            cleaned = [item.replace("|", "\\|") for item in items]
            return ", ".join(f"`{item}`" for item in cleaned)

        data = {
            "Started By": self.started_by,
            "Run ID": f"`{self.id}`",
            "Workdir": f"`{self.workdir.as_posix()}`",
            "Job Type": str(self.job_type),
            "Execution Mode": str(self.execution_mode),
            **({"SLURM Job ID": f"`{self.slurm_job_id}`"} if self.slurm_job_id else {}),
            "Seed": "none" if self.seed is None else f"`{self.seed}`",
            "Number of Trials": str(self.n_trial),
            "Number of Processers": str(self.n_proc),
            **self._score_rows(),
            "Successes": (
                f"{self.n_success} ({self.success_rate:.1%}) "
                f'<progress value="{self.n_success}" max="{self.n_done}" '
                f'style="accent-color: #10b981;">'
                f"{self.n_success}</progress>"
            ),
            "Failures": (
                f"{self.n_failed} ({self.failure_rate:.1%}) "
                f'<progress value="{self.n_failed}" max="{self.n_done}" '
                f'style="accent-color: #f43f5e;">'
                f"{self.n_failed}</progress>"
            ),
            "Errors": (
                f"{self.n_error} ({self.error_rate:.1%}) "
                f'<progress value="{self.n_error}" max="{self.n_done}" '
                f'style="accent-color: #f59e0b;">'
                f"{self.n_error}</progress>"
            ),
            "Generator": _parse_func(*self.generator),
            "Runtime": _parse_func(*self.runtime),
            "Objective": _parse_func(*self.objective),
            "Args": _format_arguments([repr(arg) for arg in self.args_used]),
            "Kwargs": _format_arguments(
                [f"{name}={value!r}" for name, value in self.kwargs_used.items()]
            ),
        }
        if self.requirement_summary:
            n_rp = self.n_requirements_passed
            n_rf = self.n_requirements_failed
            n_rt = n_rp + n_rf
            data["Requirement Checks Passed"] = (
                f"{n_rp} / {n_rt} ({n_rp / n_rt:.1%}) "
                f'<progress value="{n_rp}" max="{n_rt}" '
                f'style="accent-color: #10b981;">{n_rp}</progress>'
                if n_rt
                else "N/A"
            )
            data["Requirement Checks Failed"] = (
                f"{n_rf} / {n_rt} ({n_rf / n_rt:.1%}) "
                f'<progress value="{n_rf}" max="{n_rt}" '
                f'style="accent-color: #f43f5e;">{n_rf}</progress>'
                if n_rt
                else "N/A"
            )
        return list(data.items())

    def _score_rows(self) -> dict[str, str]:
        """The report's rows about an optimization: which way it searches and its best score so far."""
        if self.direction is None:
            return {}

        rows = {"Direction": str(self.direction)}
        with self._lock:
            scores = [
                (status.score, trial_num)
                for trial_num, status in self._cache.items()
                if status.score is not None
            ]
        if scores:
            pick = min if self.direction == Direction.MINIMIZE else max
            score, trial_num = pick(scores, key=lambda scored: scored[0])
            rows["Best Score"] = (
                f"{score:.6g} (trial `{trial_num:{self.padding_style}}`)"
            )
        return rows

    @property
    def _recorded_metrics_series(self) -> list[dict[str, str]] | None:
        """A row for each metric the trials measured, with one for each unit it was recorded in."""
        with self._lock:
            statuses = list(self._cache.values())

        recorded: dict[tuple[str, str], list[MetricResult]] = defaultdict(list)
        for status in statuses:
            for result in status.metrics:
                recorded[result.name, result.unit_suffix].append(result)
        if not recorded:
            return None

        rows = []
        for (name, unit), results in sorted(recorded.items()):
            values = [r.value for r in results if r.value is not None]
            verdicts = [r.within_limits for r in results if r.within_limits is not None]
            rows.append(
                {
                    "Metric": f"{name} ({unit.strip()})" if unit else name,
                    "Trials": str(len(results)),
                    "Min": f"{min(values):.6g}" if values else "-",
                    "Median": f"{median(values):.6g}" if values else "-",
                    "Max": f"{max(values):.6g}" if values else "-",
                    "Outside Limits": str(verdicts.count(False)) if verdicts else "-",
                }
            )
        return rows

    def _run_time_series(self) -> list[tuple[str, str]]:
        data = {
            "Total Elapsed": str(self.total_elapsed).split(".")[0],
            "Average Trial Duration": str(self.average_trial_duration).split(".")[0],
            "Total Remaining": str(self.time_remaining_average_success).split(".")[0],
            "Start Time": f"{self._utc_to_local(self.start_time).strftime('%Y-%m-%d %H:%M:%S')} {self.local_tzabbr} (*{self.start_time.strftime('%Y-%m-%d %H:%M:%S')} UTC*)",
            "End Time"
            if self.is_done
            else "End Time (est.)": f"{self._utc_to_local(self.end_time).strftime('%Y-%m-%d %H:%M:%S')} {self.local_tzabbr} (*{self.end_time.strftime('%Y-%m-%d %H:%M:%S')} UTC*)",
        }

        if self.is_done:
            # only run this part if the job is done (it is a slow method)
            runtimes = self.total_runtimes()
            data.update(
                {
                    "Elapsed Pending": f"{str(timedelta(seconds=runtimes['pending'])).split('.')[0]} ({runtimes['pending'] / runtimes['total']:.2%})",
                    "Elapsed Generating": f"{str(timedelta(seconds=runtimes['generating'])).split('.')[0]} ({runtimes['generating'] / runtimes['total']:.2%})",
                    "Elapsed Solving": f"{str(timedelta(seconds=runtimes['solving'])).split('.')[0]} ({runtimes['solving'] / runtimes['total']:.2%})",
                }
            )
        return list(data.items())

    @property
    def requirement_summary(self) -> list[RequirementSummary]:
        """Per-requirement pass/fail counts aggregated across all cached trial statuses."""
        counts: dict[str, list[bool]] = defaultdict(list)
        with self._lock:
            statuses = list(self._cache.values())
        for status in statuses:
            for result in status.requirements:
                counts[result.name].append(result.passed)
        return [
            {
                "name": name,
                "n_passed": sum(results),
                "n_failed": len(results) - sum(results),
                "n_trials": len(results),
                "pass_rate": sum(results) / len(results),
            }
            for name, results in sorted(counts.items())
        ]

    @property
    def n_requirements_passed(self) -> int:
        """Total number of individual requirement checks that passed across all trials."""
        return sum(row["n_passed"] for row in self.requirement_summary)

    @property
    def n_requirements_failed(self) -> int:
        """Total number of individual requirement checks that failed across all trials."""
        return sum(row["n_failed"] for row in self.requirement_summary)

    @property
    def _requirements_series(self) -> list[dict[str, str]] | None:
        summary = self.requirement_summary
        if not summary:
            return None
        rows = []
        for row in summary:
            if row["pass_rate"] >= 1.0:
                icon = "✅"
            elif row["pass_rate"] <= 0.0:
                icon = "❌"
            else:
                icon = "⚠️"
            rows.append(
                {
                    "Requirement": f"{icon} {row['name']}",
                    "Passed": str(row["n_passed"]),
                    "Failed": str(row["n_failed"]),
                    "Trials": str(row["n_trials"]),
                    "Pass Rate": f"{row['pass_rate']:.1%}",
                }
            )
        return rows

    def _trials_md(
        self, heading: str, icon: str, trial_nums: list[int], none_found: str
    ) -> str:
        """A report section that names trials. A long list is folded away under its count, since a job can fail thousands of them."""
        if not trial_nums:
            return f"## {heading}\n\n✅ **{none_found}** 🎉"

        count = f"**{len(trial_nums)}** trial{'' if len(trial_nums) == 1 else 's'}"
        names = ", ".join(f"`{tn:{self.padding_style}}`" for tn in sorted(trial_nums))
        title = f"## {icon} {heading}"
        if len(trial_nums) <= REPORT_FOLD_AFTER:
            return f"{title}\n\n{count}\n\n{names}"
        return f"{title}\n\n{count}\n\n<details>\n<summary>Show the trials</summary>\n\n{names}\n\n</details>"

    @property
    def _failed_runs_md(self) -> str:
        return self._trials_md(
            "Failed Trials",
            "❌",
            self.failed_trial_nums,
            "No requirement failures detected.",
        )

    @property
    def _error_runs_md(self) -> str:
        return self._trials_md(
            "Errored Trials", "⚠️", self.error_trial_nums, "No errors detected."
        )

    def generate_report(
        self,
        filename: str = "MOJO_RUNTIME_REPORT.md",
        alert_generation: bool = False,
        min_interval: float = 0.0,
        html: bool | None = None,
    ) -> None:
        """Writes the report. With a `min_interval`, a report written less than that many seconds ago is left as it is: building it reads every trial, so a job that asks after each trial of many short ones spent more time on it than on the trials. `html` writes the same report as a styled page beside it, and `None` follows the `general.html_report` setting."""
        now = time.monotonic()
        if (
            min_interval > 0
            and self._report_written is not None
            and now - self._report_written < min_interval
        ):
            return
        self._report_written = now

        report_path = self.workdir / filename

        title = f"""# Simulation Campaign Report

> *Report generated at {datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S")} UTC*"""
        if not self.is_done:
            title += (
                "\n\n> [!WARNING]\n"
                f"> **Job incomplete.** This report was written at {self.progress:.1%} progress, so its times are estimates from the trials done so far."
            )

        # each section is its own block, so the rules between them can never double up
        sections = [
            title,
            f"""## Job Summary

> Progress **{self.progress:.1%}** <progress value="{self.progress}" max="1" data-success="{self.n_success}" data-failed="{self.n_failed}" data-error="{self.n_error}" style="accent-color: #06b6d4;">{self.progress:.1%}</progress>

{tabulate(self._metrics_series, headers=("Item", "Value"), tablefmt="pipe")}""",
            f"""## Run Times

{tabulate(self._run_time_series(), headers=("Item", "Value"), tablefmt="pipe")}""",
        ]

        if (req_rows := self._requirements_series) is not None:
            sections.append(
                f"## Requirements\n\n{tabulate(req_rows, headers='keys', tablefmt='pipe')}"
            )

        if (metric_rows := self._recorded_metrics_series) is not None:
            sections.append(
                f"## Recorded Metrics\n\n{tabulate(metric_rows, headers='keys', tablefmt='pipe', disable_numparse=True)}"
            )

        sections += [
            self._failed_runs_md,
            self._error_runs_md,
            f"> **Generated by [`mujoco-mojo`]({REPO_URL}) {version('mujoco-mojo')} with MuJoCo {version('mujoco')}**",
        ]
        content = "\n\n---\n\n".join(sections)

        # i like having an ending newline
        report_path.write_text(content + "\n", encoding="utf-8")

        # the setting is read at each write, so changing it applies to a job already running
        from mujoco_mojo.settings import MujocoMojoSettings

        if MujocoMojoSettings().general.html_report if html is None else html:
            # imported here, so a job that writes no html never loads the markdown renderer
            from mujoco_mojo.utils.report_html import render_report_html

            report_path.with_suffix(".html").write_text(
                render_report_html(content), encoding="utf-8"
            )

        if alert_generation:
            logger.info(f"MuJoCo Mojo report generated at {report_path}")

    def completion_timeline(self, n_bins: int = 40) -> list[TimelineBin]:
        """Reconstructs cumulative outcome counts over the job's wall-clock life, for the monitor's stacked progress histogram.

        Each trial's completion time is taken as the latest recorded step end (`started + elapsed`). A trial counts as "running" from the moment it began generating or solving until it ends, or until now if it has not ended, so a trial that has since finished still shows as running over the time it ran. Claimed-but-not-yet-started trials (only `pending.started` set) count as pending. The axis runs from job start to now if any trial is currently running, or to the last completion event if the job is idle/abandoned (so a stalled job doesn't render a flat tail stretching to now). For each of `n_bins` evenly spaced timestamps in that range, the bin reports how many trials had succeeded, failed requirements, errored, or were running at that time; everything else is pending.

        Returns:
            The bins, or an empty list if there is no span to show.

        """
        with self._lock:
            statuses = list(self._cache.values())

        events: list[tuple[datetime, Completion]] = []
        # (began, ended) for every trial that has begun; `ended` is None while it is still going
        runs: list[tuple[datetime, datetime | None]] = []
        for s in statuses:
            run_start = s.run_started
            if s.completion == Completion.INCOMPLETE:
                if run_start is not None:
                    runs.append((run_start, None))
                continue
            if (ended := s.ended) is not None:
                events.append((ended, s.completion))
                if run_start is not None:
                    runs.append((run_start, ended))

        if not events and not runs:
            return []

        start = self.start_time
        if any(stop is None for _, stop in runs):
            # the job is actively progressing right now: let the axis track
            # "now" rather than freezing at the last completion event
            end = datetime.now(UTC)
        else:
            # nothing is running: cap the axis at the last completion event so
            # a job that stopped (or was abandoned) long ago doesn't render a
            # flat tail stretching to now; self.elapsed can't be used here
            # since refresh_from_disk keeps bumping it to now-start while the
            # job is not done
            end = min(datetime.now(UTC), max(ts for ts, _ in events))
        total_span = (end - start).total_seconds()
        if total_span <= 0:
            return []

        bins: list[TimelineBin] = []
        for i in range(1, n_bins + 1):
            t = start + timedelta(seconds=total_span * i / n_bins)
            n_s = sum(1 for ts, c in events if ts <= t and c == Completion.SUCCESS)
            n_f = sum(1 for ts, c in events if ts <= t and c in FAILED_COMPLETIONS)
            n_e = sum(1 for ts, c in events if ts <= t and c == Completion.ERROR)
            n_r = sum(
                1 for began, stop in runs if began <= t and (stop is None or t < stop)
            )
            bins.append(
                {
                    "t": (t - start).total_seconds(),
                    # microsecond precision: Plotly plots this as a categorical
                    # x-axis, so two bins that round to the same whole second
                    # (common with many bins over a short span) would collide
                    # onto a single x position and appear summed/overlaid
                    # instead of as separate bars
                    "label": self._utc_to_local(t).strftime("%Y-%m-%d %H:%M:%S.%f"),
                    "n_success": n_s,
                    "n_failed": n_f,
                    "n_error": n_e,
                    "n_running": n_r,
                    "n_pending": max(0, self.n_trial - n_s - n_f - n_e - n_r),
                }
            )
        return bins

    def to_monitor_json(self) -> dict[str, Any]:
        """Returns a lightweight summary optimized for the Alpine.js dashboard."""
        avg_seconds = self.average_trial_duration.total_seconds()

        # Avoid divide by zero if no trials have finished yet
        throughput = 0
        if avg_seconds > 0:
            throughput = (60.0 / avg_seconds) * self.parallelism

        success_tns = self.success_trial_nums
        failed_tns = self.failed_trial_nums
        error_tns = self.error_trial_nums

        return {
            "progress": self.progress * 100,
            "n_success": self.n_success,
            "n_failed": self.n_failed,
            "n_error": self.n_error,
            "n_trial": self.n_trial,
            "n_done": self.n_done,
            "n_remaining": self.n_remaining,
            "failure_rate": self.failure_rate,
            "error_rate": self.error_rate,
            "throughput": round(throughput, 1),
            "avg_duration": str(self.average_trial_duration).split(".")[0],
            "time_remaining": str(self.time_remaining_average_success).split(".")[0],
            "elapsed": str(self.total_elapsed).split(".")[0],
            "is_complete": self.progress >= 1.0,
            "success_tns": success_tns,
            "failure_tns": failed_tns,
            "error_tns": error_tns,
            "last_success_tn": max(success_tns) if success_tns else None,
            "last_failure_tn": max(failed_tns) if failed_tns else None,
            "last_error_tn": max(error_tns) if error_tns else None,
            "start_time": f"{self._utc_to_local(self.start_time).strftime('%Y-%m-%d %H:%M:%S')} {self.local_tzabbr}",
            "end_time": f"{self._utc_to_local(self.end_time).strftime('%Y-%m-%d %H:%M:%S')} {self.local_tzabbr}",
            "version": f"mujoco-mojo v{version('mujoco-mojo')}",
            "padding_style": self.padding_style,
            "timeline": self.completion_timeline(),
        }
