# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""What the Mosaic shows from the job's table: what the trials drew of each input, whether each requirement is met, the correlation matrix and its pair plots, the rules of thumb for each outcome, the groups of inputs that explain a metric and a pair's trade-off, the bounds on each metric, and the values its tiles are sorted and filtered by."""

from __future__ import annotations

import math
import threading
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import polars as pl
from pydantic import BaseModel, Field

from mujoco_mojo.stochas import NOMINAL_TRIAL_NUM
from mujoco_mojo.typing import Direction
from mujoco_mojo.utils.curve_fits import (
    FitKind,
    FitPoint,
    FitReport,
    Level,
    SurfaceFit,
    fit_curves,
    fit_surface,
)
from mujoco_mojo.utils.dependence import MIN_TRIALS
from mujoco_mojo.utils.input_groups import MAX_GROUP_SIZE, GroupSearch, InputGroup
from mujoco_mojo.utils.job_table import (
    CONFIDENCE,
    DESIGN_VARIABLES_NOTE,
    CheckSettings,
    JobColumn,
    JobTable,
    Kind,
    TrialCache,
    Verdict,
    default_allowed_failures,
    default_confidence,
    pass_allowance,
    read_job_table,
    share_interval,
    trade_off_levels,
    trials_to_show,
)
from mujoco_mojo.utils.rules import MIN_TRIALS as MIN_RULE_TRIALS
from mujoco_mojo.utils.rules import Rule
from mujoco_mojo.utils.statusing import JobStatus, JobType

from .trial_dists import dist_entry, read_distributions, z_and_percentile
from .unit_conversions import unit_conversions

__all__ = [
    "AnyEffect",
    "AnyEffectReport",
    "BoundsReport",
    "Correlation",
    "CorrelationColumn",
    "CorrelationReport",
    "GroupRanking",
    "InputDraw",
    "InputDraws",
    "MetricBound",
    "MetricValues",
    "PairPoints",
    "RankedGroup",
    "RequirementRate",
    "RequirementsReport",
    "RuleReport",
    "Share",
    "TradeOff",
    "TrialPoint",
    "any_effect_report",
    "bounds_report",
    "cached_table",
    "correlation_report",
    "group_ranking",
    "input_draws",
    "metric_values",
    "pair_fits",
    "pair_points",
    "requirements_report",
    "rule_report",
    "trade_off",
    "trial_columns",
    "trial_values",
]

GROUPS_SHOWN = 8

SEARCH_SECONDS = 0.4
"""How long one request fits groups of inputs for. The next carries a longer search on, so one is only worked on while a page asks."""

_SEARCHES_KEPT = 16

_NO_BOUNDS_FOR_OPTIMIZATION = (
    "An optimizer chooses its designs, so its trials are not random and bound nothing."
)

_NOT_RANDOM_FOR_OPTIMIZATION = "An optimizer chooses its designs, so its trials are not random and show no pass probability."


class CorrelationColumn(BaseModel):
    """An input, metric, or requirement of the matrix."""

    key: str
    """The column's key in the job table."""
    kind: Kind
    """Whether it is an input, metric or requirement."""
    name: str
    """The column's name."""
    label: str
    """The name shown on the page."""
    category: str | None = None
    """Category of an input, which the page lists inputs under."""
    unit: str | None = None
    """The unit of the values."""
    lower: float | None = None
    """The lower limit, when there is one."""
    upper: float | None = None
    """The upper limit, when there is one."""
    is_score: bool = False
    """Whether the column is an optimization's scores."""
    direction: Direction | None = None
    """Which way is better for a metric, which the page compares metrics by unless the user picks the other. The optimization's direction for its scores."""
    numeric: bool = True
    """Whether the column holds numbers, which a categorical input's choices are not."""
    description: str | None = None
    """What the column holds, which the pickers show beside its name."""

    @classmethod
    def of(
        cls,
        column: JobColumn,
        score_direction: Direction | None = None,
        numeric: bool = True,
    ) -> CorrelationColumn:
        """The part of a table column the page needs, the scores' direction being `score_direction`."""
        return cls(
            key=column.key,
            kind=column.kind,
            name=column.name,
            label=column.label,
            category=column.category,
            unit=column.unit,
            lower=column.lower,
            upper=column.upper,
            is_score=column.is_score,
            direction=score_direction if column.is_score else column.direction,
            numeric=numeric,
            description=column.description,
        )


class InputDraw(BaseModel):
    """What one trial drew of an input."""

    trial: str
    """The trial folder's name."""

    value: float | str
    """The number drawn, in the unit the input was declared in, or a categorical input's choice."""

    z_score: float | None = None
    """How many standard deviations from the mean, where the distribution has them."""
    percentile: float | None = None
    """Where the draw falls in the distribution."""
    nominal: bool = False
    """Whether it is the nominal trial, which was not drawn at random."""


class InputDraws(BaseModel):
    """An input's distribution and what each trial drew of it."""

    column: CorrelationColumn
    """The input."""
    distribution: dict[str, Any]
    """The distribution with nothing sampled, as `trial_dists.dist_entry` gives it."""

    draws: list[InputDraw]
    """What each trial drew."""


class ScoreHistory(BaseModel):
    """The score each trial of an optimization ended with, in trial order, or another metric's value if one was asked for."""

    trials: list[str]
    """The trial folders' names."""

    numbers: list[int]
    """The number of each trial."""
    scores: list[float]
    """The value each trial ended with."""
    column: str
    """The key of the column the values are from, such as `metric:score`."""

    is_score: bool = True
    """Whether the values are the optimization's score, the only one that has a best."""

    minimize: bool = False
    """Whether the lowest score is the best one."""

    generations: list[int | None] = []
    """The generation that proposed each trial, as long as `numbers`, with `None` for a trial that has none. Empty when the optimization's sampler has no generations."""

    generation_size: int | None = None
    """How many trials make a generation, or `None` when the sampler has none or no generation has ended."""


class Correlation(BaseModel):
    """The rank correlation of one input with one output."""

    input: str
    """The key of the input."""
    output: str
    """The key of the output."""
    r: float
    """The rank correlation."""
    trials: int
    """How many trials had both values."""
    noise_floor: float
    """The size of `r` that unrelated columns would rarely reach."""


class CorrelationReport(BaseModel):
    """The whole matrix."""

    reason: str = ""
    """Why there is nothing to show, or empty."""

    note: str = ""
    """What the matrix leaves out that a reader might look for, or empty."""

    inputs: list[CorrelationColumn] = Field(default_factory=list)
    """The rows of the matrix."""
    outputs: list[CorrelationColumn] = Field(default_factory=list)
    """The columns of the matrix."""
    pairs: list[Correlation] = Field(default_factory=list)
    """The cells of the matrix."""


class TrialPoint(BaseModel):
    """One trial's point on a pair's plot."""

    trial: str
    """The trial folder's name."""

    x: float
    """The value across."""
    y: float
    """The value up."""

    passed: bool | None
    """The trial's verdict, for a requirement or a metric with limits."""


class PairPoints(BaseModel):
    """The trials behind one cell of the matrix."""

    input: CorrelationColumn
    """The input plotted across."""
    output: CorrelationColumn
    """The output plotted up."""
    trials: list[str]
    """Each point's trial folder name."""

    x: list[float]
    """The input's values."""
    y: list[float]
    """The metric's values, or for a requirement 1 for a pass and 0 for a fail."""

    passed: list[bool] | None
    """Each trial's verdict, for a requirement or a metric with limits."""

    nominal: TrialPoint | None = None
    """The nominal trial, which is plotted and not counted, or `None` when it lacks either value."""


class AnyEffect(BaseModel):
    """How much one output depends on one input in any way."""

    input: str
    """The key of the input."""
    output: str
    """The key of the output."""
    strength: float
    """How strongly the output depends on the input."""
    p_value: float
    """How likely unrelated columns are to reach this strength."""
    trials: int
    """How many trials had both values."""
    stands_out: bool
    """Whether unrelated columns would rarely reach this strength."""


class AnyEffectReport(BaseModel):
    """The matrix of any effect, over the rows and columns of the correlation matrix."""

    reason: str = ""
    """Why there is nothing to show, or empty."""
    pairs: list[AnyEffect] = Field(default_factory=list)
    """The cells of the matrix."""


class RankedGroup(BaseModel):
    """Inputs and how much of a metric they explain together."""

    inputs: list[CorrelationColumn]
    """The last is the one the group loses least without, and so on back to the first."""

    shares: list[float]
    """What the first input explains, then the first two, and so on to the whole group."""

    trials: int
    """How many trials the group was fitted over."""
    beyond_chance: bool
    """Whether the last input adds more than an unrelated one would be likely to, allowing for how many groups were searched."""


class GroupRanking(BaseModel):
    """The groups of inputs of one size that explain most of one metric, as far as the search for them has come."""

    reason: str = ""
    """Why there is nothing to show, or empty."""
    size: int = 2
    """How many inputs each group has."""
    largest: int = 2
    """The most inputs a group can be asked for."""

    groups: list[RankedGroup] = Field(default_factory=list)
    """Most explained first. While searching, those of the search before, if there was one."""

    searching: bool = False
    """Whether the search is still going."""
    done: int = 0
    """The fits made so far."""
    total: int = 0
    """The fits the search has made, and about how many it makes."""

    searched: int = 0
    """How many groups of this size were fitted, once the search is finished."""

    possible: int = 0
    """How many groups of this size there are."""

    every: bool = True
    """Whether all of them are fitted. Otherwise they are grown from the best smaller groups."""


class TradeOff(BaseModel):
    """A metric over two inputs: the trials, and a surface fitted to them with lines where it is at the values that matter."""

    first: CorrelationColumn
    """The input across."""
    second: CorrelationColumn
    """The input up."""
    output: CorrelationColumn
    """The metric."""
    trials: list[str]
    """Each point's trial folder name."""

    x: list[float]
    """The first input."""

    y: list[float]
    """The second input."""

    value: list[float]
    """The metric."""

    passed: list[bool] | None
    """Each trial's verdict, for a metric with limits."""

    nominal: TrialPoint | None = None
    """The nominal trial's point, or none when it lacks a value."""
    nominal_value: float | None = None
    """The nominal trial's value of the metric."""
    surface: SurfaceFit | None = None
    """`None` with too few trials to fit one."""


class RuleReport(BaseModel):
    """A rule of thumb for one metric or requirement."""

    output: CorrelationColumn
    """The metric or requirement."""
    reason: str = ""
    """Why there is no rule, or empty."""

    rule: Rule | None = None
    """The rule, or none when there is none to give."""
    trials: list[str] = Field(default_factory=list)
    """The trial folder name behind each of the rule's points."""

    passed: list[bool] | None = None
    """Each trial's verdict, for a requirement or a metric with limits."""
    nominal: TrialPoint | None = None
    """The nominal trial, at what the rule says of it across and what it measured up."""


class Share(BaseModel):
    """How often something happened over the trials, and the range its probability lies in."""

    count: int
    """How many times it happened."""
    trials: int
    """Out of how many trials."""
    probability: float
    """The share of trials it happened in."""
    low: float
    """The low end of the probability's range."""
    high: float
    """The high end of the probability's range."""

    @classmethod
    def of(cls, count: int, trials: int, confidence: float) -> Share:
        """The share of a count over trials with its confidence range."""
        low, high = share_interval(count, trials, confidence)
        return cls(
            count=count, trials=trials, probability=count / trials, low=low, high=high
        )


class RequirementRate(BaseModel):
    """How often one requirement passed, and whether it is met. See `JobTable.pass_rates`."""

    requirement: str
    """The requirement's name."""
    passed: int
    """How many trials passed."""
    trials: int
    """How many trials gave a verdict or were counted as failed."""
    pass_rate: float
    """The share of trials that passed."""
    lower_bound: float
    """The pass probability that is demonstrated at the confidence."""
    upper_bound: float
    """The high end of the pass probability."""
    no_verdict: int
    """How many trials gave no verdict."""
    of_trials: int
    """The trials that `allowed` is out of."""
    allowed: int
    """How many failures still meet the requirement."""
    verdict: Verdict
    """Whether the requirement is met."""
    more: int | None = None
    """How many more passing trials would meet it."""
    more_failures: int | None = None
    """How many more failures it can take."""
    checks: CheckSettings | None = None
    """How often the requirement was checked."""


class RequirementsReport(BaseModel):
    """Whether each requirement is met: passes as often as asked."""

    reason: str = ""
    """Why there is nothing to show, or empty."""
    coverage: float = 0.99
    """The pass probability asked for."""
    confidence: float = CONFIDENCE
    """The confidence asked for."""
    allowed_failures: int = 0
    """The fewest failures the trials needed are planned around."""

    needed: int = 0
    """The fewest trials that can meet a requirement with `allowed_failures` of them failing."""

    trials: int = 0
    """The random trials counted: the finished ones, and the errored ones with `errors_fail`. A requirement some gave no verdict on has fewer."""

    of_trials: int = 0
    """The trials that `allowed` is out of."""
    allowed: int = 0
    """How many of `of_trials` could fail and still meet a requirement. See `job_table.pass_allowance`."""

    errored: int = 0
    """How many trials errored."""
    errors_fail: bool = False
    """Whether errored trials count as failures."""
    requirements: list[RequirementRate] = Field(default_factory=list)
    """The rate of each requirement."""


class MetricBound(BaseModel):
    """What a share of all possible trials stay within, for one metric."""

    column: CorrelationColumn
    """The metric."""
    limits_vary: bool
    """Whether trials had different limits."""
    under: float | None
    """The value that the share of trials stays under."""
    over: float | None
    """The value that the share of trials stays over."""
    trials: int
    """How many trials gave a value."""
    left_out: int
    """Ended trials the bound says nothing about: they errored, were terminated, or gave no value."""


class BoundsReport(BaseModel):
    """The bounds on each metric."""

    reason: str = ""
    """Why there is nothing to show, or empty."""
    coverage: float = 0.99
    """The share of all trials the bounds hold."""
    confidence: float = CONFIDENCE
    """The confidence in the bounds."""
    needed: int = 0
    """The fewest trials a bound of this coverage takes."""

    metrics: list[MetricBound] = Field(default_factory=list)
    """The bounds of each metric."""


class MetricValues(BaseModel):
    """What the counted trials measured of one metric."""

    column: CorrelationColumn
    """The metric."""
    values: list[float]
    """The value of each counted trial."""
    nominal: float | None = None
    """The nominal trial's value."""
    at: float | None = None
    """A value asked about, in the recorded unit."""

    at_or_under: Share | None = None
    """The trials at or under `at`."""


@lru_cache(maxsize=1)
def _trial_cache(workdir: Path, job_id: str) -> TrialCache:
    return TrialCache()


@lru_cache(maxsize=1)
def _built(workdir: Path, job_id: str, n_done: int) -> JobTable:
    return read_job_table(workdir, _trial_cache(workdir, job_id))


_TABLE_LOCK = threading.Lock()


def _read(workdir: Path, job_id: str, n_done: int) -> JobTable:
    # the page asks for many sections at once, so one builds and the rest wait
    with _TABLE_LOCK:
        return _built(workdir, job_id, n_done)


@lru_cache(maxsize=1)
def _any_effects(workdir: Path, job_id: str, n_done: int) -> pl.DataFrame:
    return _read(workdir, job_id, n_done).any_effects()


def cached_table(job: JobStatus) -> JobTable:
    """The job's table, read from disk again once more of its trials finish or the job is replaced."""
    return _read(job.workdir, job.id, job.n_done)


@dataclass
class _Search:
    """A search for groups of inputs, kept between the requests that carry it on."""

    n_done: int
    search: GroupSearch
    before: list[InputGroup] = field(default_factory=list)
    """What the search before this one found, shown while this one runs."""

    lock: threading.Lock = field(default_factory=threading.Lock)


_SEARCHES: OrderedDict[tuple[Path, str, str, int], _Search] = OrderedDict()
_SEARCHES_LOCK = threading.Lock()


def _search_of(job: JobStatus, metric: str, size: int) -> _Search:
    key = (job.workdir, job.id, metric, size)
    with _SEARCHES_LOCK:
        found = _SEARCHES.get(key)
        if found is None:
            search = cached_table(job).group_search(metric, size)
            found = _SEARCHES[key] = _Search(job.n_done, search)
        _SEARCHES.move_to_end(key)
        while len(_SEARCHES) > _SEARCHES_KEPT:
            _SEARCHES.popitem(last=False)
    return found


def trial_columns(job: JobStatus) -> list[CorrelationColumn]:
    """Every input, metric, and requirement of `job`, whether or not the matrix has it."""
    table = cached_table(job)
    return [
        CorrelationColumn.of(
            column, job.direction, numeric=table.data[column.key].dtype.is_numeric()
        )
        for column in table.columns
    ]


def trial_values(job: JobStatus, key: str) -> dict[str, float | bool | str] | None:
    """Each trial's value in the column `key`, by trial folder name, or `None` when `job` has no such column. A trial with nothing there, or a number that is not finite, is left out."""
    table = cached_table(job)
    if key not in {column.key for column in table.columns}:
        return None
    return {
        job.trial_num_to_path(number).name: value
        for number, value in zip(table.data["trial"], table.data[key], strict=True)
        if value is not None
        and not (isinstance(value, float) and not math.isfinite(value))
    }


def input_draws(job: JobStatus, key: str) -> InputDraws | None:
    """The distribution of the input in the column `key` and what each trial of `job` drew of it, or `None` when `job` has no such input. A trial that drew nothing, or a number that is not finite, is left out."""
    table = cached_table(job)
    column = next((c for c in table.of_kind("input") if c.key == key), None)
    if column is None:
        return None
    dists = read_distributions(job.workdir)
    dist = next(
        (d for d in (dists or {}).values() if d.name == column.distribution), None
    )
    if dist is None:
        return None

    draws: list[InputDraw] = []
    for number, value in zip(table.data["trial"], table.data[key], strict=True):
        if value is None or (isinstance(value, float) and not math.isfinite(value)):
            continue
        z_score, percentile = z_and_percentile(
            dist, value if isinstance(value, float) else None
        )
        draws.append(
            InputDraw(
                trial=job.trial_num_to_path(number).name,
                value=value,
                z_score=z_score,
                percentile=percentile,
                nominal=number == NOMINAL_TRIAL_NUM,
            )
        )
    return InputDraws(
        column=CorrelationColumn.of(column),
        distribution=dist_entry(dist, {}),
        draws=draws,
    )


def score_history(job: JobStatus, key: str | None = None) -> ScoreHistory | None:
    """The scores of the optimization `job`, or the values of its metric `key`, or `None` when none of its trials has them. A trial with no finite value is left out."""
    table = cached_table(job)
    column = next(
        (
            c
            for c in table.columns
            if (c.is_score if key is None else c.key == key and c.kind == "metric")
        ),
        None,
    )
    if column is None:
        return None
    scored = sorted(
        (number, value)
        for number, value in zip(table.data["trial"], table.data[column.key])
        if value is not None and math.isfinite(value)
    )
    generations = [
        status.generation if (status := job.get_trial_status(number)) else None
        for number, _ in scored
    ]
    return ScoreHistory(
        trials=[job.trial_num_to_path(number).name for number, _ in scored],
        numbers=[number for number, _ in scored],
        scores=[value for _, value in scored],
        column=column.key,
        is_score=column.is_score,
        minimize=column.is_score and job.direction is Direction.MINIMIZE,
        generations=generations if any(g is not None for g in generations) else [],
        generation_size=job.generation_size,
    )


def correlation_report(job: JobStatus) -> CorrelationReport:
    """The rank correlation of each numeric input drawn from a distribution with each metric and requirement of `job`, or why there is none. It is worked out once for each count of finished trials, since the page asks again every time it opens."""
    report = _correlation_report(job.workdir, job.id, job.n_done, job.job_type)
    # the cached one is shared, so a caller that changes its answer does not change the next one's
    return report.model_copy(deep=True)


@lru_cache(maxsize=4)
def _correlation_report(
    workdir: Path, job_id: str, n_done: int, job_type: JobType
) -> CorrelationReport:
    note = (
        f"{DESIGN_VARIABLES_NOTE} Morph shows which of them mattered."
        if job_type == JobType.OPTIMIZE
        else ""
    )
    table = _read(workdir, job_id, n_done)
    if not (table.of_kind("metric") or table.of_kind("requirement")):
        return CorrelationReport(
            reason="No finished trial has recorded a metric or a requirement.",
            note=note,
        )
    if not table.of_kind("input"):
        return CorrelationReport(
            reason="No input is drawn from a distribution, so there is nothing to correlate.",
            note=note,
        )
    correlations = table.correlations()
    if correlations.is_empty():
        return CorrelationReport(
            reason="Nothing to correlate yet. It takes at least three finished trials besides the nominal one, with an input and an output that both vary.",
            note=note,
        )
    present = set(correlations["input"]) | set(correlations["output"])
    columns = [CorrelationColumn.of(c) for c in table.columns if c.key in present]
    return CorrelationReport(
        note=note,
        inputs=[c for c in columns if c.kind == "input"],
        outputs=[c for c in columns if c.kind != "input"],
        pairs=[Correlation(**row) for row in correlations.iter_rows(named=True)],
    )


def pair_fits(
    job: JobStatus,
    source: str,
    output: str,
    kinds: Sequence[FitKind],
    *,
    through: FitPoint | None = None,
    unit: str | None = None,
) -> FitReport | None:
    """Curves fitted to the counted trials of a metric against an input, with where each reaches the metric's limits, or `None` when there is no such pair.

    Args:
        job: The job.
        source: Column key of the input.
        output: Column key of the metric.
        kinds: The curves to fit.
        through: A point every curve passes through, its value in the unit the metric was recorded in.
        unit: The unit to fit the metric in, one that its recorded unit converts to. `None` is the recorded one.

    Returns:
        The fits, or `None`.

    Raises:
        ValueError: The output is a requirement, whose passes and fails take no curve, or the metric cannot be shown in `unit`.

    """
    points = pair_points(job, source, output)
    if points is None:
        return None
    if points.output.kind != "metric":
        raise ValueError("Curves are fitted to metrics, not to passes and fails")
    scale, offset = _into(points.output, unit)

    def shown(value: float) -> float:
        return value * scale + offset

    return fit_curves(
        points.x,
        [shown(value) for value in points.y],
        kinds,
        through=None if through is None else FitPoint(x=through.x, y=shown(through.y)),
        levels=[Level(name=name, y=shown(at)) for name, at in _limits(points.output)],
    )


def _into(column: CorrelationColumn, unit: str | None) -> tuple[float, float]:
    """The scale and offset that take a metric's values into `unit`, where `None` is the one it was recorded in."""
    if unit is None or unit == column.unit:
        return 1.0, 0.0
    offered = unit_conversions(column.unit).conversions if column.unit else []
    conversion = next((c for c in offered if c.unit == unit), None)
    if conversion is None:
        raise ValueError(
            f"{column.unit or 'A metric without a unit'} cannot be shown in {unit}"
        )
    return conversion.scale, conversion.offset


def _limits(column: CorrelationColumn) -> list[tuple[str, float]]:
    limits = (("lower limit", column.lower), ("upper limit", column.upper))
    return [(name, at) for name, at in limits if at is not None]


def _in_unit(column: CorrelationColumn, unit: str | None) -> CorrelationColumn:
    """`column` with its label and limits in `unit`, one that its recorded unit converts to."""
    if unit is None or unit == column.unit:
        return column
    scale, offset = _into(column, unit)

    def shown(value: float | None) -> float | None:
        return None if value is None else value * scale + offset

    return column.model_copy(
        update={
            "unit": unit,
            "label": column.label.replace(f"({column.unit})", f"({unit})"),
            "lower": shown(column.lower),
            "upper": shown(column.upper),
        }
    )


@lru_cache(maxsize=16)
def _found_rule(
    workdir: Path, job_id: str, n_done: int, output: str, unit: str | None
) -> tuple[Rule, list[int]] | None:
    table = _read(workdir, job_id, n_done)
    column = next(c for c in table.columns if c.key == output)
    if unit is not None and unit != column.unit:
        recorded = CorrelationColumn.of(column)
        scale, offset = _into(recorded, unit)
        shown = _in_unit(recorded, unit)
        table = table.model_copy(
            update={
                "data": table.data.with_columns(pl.col(output) * scale + offset),
                "columns": [
                    c.model_copy(
                        update={
                            "unit": unit,
                            "lower": shown.lower,
                            "upper": shown.upper,
                        }
                    )
                    if c.key == output
                    else c
                    for c in table.columns
                ],
            }
        )
    return table.rule(output)


def rule_report(
    job: JobStatus, output: str, unit: str | None = None
) -> RuleReport | None:
    """The rule of thumb for a metric or requirement, with the trials behind its points, or `None` when `output` is neither of `job`. See `JobTable.rule`.

    Args:
        job: The job.
        output: Column key of the metric or requirement.
        unit: The unit to give a metric and its rule in, one that its recorded unit converts to. `None` is the recorded one.

    Returns:
        The report, or `None`.

    Raises:
        ValueError: The output cannot be shown in `unit`.

    """
    table = cached_table(job)
    column = next(
        (c for c in table.columns if c.key == output and c.kind != "input"), None
    )
    if column is None:
        return None
    recorded = CorrelationColumn.of(column)
    shown = _in_unit(recorded, unit)
    found = _found_rule(job.workdir, job.id, job.n_done, output, shown.unit)
    if found is None:
        return RuleReport(
            output=shown,
            reason=f"No inputs explain this beyond chance, or fewer than {MIN_RULE_TRIALS} trials have it.",
        )
    rule, numbers = found
    scale, offset = _into(recorded, unit)

    def trial_name(number: int) -> str:
        return job.trial_num_to_path(number).name

    verdict = (
        column
        if column.kind == "requirement"
        else next(
            (c for c in table.of_kind("requirement") if c.name == column.name), None
        )
    )
    passed = None
    if verdict is not None:
        by_trial = dict(zip(table.data["trial"], table.data[verdict.key]))
        passed = [bool(by_trial[number]) for number in numbers]
    nominal = None
    first = table.nominal(column.kind == "requirement")
    if rule.nominal_predicted is not None and first.height:
        value = first[output][0]
        if value is not None:
            measured = float(value)
            if column.kind == "metric":
                measured = measured * scale + offset
            nominal = TrialPoint(
                trial=trial_name(first["trial"][0]),
                x=rule.nominal_predicted,
                y=measured,
                passed=None if verdict is None else first[verdict.key][0],
            )
    return RuleReport(
        output=shown,
        rule=rule,
        trials=[trial_name(number) for number in numbers],
        passed=passed,
        nominal=nominal,
    )


def any_effect_report(job: JobStatus) -> AnyEffectReport:
    """How much each metric and requirement of `job` depends on each numeric input in any way."""
    effects = _any_effects(job.workdir, job.id, job.n_done)
    if effects.is_empty():
        return AnyEffectReport(
            reason=f"This takes at least {MIN_TRIALS} finished trials besides the nominal one."
        )
    return AnyEffectReport(
        pairs=[
            AnyEffect(**row, stands_out=row["p_value"] < 1 - CONFIDENCE)
            for row in effects.iter_rows(named=True)
        ]
    )


def group_ranking(
    job: JobStatus,
    output: str,
    size: int = 2,
    count: int = GROUPS_SHOWN,
    seconds: float | None = SEARCH_SECONDS,
) -> GroupRanking | None:
    """The groups of inputs that explain most of a metric, searching for them for a while first.

    Args:
        job: The job.
        output: Column key of the metric.
        size: How many inputs a group has, cut to how many the job has.
        count: How many groups to give.
        seconds: How long to search before answering, or `None` to finish the search.

    Returns:
        The ranking, or `None` when `output` is not a metric of `job`.

    """
    table = cached_table(job)
    columns = {column.key: column for column in table.columns}
    metric = columns.get(output)
    if metric is None or metric.kind != "metric":
        return None
    largest = min(len(table.numeric_inputs()), MAX_GROUP_SIZE)
    if largest < 2:
        return GroupRanking(reason="It takes two inputs drawn from distributions.")
    size = max(2, min(size, largest))
    kept = _search_of(job, output, size)
    with kept.lock:
        if kept.search.finished and kept.n_done != job.n_done:
            # more trials have finished, so search again and show the last answer meanwhile
            kept.before = kept.search.best(count)
            kept.search = cached_table(job).group_search(output, size)
            kept.n_done = job.n_done
        search = kept.search
        finished = search.advance(seconds)
        groups = search.best(count) if finished else kept.before[:count]
        current = finished and kept.n_done == job.n_done
    reason = ""
    if current and not groups:
        reason = f"Too few finished trials to fit a surface over {size} inputs, or the metric never changes."
    return GroupRanking(
        reason=reason,
        size=size,
        largest=largest,
        groups=[
            RankedGroup(
                inputs=[CorrelationColumn.of(columns[key]) for key in group.inputs],
                shares=group.shares,
                trials=group.trials,
                beyond_chance=group.beyond_chance,
            )
            for group in groups
        ],
        searching=not current,
        done=search.done,
        total=search.total,
        searched=search.searched,
        possible=search.possible,
        every=search.every,
    )


def trade_off(
    job: JobStatus,
    first: str,
    second: str,
    output: str,
    *,
    target: float | None = None,
    unit: str | None = None,
) -> TradeOff | None:
    """A metric over two inputs, with a surface fitted to the counted trials and the lines where it is at the metric's limits and at `target`. A metric with neither gets a few lines through its middle.

    Args:
        job: The job.
        first: Column key of the input across.
        second: Column key of the input up.
        output: Column key of the metric.
        target: A value to draw a line at, in the unit the metric was recorded in.
        unit: The unit to give the metric in, one that its recorded unit converts to. `None` is the recorded one.

    Returns:
        The trade-off, or `None` when the columns are not two inputs and a metric of `job`.

    Raises:
        ValueError: The metric cannot be shown in `unit`.

    """
    table = cached_table(job)
    columns = {column.key: column for column in table.columns}
    numeric = {column.key for column in table.numeric_inputs()}
    metric = columns.get(output)
    if (
        first == second
        or not {first, second} <= numeric
        or metric is None
        or metric.kind != "metric"
    ):
        return None
    recorded = CorrelationColumn.of(metric)
    scale, offset = _into(recorded, unit)
    shown_column = _in_unit(recorded, unit)

    def shown(value: float) -> float:
        return value * scale + offset

    verdict = next(
        (c for c in table.of_kind("requirement") if c.name == metric.name), None
    )
    plottable = [pl.col(key).is_finite() for key in (first, second, output)]
    rows = table.sampled().filter(plottable)
    values = [shown(value) for value in rows[output]]

    levels = trade_off_levels(
        shown_column.lower,
        shown_column.upper,
        values,
        None if target is None else shown(target),
    )

    def trial_name(number: int) -> str:
        return job.trial_num_to_path(number).name

    passed = None if verdict is None else rows[verdict.key].fill_null(False).to_list()
    nominal = table.nominal().filter(plottable)
    nominal_point = None
    if nominal.height:
        nominal_point = TrialPoint(
            trial=trial_name(nominal["trial"][0]),
            x=nominal[first][0],
            y=nominal[second][0],
            passed=None if verdict is None else nominal[verdict.key][0],
        )
    return TradeOff(
        first=CorrelationColumn.of(columns[first]),
        second=CorrelationColumn.of(columns[second]),
        output=shown_column,
        trials=[trial_name(number) for number in rows["trial"]],
        x=rows[first].to_list(),
        y=rows[second].to_list(),
        value=values,
        passed=passed,
        nominal=nominal_point,
        nominal_value=shown(nominal[output][0]) if nominal.height else None,
        surface=fit_surface(rows[first], rows[second], values, levels)
        if values
        else None,
    )


def requirements_report(
    job: JobStatus,
    coverage: float | None = None,
    confidence: float | None = None,
    errors_fail: bool = False,
    allowed_failures: int | None = None,
) -> RequirementsReport:
    """Whether the trials of `job` meet each requirement: show it passes at least as often as `coverage`. See `JobTable.pass_rates`.

    Args:
        job: The job.
        coverage: The share of all possible trials that have to pass, between 0 and 1. `None` is `JobTable.default_coverage`.
        confidence: How sure to be, between 0 and 1. `None` is `default_confidence`.
        errors_fail: Count errored trials as failures.
        allowed_failures: The fewest failures to plan the trials needed around. `None` is `default_allowed_failures`.

    Returns:
        The report.

    """
    if job.job_type == JobType.OPTIMIZE:
        return RequirementsReport(reason=_NOT_RANDOM_FOR_OPTIMIZATION)
    table = cached_table(job)
    if not table.of_kind("requirement"):
        return RequirementsReport(reason="No finished trial has checked a requirement.")
    if confidence is None:
        confidence = default_confidence()
    if coverage is None:
        coverage = table.default_coverage(confidence)
    if allowed_failures is None:
        allowed_failures = default_allowed_failures()
    rates = table.pass_rates(coverage, confidence, errors_fail, allowed_failures)
    counted = table.sampled(include_terminated=True).height
    if errors_fail:
        counted += table.errored()
    of_trials, allowed = pass_allowance(counted, coverage, confidence, allowed_failures)
    checks = {column.name: column.checks for column in table.of_kind("requirement")}
    return RequirementsReport(
        coverage=coverage,
        confidence=confidence,
        allowed_failures=allowed_failures,
        needed=trials_to_show(allowed_failures, coverage, confidence),
        trials=counted,
        of_trials=of_trials,
        allowed=allowed,
        errored=table.errored(),
        errors_fail=errors_fail,
        requirements=[
            RequirementRate(**row, checks=checks[row["requirement"]])
            for row in rates.iter_rows(named=True)
        ],
    )


def bounds_report(
    job: JobStatus, coverage: float | None = None, confidence: float | None = None
) -> BoundsReport:
    """What the share `coverage` of all possible trials stays within, for each metric of `job`. See `JobTable.percentile_bounds`.

    Args:
        job: The job.
        coverage: The share, between 0 and 1. `None` is `JobTable.default_coverage`.
        confidence: How sure to be of the bounds, between 0 and 1. `None` is `default_confidence`.

    Returns:
        The report.

    """
    table = cached_table(job)
    if job.job_type == JobType.OPTIMIZE:
        return BoundsReport(reason=_NO_BOUNDS_FOR_OPTIMIZATION)
    metrics = table.of_kind("metric")
    if not metrics:
        return BoundsReport(reason="No finished trial has recorded a metric.")
    if confidence is None:
        confidence = default_confidence()
    bounds = {
        row["metric"]: row
        for row in table.percentile_bounds(coverage, confidence=confidence).iter_rows(
            named=True
        )
    }
    first = bounds[metrics[0].name]
    return BoundsReport(
        coverage=first["coverage"],
        confidence=confidence,
        needed=first["needed"],
        metrics=[
            MetricBound(
                column=CorrelationColumn.of(metric),
                limits_vary=metric.limits_vary,
                under=bounds[metric.name]["under"],
                over=bounds[metric.name]["over"],
                trials=bounds[metric.name]["trials"],
                left_out=bounds[metric.name]["left_out"],
            )
            for metric in metrics
        ],
    )


def metric_values(
    job: JobStatus,
    metric: str,
    at: float | None = None,
    confidence: float | None = None,
) -> MetricValues | None:
    """The values a metric's bounds are taken from, or `None` when `metric` is not a metric of `job`.

    Args:
        job: The job.
        metric: Column key of the metric.
        at: A value, in the unit the metric was recorded in, to say how likely a trial is to land at or under.
        confidence: How sure to be of the range that probability lies in. `None` is `default_confidence`.

    Returns:
        The values, or `None`.

    """
    table = cached_table(job)
    column = next((c for c in table.of_kind("metric") if c.key == metric), None)
    if column is None:
        return None
    if confidence is None:
        confidence = default_confidence()
    values = table.sampled()[metric].drop_nulls()
    values = values.filter(values.is_finite())
    nominal = table.nominal()[metric].drop_nulls()
    asked = None
    if at is not None and len(values):
        asked = Share.of(int((values <= at).sum()), len(values), confidence)
    return MetricValues(
        column=CorrelationColumn.of(column),
        values=values.to_list(),
        nominal=nominal[0] if len(nominal) and math.isfinite(nominal[0]) else None,
        at=at,
        at_or_under=asked,
    )


def pair_points(job: JobStatus, source: str, output: str) -> PairPoints | None:
    """The trials of one cell, as the matrix counted them, and the nominal one beside them, or `None` when the columns are not an input and an output of `job`."""
    table = cached_table(job)
    columns = {column.key: column for column in table.columns}
    x, y = columns.get(source), columns.get(output)
    if (
        x is None
        or y is None
        or x.kind != "input"
        or y.kind == "input"
        or not table.data[x.key].dtype.is_float()
    ):
        return None

    verdict = (
        y
        if y.kind == "requirement"
        else next((c for c in table.of_kind("requirement") if c.name == y.name), None)
    )
    include_terminated = y.kind == "requirement"
    plottable = [pl.col(x.key).is_finite(), pl.col(y.key).is_not_null()]
    if y.kind == "metric":
        plottable.append(pl.col(y.key).is_finite())

    def points(rows: pl.DataFrame) -> list[TrialPoint]:
        rows = rows.filter(plottable)
        passed = (
            [None] * rows.height
            if verdict is None
            else rows[verdict.key].fill_null(False).to_list()
        )
        return [
            TrialPoint(
                trial=job.trial_num_to_path(number).name, x=across, y=up, passed=ok
            )
            for number, across, up, ok in zip(
                rows["trial"], rows[x.key], rows[y.key].cast(pl.Float64), passed
            )
        ]

    counted = points(table.sampled(include_terminated))
    return PairPoints(
        input=CorrelationColumn.of(x),
        output=CorrelationColumn.of(y),
        trials=[point.trial for point in counted],
        x=[point.x for point in counted],
        y=[point.y for point in counted],
        passed=None if verdict is None else [bool(point.passed) for point in counted],
        nominal=next(iter(points(table.nominal(include_terminated))), None),
    )
