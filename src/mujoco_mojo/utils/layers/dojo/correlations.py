"""What the Mosaic shows from the job's table: the correlation matrix, its pair plots, and the values its tiles are sorted and filtered by."""

from __future__ import annotations

import math
from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path

import polars as pl
from pydantic import BaseModel, Field

from mujoco_mojo.utils.curve_fits import (
    FitKind,
    FitPoint,
    FitReport,
    Level,
    fit_curves,
)
from mujoco_mojo.utils.job_table import (
    DESIGN_VARIABLES_NOTE,
    JobColumn,
    JobTable,
    Kind,
    read_job_table,
)
from mujoco_mojo.utils.statusing import JobStatus, JobType

from .unit_conversions import unit_conversions

__all__ = [
    "Correlation",
    "CorrelationColumn",
    "CorrelationReport",
    "PairPoints",
    "TrialPoint",
    "cached_table",
    "correlation_report",
    "pair_fits",
    "pair_points",
    "trial_columns",
    "trial_values",
]


class CorrelationColumn(BaseModel):
    """An input, metric, or requirement of the matrix."""

    key: str
    kind: Kind
    name: str
    label: str
    unit: str | None = None
    lower: float | None = None
    upper: float | None = None

    @classmethod
    def of(cls, column: JobColumn) -> CorrelationColumn:
        """The part of a table column the page needs."""
        return cls(
            key=column.key,
            kind=column.kind,
            name=column.name,
            label=column.label,
            unit=column.unit,
            lower=column.lower,
            upper=column.upper,
        )


class Correlation(BaseModel):
    """The rank correlation of one input with one output."""

    input: str
    output: str
    r: float
    trials: int
    noise_floor: float


class CorrelationReport(BaseModel):
    """The whole matrix."""

    reason: str = ""
    """Why there is nothing to show, or empty."""

    note: str = ""
    """What the matrix leaves out that a reader might look for, or empty."""

    inputs: list[CorrelationColumn] = Field(default_factory=list)
    outputs: list[CorrelationColumn] = Field(default_factory=list)
    pairs: list[Correlation] = Field(default_factory=list)


class TrialPoint(BaseModel):
    """One trial's point on a pair's plot."""

    trial: str
    """The trial folder's name."""

    x: float
    y: float

    passed: bool | None
    """The trial's verdict, for a requirement or a metric with limits."""


class PairPoints(BaseModel):
    """The trials behind one cell of the matrix."""

    input: CorrelationColumn
    output: CorrelationColumn
    trials: list[str]
    """Each point's trial folder name."""

    x: list[float]
    y: list[float]
    """The metric's values, or for a requirement 1 for a pass and 0 for a fail."""

    passed: list[bool] | None
    """Each trial's verdict, for a requirement or a metric with limits."""

    nominal: TrialPoint | None = None
    """The nominal trial, which is plotted and not counted, or `None` when it lacks either value."""


@lru_cache(maxsize=1)
def _read(workdir: Path, job_id: str, n_done: int) -> JobTable:
    return read_job_table(workdir)


def cached_table(job: JobStatus) -> JobTable:
    """The job's table, read from disk again once more of its trials finish or the job is replaced."""
    return _read(job.workdir, job.id, job.n_done)


def trial_columns(job: JobStatus) -> list[CorrelationColumn]:
    """Every input, metric, and requirement of `job`, whether or not the matrix has it."""
    return [CorrelationColumn.of(column) for column in cached_table(job).columns]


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


def correlation_report(job: JobStatus) -> CorrelationReport:
    """The rank correlation of each numeric input drawn from a distribution with each metric and requirement of `job`, or why there is none."""
    note = (
        f"{DESIGN_VARIABLES_NOTE} Morph shows which of them mattered."
        if job.job_type == JobType.OPTIMIZE
        else ""
    )
    table = cached_table(job)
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
    """
    Curves fitted to the counted trials of a metric against an input, with where each reaches the metric's limits, or `None` when there is no such pair.

    Args:
        job: The job.
        source: Column key of the input.
        output: Column key of the metric.
        kinds: The curves to fit.
        through: A point every curve passes through, its value in the unit the metric was recorded in.
        unit: The unit to fit the metric in, one that its recorded unit converts to. `None` is the recorded one.

    Raises:
        ValueError: The output is a requirement, whose passes and fails take no curve, or the metric cannot be shown in `unit`.

    """
    points = pair_points(job, source, output)
    if points is None:
        return None
    if points.output.kind != "metric":
        raise ValueError("Curves are fitted to metrics, not to passes and fails")
    recorded = points.output.unit
    scale, offset = 1.0, 0.0
    if unit is not None and unit != recorded:
        offered = unit_conversions(recorded).conversions if recorded else []
        conversion = next((c for c in offered if c.unit == unit), None)
        if conversion is None:
            raise ValueError(
                f"{recorded or 'A metric without a unit'} cannot be shown in {unit}"
            )
        scale, offset = conversion.scale, conversion.offset

    def shown(value: float) -> float:
        return value * scale + offset

    limits = (
        ("lower limit", points.output.lower),
        ("upper limit", points.output.upper),
    )
    return fit_curves(
        points.x,
        [shown(value) for value in points.y],
        kinds,
        through=None if through is None else FitPoint(x=through.x, y=shown(through.y)),
        levels=[Level(name=name, y=shown(at)) for name, at in limits if at is not None],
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
