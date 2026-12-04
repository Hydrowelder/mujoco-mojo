"""
A job as a table with a row for each trial: what it drew of each input, what it measured, which requirements it passed, and how it ended. `read_job_table` reads one from a workdir, and `mujoco_mojo.utils.output_statistics` plots it with Trendify.

```python
table = mojo.utils.job_table.read_job_table(Path("mojo-models"))
table.data  # a Polars DataFrame
table.correlations()
table.pass_rates()
```
"""

from __future__ import annotations

import math
from collections import Counter
from pathlib import Path
from typing import Any, Literal

import numpy as np
import polars as pl
import stochas
from pydantic import BaseModel, ConfigDict
from scipy import stats

from mujoco_mojo.stochas import NOMINAL_TRIAL_NUM, ureg
from mujoco_mojo.utils.layers.dojo.trial_dists import (
    extract_sampled_labels,
    extract_sampled_values,
    read_distributions,
    read_named_values,
    sampled_values_in_dist_unit,
)
from mujoco_mojo.utils.log import get_logger
from mujoco_mojo.utils.statusing import (
    TRIAL_STATUS_FNAME,
    Completion,
    MetricResult,
    TrialStatus,
)

__all__ = [
    "CONFIDENCE",
    "DESIGN_VARIABLES_NOTE",
    "JobColumn",
    "JobTable",
    "noise_floor",
    "read_job_table",
]

logger = get_logger(__name__)

CONFIDENCE = 0.95
"""Confidence of the lower bound on a pass rate, and of the noise floor of a correlation."""

DESIGN_VARIABLES_NOTE = "Design variables are left out, since the optimizer chooses them rather than drawing them at random."
"""What to say beside an optimization's correlations, which are of the inputs it drew from distributions."""

MAX_INPUT_SIZE = 12
"""The most numbers one draw of an input can hold and still get a column for each. A larger one, such as a noise history, is left out."""

type Kind = Literal["input", "metric", "requirement"]

CORRELATION_SCHEMA = {
    "input": pl.String,
    "output": pl.String,
    "r": pl.Float64,
    "trials": pl.Int64,
    "noise_floor": pl.Float64,
}

PASS_RATE_SCHEMA = {
    "requirement": pl.String,
    "passed": pl.Int64,
    "trials": pl.Int64,
    "pass_rate": pl.Float64,
    "lower_bound": pl.Float64,
}


class JobColumn(BaseModel):
    """What one column of a job table holds."""

    model_config = ConfigDict(frozen=True, use_attribute_docstrings=True)

    kind: Kind
    """Whether the column is an input's draws, a metric, or a requirement's verdicts."""

    name: str
    """Name of the input, metric, or requirement. An input that draws several numbers has a column for each, named like `position[0]`."""

    label: str
    """The name to show, with the unit if there is one. No two inputs or metrics share it."""

    category: str | None = None
    """Category of an input."""

    unit: str | None = None
    """Unit of the column's numbers, which for an input is the unit its distribution was declared in."""

    lower: float | None = None
    """A metric's lower limit, when every trial has the same."""

    upper: float | None = None
    """A metric's upper limit, when every trial has the same."""

    limits_vary: bool = False
    """Whether a metric's limits differ from trial to trial."""

    @property
    def key(self) -> str:
        """The column's name in the table, such as `metric:peak_height`."""
        return f"{self.kind}:{self.name}"


def noise_floor(trials: int) -> float:
    """The size a rank correlation of this many trials has to reach to stand out from chance, at `CONFIDENCE`. Unrelated columns exceed it about one time in twenty."""
    if trials < 2:
        return math.inf
    return float(stats.norm.ppf(0.5 + CONFIDENCE / 2)) / math.sqrt(trials - 1)


class JobTable(BaseModel):
    """The trials of a job as a table, and the statistics of it."""

    model_config = ConfigDict(
        frozen=True, arbitrary_types_allowed=True, use_attribute_docstrings=True
    )

    data: pl.DataFrame
    """A row for each trial, in trial order, with `trial`, `completion`, and a column for each of `columns` under its `key`. A trial with nothing to put in a column has a null there."""

    columns: list[JobColumn]
    """The inputs, then the metrics, then the requirements."""

    def of_kind(self, kind: Kind) -> list[JobColumn]:
        """The columns of one kind, in table order."""
        return [column for column in self.columns if column.kind == kind]

    def finished(self, include_terminated: bool = False) -> pl.DataFrame:
        """
        The rows of the trials with results. Errored trials have none.

        Args:
            include_terminated: Also keep trials a requirement terminated. Their metrics were measured over a shorter run.

        """
        kept = [Completion.SUCCESS, Completion.FAILURE]
        if include_terminated:
            kept.append(Completion.TERMINATED)
        return self.data.filter(
            pl.col("completion").is_in([completion.value for completion in kept])
        )

    def nominal(self, include_terminated: bool = False) -> pl.DataFrame:
        """
        The nominal trial's row, which is shown beside the statistics and not counted in them, since it was chosen rather than drawn at random. Empty when it has no results.

        Args:
            include_terminated: Also give it when a requirement terminated it.

        """
        return self.finished(include_terminated).filter(
            pl.col("trial") == NOMINAL_TRIAL_NUM
        )

    def sampled(self, include_terminated: bool = False) -> pl.DataFrame:
        """
        The rows statistics are taken from: every finished trial but the nominal one, which was not drawn at random.

        Args:
            include_terminated: Also keep trials a requirement terminated. Their metrics were measured over a shorter run.

        """
        return self.finished(include_terminated).filter(
            pl.col("trial") != NOMINAL_TRIAL_NUM
        )

    def correlations(self, include_terminated: bool = False) -> pl.DataFrame:
        """
        The Spearman rank correlation of each numeric input with each metric and requirement, where a pass counts as 1 and a fail as 0.

        A pair is left out when fewer than three trials have both, or either never changes.

        Args:
            include_terminated: Also use terminated trials for metrics. Requirements always use them, since termination is one of their outcomes.

        Returns:
            Columns `input` and `output` (column keys), `r`, `trials`, and `noise_floor`, the size `r` has to reach to stand out from chance.

        """
        rows: list[dict[str, Any]] = []
        inputs = [c for c in self.of_kind("input") if self.data[c.key].dtype.is_float()]
        for output in [*self.of_kind("metric"), *self.of_kind("requirement")]:
            trials = self.sampled(include_terminated or output.kind == "requirement")
            for source in inputs:
                pairs = trials.select(
                    x=pl.col(source.key), y=pl.col(output.key).cast(pl.Float64)
                ).filter(pl.col("x").is_finite(), pl.col("y").is_finite())
                if (
                    pairs.height < 3
                    or pairs["x"].n_unique() < 2
                    or pairs["y"].n_unique() < 2
                ):
                    continue
                r = np.corrcoef(
                    stats.rankdata(pairs["x"].to_numpy()),
                    stats.rankdata(pairs["y"].to_numpy()),
                )[0, 1]
                rows.append(
                    {
                        "input": source.key,
                        "output": output.key,
                        "r": float(r),
                        "trials": pairs.height,
                        "noise_floor": noise_floor(pairs.height),
                    }
                )
        return pl.DataFrame(rows, schema=CORRELATION_SCHEMA)

    def pass_rates(self) -> pl.DataFrame:
        """
        How often each requirement passed, over the sampled trials, terminated ones included.

        Returns:
            Columns `requirement` (its name), `passed`, `trials`, `pass_rate`, and `lower_bound`, the least the true pass rate is at `CONFIDENCE` (Clopper-Pearson, one sided).

        """
        trials = self.sampled(include_terminated=True)
        rows: list[dict[str, Any]] = []
        for column in self.of_kind("requirement"):
            verdicts = trials[column.key].drop_nulls()
            total = len(verdicts)
            if total == 0:
                continue
            passed = int(verdicts.sum())
            lower = (
                float(stats.beta.ppf(1 - CONFIDENCE, passed, total - passed + 1))
                if passed
                else 0.0
            )
            rows.append(
                {
                    "requirement": column.name,
                    "passed": passed,
                    "trials": total,
                    "pass_rate": passed / total,
                    "lower_bound": lower,
                }
            )
        return pl.DataFrame(rows, schema=PASS_RATE_SCHEMA)


def read_job_table(workdir: Path) -> JobTable:
    """
    Reads every trial of a job into a table. A trial without a readable status file is left out.

    Args:
        workdir: The job's working directory, which holds `trials/` and `stochas/`.

    """
    trials = _read_trials(workdir)
    statuses = [status for status, _ in trials]
    columns: list[JobColumn] = []
    series: list[pl.Series] = [
        pl.Series("trial", [s.trial_num for s in statuses], dtype=pl.Int64),
        pl.Series(
            "completion", [s.completion.value for s in statuses], dtype=pl.String
        ),
    ]
    _add_inputs(columns, series, workdir, [named for _, named in trials])
    _add_metrics(columns, series, statuses)
    _add_requirements(columns, series, statuses)
    return JobTable(data=pl.DataFrame(series), columns=_unique_labels(columns))


def _read_trials(workdir: Path) -> list[tuple[TrialStatus, dict[str, Any]]]:
    """Each trial's status and named values, in trial order."""
    found: list[tuple[TrialStatus, dict[str, Any]]] = []
    for path in (workdir / "trials").glob(f"*/{TRIAL_STATUS_FNAME}"):
        try:
            status = TrialStatus.model_validate_json(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as e:
            logger.warning(f"Could not read {path}, so its trial is left out: {e}")
            continue
        found.append((status, read_named_values(path.parent)))
    return sorted(found, key=lambda trial: trial[0].trial_num)


def _draw(dist: stochas.AnyDist, named: dict[str, Any]) -> list[float] | list[str]:
    """What one trial drew of `dist`: numbers in the unit it was declared in, or the choices of a categorical one. Empty when the trial drew none."""
    if not isinstance(dist, stochas.CategoricalDistribution):
        return sampled_values_in_dist_unit(named, dist) or []
    if labels := extract_sampled_labels(named, dist.name):
        return labels
    # a choice that is a number was saved as one
    return [f"{number:g}" for number in extract_sampled_values(named, dist.name) or []]


def _add_inputs(
    columns: list[JobColumn],
    series: list[pl.Series],
    workdir: Path,
    named_values: list[dict[str, Any]],
) -> None:
    dists = read_distributions(workdir)
    if dists is None:
        return
    plotted: list[stochas.AnyDist] = list(dists.values())
    for dist in plotted:
        # a permutation is an ordering, which no one number stands for
        if isinstance(dist, stochas.PermutationDistribution):
            continue
        draws = [_draw(dist, named) for named in named_values]
        size = max((len(draw) for draw in draws), default=0)
        if size > MAX_INPUT_SIZE:
            logger.warning(
                f"{dist.name} draws {size} numbers at a time, more than the {MAX_INPUT_SIZE} that get a column each, so it is left out"
            )
            continue
        categorical = isinstance(dist, stochas.CategoricalDistribution)
        unit = None if dist.unit is None else str(dist.unit)
        for index in range(size):
            suffix = "" if size == 1 else f"[{index}]"
            shown = f"{dist.display_name or dist.name}{suffix}"
            column = JobColumn(
                kind="input",
                name=f"{dist.name}{suffix}",
                label=shown if unit is None else f"{shown} ({unit})",
                category=dist.category,
                unit=unit,
            )
            columns.append(column)
            series.append(
                pl.Series(
                    column.key,
                    [draw[index] if index < len(draw) else None for draw in draws],
                    dtype=pl.String if categorical else pl.Float64,
                    strict=False,
                )
            )


def _converted(
    value: float | None, from_unit: str | None, to_unit: str | None
) -> float | None:
    """`value` in `to_unit`, or `None` when there is none or it cannot be converted."""
    if value is None or from_unit == to_unit:
        return value
    if from_unit is None or to_unit is None:
        return None
    try:
        return float(ureg.Quantity(value, from_unit).to(to_unit).magnitude)
    except Exception:
        return None


def _shared_limit(limits: list[float | None]) -> tuple[float | None, bool]:
    """The one limit every trial has, and whether they differ."""
    first = limits[0]
    same = all(
        limit == first
        if limit is None or first is None
        # converting units leaves the last digits uncertain
        else math.isclose(limit, first, rel_tol=1e-9)
        for limit in limits
    )
    return (first, False) if same else (None, True)


def _add_metrics(
    columns: list[JobColumn], series: list[pl.Series], statuses: list[TrialStatus]
) -> None:
    per_trial: list[dict[str, MetricResult]] = [
        {metric.name: metric for metric in status.metrics} for status in statuses
    ]
    for name in dict.fromkeys(n for metrics in per_trial for n in metrics):
        results = [metrics.get(name) for metrics in per_trial]
        present = [result for result in results if result is not None]
        # every trial's numbers are put in the first's unit
        unit = None if present[0].unit is None else present[0].unit.name

        values: list[float | None] = []
        lowers: list[float | None] = []
        uppers: list[float | None] = []
        lost = 0
        for result in results:
            if result is None:
                values.append(None)
                continue
            own = None if result.unit is None else result.unit.name
            value = _converted(result.value, own, unit)
            lost += result.value is not None and value is None
            values.append(value)
            lowers.append(_converted(result.lower, own, unit))
            uppers.append(_converted(result.upper, own, unit))
        if lost:
            logger.warning(
                f"Metric {name} could not be put in {unit or 'no unit'} for {lost} trial(s), so they have no value"
            )

        lower, lower_varies = _shared_limit(lowers)
        upper, upper_varies = _shared_limit(uppers)
        column = JobColumn(
            kind="metric",
            name=name,
            label=name if unit is None else f"{name} ({unit})",
            unit=unit,
            lower=lower,
            upper=upper,
            limits_vary=lower_varies or upper_varies,
        )
        columns.append(column)
        series.append(pl.Series(column.key, values, dtype=pl.Float64, strict=False))


def _add_requirements(
    columns: list[JobColumn], series: list[pl.Series], statuses: list[TrialStatus]
) -> None:
    per_trial = [
        {result.name: result.passed for result in status.requirements}
        for status in statuses
    ]
    for name in dict.fromkeys(n for verdicts in per_trial for n in verdicts):
        column = JobColumn(kind="requirement", name=name, label=f"passes {name}")
        columns.append(column)
        series.append(
            pl.Series(
                column.key,
                [verdicts.get(name) for verdicts in per_trial],
                dtype=pl.Boolean,
            )
        )


def _unique_labels(columns: list[JobColumn]) -> list[JobColumn]:
    """The columns with the kind added to any label that two of them share."""
    counts = Counter(column.label for column in columns)
    return [
        column
        if counts[column.label] == 1
        else column.model_copy(update={"label": f"{column.label} [{column.kind}]"})
        for column in columns
    ]
