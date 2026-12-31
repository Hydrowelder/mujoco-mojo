# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""A `trendify` record generator for what a Monte Carlo measured: tables of every trial, of the pass rates and of the bounds on each metric, a matrix of the rank correlation of each input with each metric and requirement and one of any effect, a histogram of each metric, a plot of each pair that stands out from chance, a rule of thumb for how the inputs work together on each metric and requirement, and the pairs of inputs that explain each metric, with a map of how they trade off.

An optimization gets the parts that still mean something when the optimizer chooses its designs, and a plot of its objective score.

Trendify calls it once for each trial folder, `<workdir>/trials/<trial>`. All of it needs the whole job, so the job's first trial returns every record and the others return none. The numbers come from `mujoco_mojo.utils.job_table`, which also gives them without Trendify.
"""

from __future__ import annotations

from collections.abc import Collection
from pathlib import Path
from typing import TYPE_CHECKING

from mujoco_mojo.utils.job_table import (
    DESIGN_VARIABLES_NOTE,
    JobColumn,
    JobTable,
    default_confidence,
    read_job_table,
)
from mujoco_mojo.utils.log import get_logger
from mujoco_mojo.utils.post_processing.common import (
    as_names,
    as_tag_prefixes,
    is_first_trial,
    read_job_status,
)
from mujoco_mojo.utils.statusing import JobType

# the modules that draw import trendify and matplotlib, so they are imported where they are used
if TYPE_CHECKING:
    import trendify

    from mujoco_mojo.utils.post_processing.output_statistics._drawing import Look

__all__ = ["generate_records"]

logger = get_logger(__name__)


def generate_records(
    trial_dir: Path,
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
    """Returns the statistics of a whole job from its first trial, and nothing from any other.

    The nominal trial and errored trials are left out of the statistics, and a Monte Carlo without metrics or requirements gives nothing. The nominal trial is still marked on each scatter plot, and a Monte Carlo lists it by itself in `tables/nominal`.

    An optimizer chooses its design variables, so an optimization gets no pass rates, bounds or histograms. It gets a table of its trials, the nominal one included, a plot of its objective score against trial number, read from the `study.db` Optuna saves in the workdir, and the correlations and input pairs of the inputs it drew from distributions, with a plot of each metric pair that stands out.

    Args:
        trial_dir: A trial's folder, `<workdir>/trials/<trial>`.
        inputs: Names of the inputs to correlate. `None` takes every input, unless `categories` is given.
        categories: Categories of the inputs to correlate. An input is taken if it is in `inputs` or in one of these.
        outputs: Names of the metrics and requirements to report. `None` takes all of them.
        min_correlation: The size a rank correlation has to reach for its pair to get a plot of its own. `None` is the size that stands out from chance for the number of trials.
        max_plots: The most pair plots to draw, taken strongest first. The plots of what a rank correlation misses are counted apart.
        include_terminated: Also use the metrics of trials a requirement terminated, which were measured over a shorter run.
        coverage: The share of all possible trials each metric's bounds hold, and that has to pass each requirement for it to be met, between 0 and 1. `None` is `JobTable.default_coverage`, which the `statistics.pass_probability` setting decides.
        confidence: How sure to be of those bounds and of each requirement's verdict. `None` is the `statistics.confidence` setting.
        errors_fail: Count each errored trial as a failure of every requirement. Otherwise pass rates leave them out.
        allowed_failures: The fewest failures to plan the trials of a requirement not yet met around. `None` is the `statistics.allowed_failures` setting.
        renderer: `trendify.Rastered()` for an image, the default, or `trendify.Vector()` for an SVG.
        grid: The grid of the plots with axes. `None` is trendify's MATLAB theme, and `trendify.Grid()` has none.
        tag_prefix: What each tag starts with, which sets the folder. A tuple nests folders, and a list writes every record under each prefix.
        warn: Whether to log a warning for anything that looks wrong.

    Returns:
        The records, tagged `(*tag_prefix, ...)`: each metric's histogram, the pass rates and the percentile bounds under `metrics`, everything about the inputs' effects under `correlation`, the trials under `tables`, and an optimization's score plot as `objective`.

    """
    import trendify

    from mujoco_mojo.utils.post_processing.output_statistics._drawing import Look
    from mujoco_mojo.utils.post_processing.output_statistics._optimization import (
        optimization_records,
    )
    from mujoco_mojo.utils.post_processing.output_statistics._plots import (
        add_metric_histogram,
    )
    from mujoco_mojo.utils.post_processing.output_statistics._tables import (
        add_bounds_table,
        add_pass_rate_table,
        add_trial_table,
    )

    trial_dir = trial_dir.resolve()
    if not is_first_trial(trial_dir):
        return []
    job_dir = trial_dir.parent.parent
    status = read_job_status(job_dir, warn=warn)
    table = _chosen(
        read_job_table(job_dir),
        as_names(inputs),
        as_names(categories),
        as_names(outputs),
        warn=warn,
    )
    look = Look(
        renderer=renderer if renderer is not None else trendify.Rastered(),
        grid=grid
        if grid is not None
        else trendify.Grid.from_theme(trendify.GridTheme.MATLAB),
        tag_prefixes=as_tag_prefixes(tag_prefix),
    )
    if status is not None and status.job_type == JobType.OPTIMIZE:
        records = optimization_records(
            job_dir, table, include_terminated, look, warn=warn
        )
        _add_correlations(
            records,
            table,
            include_terminated,
            min_correlation,
            max_plots,
            look,
            optimized=True,
            warn=warn,
        )
        return records
    if not (table.of_kind("metric") or table.of_kind("requirement")):
        return []
    if table.sampled(include_terminated=True).is_empty():
        if warn:
            logger.warning(
                f"{job_dir} has no finished trial besides the nominal one, so no statistics"
            )
        return []

    records: trendify.RecordList = []
    if confidence is None:
        confidence = default_confidence()
    if coverage is None:
        coverage = table.default_coverage(confidence, include_terminated)
    rates = {
        row["requirement"]: row
        for row in table.pass_rates(
            coverage, confidence, errors_fail, allowed_failures
        ).iter_rows(named=True)
    }
    add_trial_table(records, table, table.sampled(include_terminated), look)
    # by itself, so the spread under the other table stays one of random draws
    add_trial_table(
        records, table, table.nominal(include_terminated), look, name="nominal"
    )
    left_out = 0 if errors_fail else table.errored()
    add_pass_rate_table(records, rates, coverage, confidence, left_out, look)
    bounds = {
        row["metric"]: row
        for row in table.percentile_bounds(
            coverage, include_terminated, confidence
        ).iter_rows(named=True)
    }
    add_bounds_table(records, table, bounds, look)
    for metric in table.of_kind("metric"):
        add_metric_histogram(
            records,
            table,
            metric,
            rates,
            bounds[metric.name],
            include_terminated,
            look,
        )
    _add_correlations(
        records,
        table,
        include_terminated,
        min_correlation,
        max_plots,
        look,
        optimized=False,
        warn=warn,
    )
    return records


def _add_correlations(
    records: trendify.RecordList,
    table: JobTable,
    include_terminated: bool,
    min_correlation: float | None,
    max_plots: int,
    look: Look,
    *,
    optimized: bool,
    warn: bool,
) -> None:
    """The table and matrix of the rank correlations, a plot of each pair that stands out, and the same of what they miss, with the input pairs and the rules of thumb."""
    from mujoco_mojo.utils.post_processing.output_statistics._matrices import (
        add_correlation_matrix,
    )
    from mujoco_mojo.utils.post_processing.output_statistics._plots import (
        add_any_effects,
        add_input_pairs,
        add_standout_plots,
    )
    from mujoco_mojo.utils.post_processing.output_statistics._rules import add_rules
    from mujoco_mojo.utils.post_processing.output_statistics._tables import (
        add_correlation_table,
    )

    correlations = table.correlations(include_terminated)
    if correlations.is_empty():
        return
    add_correlation_table(records, table, correlations, look)
    note = DESIGN_VARIABLES_NOTE if optimized else ""
    add_correlation_matrix(records, table, correlations, look, note=note)
    add_standout_plots(
        records,
        table,
        correlations,
        include_terminated,
        min_correlation,
        max_plots,
        look,
        optimized=optimized,
        warn=warn,
    )
    add_any_effects(
        records,
        table,
        correlations,
        include_terminated,
        max_plots,
        look,
        optimized=optimized,
        note=note,
        warn=warn,
    )
    add_input_pairs(records, table, include_terminated, look)
    add_rules(records, table, include_terminated, look, optimized=optimized)


def _chosen(
    table: JobTable,
    inputs: frozenset[str] | None,
    categories: frozenset[str] | None,
    outputs: frozenset[str] | None,
    *,
    warn: bool,
) -> JobTable:
    """The table with only the columns asked for."""

    # an input that draws several numbers is asked for by its own name
    def base(column: JobColumn) -> str:
        return column.name.split("[")[0]

    def wanted(column: JobColumn) -> bool:
        if column.kind != "input":
            return outputs is None or column.name in outputs
        if inputs is None and categories is None:
            return True
        return (inputs is not None and base(column) in inputs) or (
            categories is not None and column.category in categories
        )

    if warn:
        # a misspelled name would otherwise report nothing, quietly
        for asked, present, what in (
            (inputs, {base(c) for c in table.of_kind("input")}, "input is named"),
            (
                categories,
                {c.category for c in table.of_kind("input")},
                "input is in the category",
            ),
            (
                outputs,
                {c.name for c in table.columns if c.kind != "input"},
                "metric or requirement is named",
            ),
        ):
            for name in sorted((asked or frozenset()) - present):
                logger.warning(f"No {what} {name}")
    return table.model_copy(update={"columns": [c for c in table.columns if wanted(c)]})
