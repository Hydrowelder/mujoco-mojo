"""
A `trendify` record generator for what a Monte Carlo measured: tables of every trial, of the pass rates and of the bounds on each metric, a matrix of the rank correlation of each input with each metric and requirement and one of any effect, a histogram of each metric, a plot of each pair that stands out from chance, a rule of thumb for how the inputs work together on each metric and requirement, and the pairs of inputs that explain each metric, with a map of how they trade off.

An optimization gets the parts that still mean something when the optimizer chooses its designs, and a plot of its objective score.

Trendify calls it once for each trial folder, `<workdir>/trials/<trial>`. All of it needs the whole job, so the job's first trial returns every record and the others return none. The numbers come from `mujoco_mojo.utils.job_table`, which also gives them without Trendify.
"""

from __future__ import annotations

import math
import textwrap
from collections.abc import Collection, Mapping
from pathlib import Path
from typing import Any, Literal

import numpy as np
import polars as pl
import trendify
from matplotlib.colors import to_rgb
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict

from mujoco_mojo.stochas import NOMINAL_TRIAL_NUM
from mujoco_mojo.utils.curve_fits import fit_surface
from mujoco_mojo.utils.defaults import STUDY_DB_FNAME
from mujoco_mojo.utils.dependence import CLEAR_P_VALUE
from mujoco_mojo.utils.input_histograms import (
    as_tag_prefixes,
    is_first_trial,
    read_job_status,
    rice_bins,
)
from mujoco_mojo.utils.job_table import (
    CONFIDENCE,
    DESIGN_VARIABLES_NOTE,
    PAIRING_ADDS,
    JobColumn,
    JobTable,
    default_confidence,
    further_trials_text,
    read_job_table,
    rounded_down,
    trade_off_levels,
)
from mujoco_mojo.utils.log import get_logger
from mujoco_mojo.utils.rules import Rule
from mujoco_mojo.utils.statusing import JobType

__all__ = ["generate_records"]

logger = get_logger(__name__)

# cyan and rose stay apart for readers who cannot tell red from green, and the marker shapes differ too. the Dojo draws its correlations in the same two
CYAN = trendify.Color.CYAN_500
ROSE = trendify.Color.ROSE_500
# an effect in any way has no direction, so it takes neither
VIOLET = trendify.Color.VIOLET_500
# the low, middle and high thirds of a metric, from rose to cyan as the Dojo colors a trade-off
THIRDS = (ROSE, "#7d7b99", CYAN)
NEUTRAL = "#efefef"
INK = "#191919"
MUTED = "#8a8a8a"
SURFACE = "#ffffff"

# the matrix is drawn in inches, so its text fits whatever the number of rows and columns
CELL_WIDTH = 1.35
CELL_HEIGHT = 0.42
CHARACTER_WIDTH = 0.075
HEADER_CHARACTERS = 17
HEADER_LINE = 0.18

# a pass rate is plotted against at most this many groups of an input
MAX_GROUPS = 8

# the pairs of inputs listed for each metric, and the least the leading one explains to get a map
PAIRS_LISTED = 5
MAPPED_SHARE = 0.5

# the most characters of a pass condition on a line of a plot's title
RULE_TITLE_CHARS = 62

SCORE_LABEL = "objective score"


class _Cell(BaseModel):
    """One cell of a matrix."""

    model_config = ConfigDict(frozen=True)

    size: float
    """What the inputs are ranked by."""

    text: str
    fill: str
    stands_out: bool


class _Look(BaseModel):
    """How the plots are drawn and tagged."""

    model_config = ConfigDict(arbitrary_types_allowed=True, frozen=True)

    renderer: trendify.Rastered | trendify.Vector
    grid: trendify.Grid
    tag_prefixes: tuple[tuple[str | int, ...], ...]

    def tags(self, *parts: str) -> trendify.Tags:
        """The tags of a record, one under each prefix."""
        return [(*prefix, *parts) for prefix in self.tag_prefixes]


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
    """
    Returns the statistics of a whole job from its first trial, and nothing from any other.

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
        The records, tagged `(*tag_prefix, ...)`: everything about the inputs' effects under `correlation`, an optimization's score plot as `objective`, and the rest under `histograms` and `tables`.

    """
    trial_dir = trial_dir.resolve()
    if not is_first_trial(trial_dir):
        return []
    job_dir = trial_dir.parent.parent
    status = read_job_status(job_dir, warn=warn)
    table = _chosen(
        read_job_table(job_dir),
        _as_names(inputs),
        _as_names(categories),
        _as_names(outputs),
        warn=warn,
    )
    look = _Look(
        renderer=renderer if renderer is not None else trendify.Rastered(),
        grid=grid
        if grid is not None
        else trendify.Grid.from_theme(trendify.GridTheme.MATLAB),
        tag_prefixes=as_tag_prefixes(tag_prefix),
    )
    if status is not None and status.job_type == JobType.OPTIMIZE:
        records = _optimization_records(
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
    _add_trial_table(records, table, table.sampled(include_terminated), look)
    # by itself, so the spread under the other table stays one of random draws
    _add_trial_table(
        records, table, table.nominal(include_terminated), look, name="nominal"
    )
    left_out = 0 if errors_fail else table.errored()
    _add_pass_rate_table(records, rates, coverage, confidence, left_out, look)
    bounds = {
        row["metric"]: row
        for row in table.percentile_bounds(
            coverage, include_terminated, confidence
        ).iter_rows(named=True)
    }
    _add_bounds_table(records, table, bounds, look)
    for metric in table.of_kind("metric"):
        _add_histogram(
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
    look: _Look,
    *,
    optimized: bool,
    warn: bool,
) -> None:
    """The table and matrix of the rank correlations, a plot of each pair that stands out, and the same of what they miss, with the input pairs. An `optimized` job's pass rates depend on the designs it tried, so its requirements get no pass rate plot."""
    correlations = table.correlations(include_terminated)
    if correlations.is_empty():
        return
    _add_correlation_table(records, table, correlations, look)
    note = DESIGN_VARIABLES_NOTE if optimized else ""
    _add_matrix(records, table, correlations, look, note=note)
    for source, output, pair in _standouts(
        table,
        correlations,
        min_correlation,
        max_plots,
        metrics_only=optimized,
        warn=warn,
    ):
        title = _correlation_title(
            output.name if output.kind == "metric" else f"passes {output.name}",
            source.name,
            pair,
        )
        if output.kind == "metric":
            tags = look.tags("correlation", "scatter", output.name, source.name)
            _add_scatter(
                records, tags, table, source, output, title, include_terminated, look
            )
        else:
            tags = look.tags("correlation", "pass_rate", output.name, source.name)
            _add_pass_curve(records, tags, table, source, output, title, look)
    _add_any_effects(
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
    _add_input_pairs(records, table, include_terminated, look)
    _add_rules(records, table, include_terminated, look, optimized=optimized)


def _add_rules(
    records: trendify.RecordList,
    table: JobTable,
    include_terminated: bool,
    look: _Look,
    *,
    optimized: bool,
) -> None:
    """The table `correlation/rules/table` of the rule of thumb for each metric and requirement that has one, and a plot of what each says against what was measured. An `optimized` job's passes depend on the designs it tried, so its requirements get none."""
    metrics = table.of_kind("metric")
    named = {metric.name for metric in metrics}
    # a requirement with a metric of its own passes where the metric's rule says
    requirements = [c for c in table.of_kind("requirement") if c.name not in named]
    for column in [*metrics, *([] if optimized else requirements)]:
        found = table.rule(column.key, include_terminated)
        if found is None:
            continue
        rule, numbers = found
        tags = look.tags("correlation", "rules", "table")
        _entry(records, tags, column.label, "formula", rule.equation)
        if column.kind == "metric":
            explained = f"{rule.explained:.1%}"
            _entry(records, tags, column.label, "explains (held out)", explained)
        if judged := rule.pass_rule:
            _entry(records, tags, column.label, "passes when", judged.condition)
            right = f"{judged.right} of {judged.trials}"
            _entry(records, tags, column.label, "right", right)
            _entry(records, tags, column.label, "guessing", str(judged.guessing))
        _entry(records, tags, column.label, "how it was found", rule.method_text())
        _add_rule_plot(records, table, column, rule, numbers, look)


def _add_rule_plot(
    records: trendify.RecordList,
    table: JobTable,
    column: JobColumn,
    rule: Rule,
    numbers: list[int],
    look: _Look,
) -> None:
    """What was measured against what the rule says of each trial, found without it. A pass or fail is plotted as 1 or 0 against the score, with the score that divides them."""
    tags = look.tags("correlation", "rules", column.name)
    predicted = np.array(rule.predicted)
    measured = np.array(rule.measured)
    verdict = next(
        (c for c in table.of_kind("requirement") if c.name == column.name), None
    )
    if verdict is None:
        _scatter(records, tags, predicted, measured, CYAN, "o", "trials")
    else:
        by_trial = dict(zip(table.data["trial"], table.data[verdict.key]))
        passed = np.array([bool(by_trial[number]) for number in numbers])
        _scatter(
            records, tags, predicted[passed], measured[passed], CYAN, "o", "passed"
        )
        _scatter(
            records, tags, predicted[~passed], measured[~passed], ROSE, "X", "failed"
        )
    if column.kind == "metric":
        ends = np.array(
            [min(predicted.min(), measured.min()), max(predicted.max(), measured.max())]
        )
        trendify.Trace2D(
            tags=tags,
            x=ends,
            y=ends,
            pen=trendify.Pen(
                label="formula is exact", color=INK, size=1, linestyle=":"
            ),
        ).append_to_list(records)
        for limit in _limits(column):
            for orientation in (
                trendify.LineOrientation.HORIZONTAL,
                trendify.LineOrientation.VERTICAL,
            ):
                _line(records, tags, limit, orientation, "limit", ROSE, "--")
    elif rule.pass_rule and rule.pass_rule.threshold is not None:
        _line(
            records,
            tags,
            rule.pass_rule.threshold,
            trendify.LineOrientation.VERTICAL,
            "divides them",
            ROSE,
            "--",
        )
    # the formula is in the table, since most are too long for a title
    if column.kind == "metric":
        title = f"{column.name} by its rule of thumb\nexplains {rule.explained:.1%} on held out trials"
    else:
        title = f"passes {column.name}"
    if judged := rule.pass_rule:
        condition = textwrap.fill(f"passes when {judged.condition}", RULE_TITLE_CHARS)
        title += f"\n{condition}\nright on {judged.right} of {judged.trials} trials"
    trendify.Format2D(
        tags=tags,
        title_ax=title,
        label_x=f"{column.label} by the formula"
        if column.kind == "metric"
        else "score",
        label_y=column.label if column.kind == "metric" else "passed",
        legend=trendify.Legend(),
        grid=look.grid,
        renderer=look.renderer,
    ).append_to_list(records)


def _as_names(names: str | Collection[str] | None) -> frozenset[str] | None:
    """The names to select, with a lone name taken as one name and not as its letters."""
    if names is None:
        return None
    return frozenset([names] if isinstance(names, str) else names)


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


def _entry(
    records: trendify.RecordList,
    tags: trendify.Tags,
    row: str,
    col: str,
    value: float | str | bool,
    unit: str | None = None,
) -> None:
    trendify.TableEntry(
        tags=tags, row=row, col=col, value=value, unit=unit
    ).append_to_list(records)


class _Objective(BaseModel):
    """The scores of an optimization, as Optuna's study saved them."""

    model_config = ConfigDict(frozen=True)

    scores: dict[int, float]
    """By trial number, for each trial with a finite score."""

    maximize: bool


def _read_objective(job_dir: Path, *, warn: bool) -> _Objective | None:
    """The scores in the job's study database, or `None` when there is none to read."""
    database = job_dir / STUDY_DB_FNAME
    if not database.exists():
        if warn:
            logger.warning(
                f"No {database}, so no objective plot. An optimization writes it unless it runs without storage"
            )
        return None
    try:
        import optuna

        storage = optuna.storages.RDBStorage(f"sqlite:///{database}")
        try:
            # a job resumed under another study name holds both, and the last is the latest
            name = optuna.get_all_study_names(storage)[-1]
            study = optuna.load_study(study_name=name, storage=storage)
            maximize = study.direction == optuna.study.StudyDirection.MAXIMIZE
            trials = study.get_trials(deepcopy=False)
        finally:
            storage.engine.dispose()
    except Exception as e:
        if warn:
            logger.warning(f"Could not read {database}, so no objective plot: {e}")
        return None
    scores = {
        trial.number: value
        for trial in trials
        if (value := trial.value) is not None and math.isfinite(value)
    }
    return _Objective(scores=scores, maximize=maximize)


def _optimization_records(
    job_dir: Path,
    table: JobTable,
    include_terminated: bool,
    look: _Look,
    *,
    warn: bool,
) -> trendify.RecordList:
    """The table of an optimization's trials and the plot of its objective score."""
    objective = _read_objective(job_dir, warn=warn)
    records: trendify.RecordList = []
    _add_trial_table(
        records,
        table,
        table.finished(include_terminated),
        look,
        scores=objective.scores if objective else {},
    )
    if objective and objective.scores:
        _add_objective_plot(records, objective, look)
    return records


def _add_objective_plot(
    records: trendify.RecordList, objective: _Objective, look: _Look
) -> None:
    """Each trial's score against its number, and the best score so far as a step."""
    tags = look.tags("objective")
    numbers = np.array(sorted(objective.scores), dtype=np.float64)
    scores = np.array([objective.scores[n] for n in sorted(objective.scores)])
    accumulate = (np.maximum if objective.maximize else np.minimum).accumulate
    at = int(np.argmax(scores) if objective.maximize else np.argmin(scores))
    _scatter(records, tags, numbers, scores, CYAN, "o", "trials")
    trendify.Trace2D(
        tags=tags,
        x=numbers,
        y=accumulate(scores),
        interp=trendify.InterpMode.HV,
        pen=trendify.Pen(label="best so far", color=INK, size=1.5, zorder=4),
    ).append_to_list(records)
    goal = "maximized" if objective.maximize else "minimized"
    trendify.Format2D(
        tags=tags,
        title_ax=f"objective score, {goal}\nbest {scores[at]:.6g} at trial {int(numbers[at])}",
        label_x="Trial",
        label_y=SCORE_LABEL,
        legend=trendify.Legend(),
        grid=look.grid,
        renderer=look.renderer,
    ).append_to_list(records)


def _add_trial_table(
    records: trendify.RecordList,
    table: JobTable,
    rows: pl.DataFrame,
    look: _Look,
    *,
    scores: Mapping[int, float] | None = None,
    name: str = "trials",
) -> None:
    """The table `tables/<name>` of the inputs and metrics of each trial of `rows`, and its objective score when `scores` has one. Trendify writes it as a CSV with a row for each trial and another of the minimum, mean, maximum and 3 sigma of each column."""
    tags = look.tags("tables", name)
    columns = [*table.of_kind("input"), *table.of_kind("metric")]
    for row in rows.iter_rows(named=True):
        if scores and (score := scores.get(row["trial"])) is not None:
            _entry(records, tags, str(row["trial"]), SCORE_LABEL, score)
        for column in columns:
            if (value := row[column.key]) is not None:
                _entry(
                    records,
                    tags,
                    str(row["trial"]),
                    column.label,
                    value,
                    column.unit,
                )


def _add_pass_rate_table(
    records: trendify.RecordList,
    rates: dict[str, dict[str, Any]],
    coverage: float,
    confidence: float,
    left_out: int,
    look: _Look,
) -> None:
    """The table `tables/pass_rates` of how often each requirement passed, and whether it is met: passes as often as `coverage` asks."""
    tags = look.tags("tables", "pass_rates")
    for name, rate in rates.items():
        to_meet = "falls short" if rate["verdict"] == "missed" else ""
        if rate["more"] is not None:
            to_meet = further_trials_text(rate["more"], rate["more_failures"])
        needed = rate["of_trials"] - rate["allowed"]
        values: list[tuple[str, float | str]] = [
            ("passed", float(rate["passed"])),
            ("trials", float(rate["trials"])),
            ("passes needed", f"{needed} of {rate['of_trials']}"),
            ("failures allowed", float(rate["allowed"])),
            ("pass rate", round(rate["pass_rate"], 4)),
            (
                f"at least ({_share(confidence)} confidence)",
                rounded_down(rate["lower_bound"]),
            ),
            (
                f"verdict at {_share(coverage)}",
                "met" if rate["verdict"] == "met" else "not met",
            ),
            ("to meet it", to_meet),
        ]
        if left_out:
            values.append(("errored, left out", float(left_out)))
        for col, value in values:
            _entry(records, tags, name, col, value)


def _add_correlation_table(
    records: trendify.RecordList,
    table: JobTable,
    correlations: pl.DataFrame,
    look: _Look,
) -> None:
    tags = look.tags("correlation", "table")
    labels = {column.key: column.label for column in table.columns}
    for pair in correlations.iter_rows(named=True):
        _entry(
            records,
            tags,
            labels[pair["input"]],
            labels[pair["output"]],
            round(pair["r"], 4),
        )


def _blend(color: str, depth: float) -> str:
    """The fill of a cell: gray at a depth of 0 and `color` at 1."""
    start = np.array(to_rgb(NEUTRAL))
    end = np.array(to_rgb(color))
    red, green, blue = np.rint(255 * (start + (end - start) * min(depth, 1.0)))
    return f"#{int(red):02x}{int(green):02x}{int(blue):02x}"


def _wrap_name(text: str, width: int) -> str:
    """`text` wrapped to `width`, breaking a long name after its underscores before breaking it anywhere else."""
    return textwrap.fill(text.replace("_", "_ "), width).replace("_ ", "_")


def _text(
    records: trendify.RecordList,
    tags: trendify.Tags,
    x: float,
    y: float,
    text: str,
    *,
    ha: Literal["left", "center", "right"] = "center",
    va: Literal["bottom", "center", "top"] = "bottom",
    offset: tuple[float, float] = (0, 0),
    color: str = INK,
    font_size: float = 9,
) -> None:
    trendify.Annotation2D(
        tags=tags,
        x=x,
        y=y,
        text=text,
        ha=ha,
        va=va,
        offset=offset,
        color=color,
        font_size=font_size,
    ).append_to_list(records)


def _add_matrix(
    records: trendify.RecordList,
    table: JobTable,
    correlations: pl.DataFrame,
    look: _Look,
    *,
    note: str = "",
) -> None:
    """A cell for each input and output, colored and numbered with their rank correlation. The inputs with the strongest are at the top, and `note` follows the footnote."""
    cells: dict[tuple[str, str], _Cell] = {}
    for pair in correlations.iter_rows(named=True):
        stands_out = abs(pair["r"]) >= pair["noise_floor"]
        color = CYAN if pair["r"] >= 0 else ROSE
        cells[pair["input"], pair["output"]] = _Cell(
            size=abs(pair["r"]),
            text=f"{pair['r']:+.2f}",
            fill=_blend(color, abs(pair["r"])) if stands_out else NEUTRAL,
            stands_out=stands_out,
        )
    trials = correlations["trials"].max()
    _add_grid(
        records,
        table,
        cells,
        look.tags("correlation", "matrix"),
        look,
        title="Rank correlation",
        footnote=f"Cyan: rises with the input. Rose: falls. Gray: no stronger than chance. Up to {trials} trials. {note}",
    )


def _add_grid(
    records: trendify.RecordList,
    table: JobTable,
    cells: Mapping[tuple[str, str], _Cell],
    tags: trendify.Tags,
    look: _Look,
    *,
    title: str,
    footnote: str,
) -> None:
    """A matrix of `cells`, by input and output key. The inputs with the strongest are at the top."""
    outputs = [
        column
        for column in [*table.of_kind("metric"), *table.of_kind("requirement")]
        if any(output == column.key for _, output in cells)
    ]
    strongest: dict[str, float] = {}
    for (source, _), cell in cells.items():
        strongest[source] = max(strongest.get(source, 0.0), cell.size)
    sources = sorted(
        (c for c in table.of_kind("input") if c.key in strongest),
        key=lambda c: -strongest[c.key],
    )
    rows, cols = len(sources), len(outputs)
    headers = [_wrap_name(c.label, HEADER_CHARACTERS) for c in outputs]
    footnote = textwrap.fill(
        footnote.strip(), max(30, int(cols * CELL_WIDTH / CHARACTER_WIDTH))
    )

    # the room around the cells, in inches
    left = CHARACTER_WIDTH * max(len(c.label) for c in sources) + 0.25
    header = HEADER_LINE * max(h.count("\n") + 1 for h in headers)
    top = header + 0.4
    bottom = HEADER_LINE * (footnote.count("\n") + 1) + 0.12
    # one or two columns still need the width of the title and footnote
    span = max(cols, 3)

    for i, source in enumerate(sources):
        y = rows - 1 - i
        _text(
            records,
            tags,
            0,
            y + 0.5,
            source.label,
            ha="right",
            va="center",
            offset=(-6, 0),
        )
        for j, output in enumerate(outputs):
            cell = cells.get((source.key, output.key))
            fill = NEUTRAL if cell is None else cell.fill
            trendify.Shape2D(
                tags=tags,
                shape=trendify.Rectangle(
                    x0=j + 0.015, x1=j + 0.985, y0=y + 0.03, y1=y + 0.97
                ),
                pen=trendify.Pen(color=fill, size=0),
                fill=trendify.FillStyle(color=fill),
            ).append_to_list(records)
            _text(
                records,
                tags,
                j + 0.5,
                y + 0.5,
                "-" if cell is None else cell.text,
                va="center",
                # dark text reads on every color at any strength
                color=INK if cell is not None and cell.stands_out else MUTED,
            )
    for j, text in enumerate(headers):
        _text(records, tags, j + 0.5, rows, text, offset=(0, 4))
    _text(
        records,
        tags,
        cols / 2,
        rows + header / CELL_HEIGHT,
        title,
        offset=(0, 10),
        font_size=11,
    )
    _text(
        records,
        tags,
        cols / 2,
        0,
        footnote,
        va="top",
        offset=(0, -6),
        color=MUTED,
        font_size=8,
    )
    trendify.Format2D(
        tags=tags,
        lim_x=(-left / CELL_WIDTH, span),
        lim_y=(-bottom / CELL_HEIGHT, rows + top / CELL_HEIGHT),
        legend=None,
        grid=trendify.Grid(),
        # every label is an annotation, so the axes and their numbers are drawn in the background's color
        text_color=SURFACE,
        axis_color=SURFACE,
        background_color=SURFACE,
        figure_width=left + CELL_WIDTH * span + 0.2,
        figure_height=top + CELL_HEIGHT * rows + bottom,
        renderer=look.renderer,
    ).append_to_list(records)


def _line(
    records: trendify.RecordList,
    tags: trendify.Tags,
    value: float,
    orientation: trendify.LineOrientation,
    label: str,
    color: str,
    linestyle: str,
) -> None:
    trendify.AxLine(
        tags=tags,
        value=value,
        orientation=orientation,
        pen=trendify.Pen(
            label=label, color=color, size=1.5, linestyle=linestyle, zorder=5
        ),
    ).append_to_list(records)


def _limits(column: JobColumn) -> list[float]:
    return [limit for limit in (column.lower, column.upper) if limit is not None]


def _share(coverage: float) -> str:
    """A share of trials as a percentage, such as `99.73%`."""
    return f"{coverage * 100:g}%"


def _add_bounds_table(
    records: trendify.RecordList, table: JobTable, bounds: dict[str, Any], look: _Look
) -> None:
    """The table `tables/percentile_bounds` of what a share of all possible trials stays under and over for each metric."""
    tags = look.tags("tables", "percentile_bounds")
    for metric in table.of_kind("metric"):
        bound = bounds[metric.name]
        sure = f"{_share(bound['confidence'])} confidence"
        written = {
            side: f"needs {bound['needed']} trials"
            if bound[side] is None
            else f"{bound[side]:.6g}"
            for side in ("under", "over")
        }
        for col, value in (
            ("share of trials", _share(bound["coverage"])),
            (f"stays under ({sure})", written["under"]),
            (f"stays over ({sure})", written["over"]),
            ("trials", str(bound["trials"])),
            ("left out", str(bound["left_out"])),
        ):
            _entry(records, tags, metric.label, col, value)


def _add_histogram(
    records: trendify.RecordList,
    table: JobTable,
    metric: JobColumn,
    rates: dict[str, dict[str, Any]],
    bound: dict[str, Any],
    include_terminated: bool,
    look: _Look,
) -> None:
    values = table.sampled(include_terminated)[metric.key].drop_nulls()
    values = values.filter(values.is_finite())
    if values.is_empty():
        return
    tags = look.tags("histograms", metric.name)
    # every entry's style has to be equal, or they are binned as separate histograms
    style = trendify.HistogramStyle(
        label="trials", bins=rice_bins(len(values)), color=CYAN
    )
    for value in values:
        trendify.HistogramEntry(
            tags=tags, value=float(value), style=style
        ).append_to_list(records)
    for limit in _limits(metric):
        _line(
            records,
            tags,
            limit,
            trendify.LineOrientation.VERTICAL,
            "limit",
            ROSE,
            "--",
        )
    nominal = table.data.filter(pl.col("trial") == NOMINAL_TRIAL_NUM)[metric.key]
    if len(nominal) and (value := nominal[0]) is not None:
        _line(
            records,
            tags,
            float(value),
            trendify.LineOrientation.VERTICAL,
            "nominal",
            INK,
            ":",
        )
    title = metric.name
    if rate := rates.get(metric.name):
        title += f"\npassed {rate['passed']} of {rate['trials']} trials, at least {_share(rounded_down(rate['lower_bound']))} at {_share(bound['confidence'])} confidence"
    if bound["under"] is not None:
        share = _share(bound["coverage"])
        for side in ("under", "over"):
            _line(
                records,
                tags,
                bound[side],
                trendify.LineOrientation.VERTICAL,
                f"{share} stay {side}",
                INK,
                "-",
            )
        title += f"\n{share} of trials stay under {bound['under']:.6g}, and {share} over {bound['over']:.6g}\nat {_share(bound['confidence'])} confidence"
    if metric.limits_vary:
        title += "\nlimits differ between trials, so none are drawn"
    trendify.Format2D(
        tags=tags,
        title_ax=title,
        label_x=metric.label,
        label_y="Trials",
        grid=look.grid,
        renderer=look.renderer,
    ).append_to_list(records)


def _standouts(
    table: JobTable,
    correlations: pl.DataFrame,
    min_correlation: float | None,
    max_plots: int,
    *,
    metrics_only: bool = False,
    warn: bool,
) -> list[tuple[JobColumn, JobColumn, dict[str, Any]]]:
    """The pairs that get a plot of their own, strongest first, leaving out the requirements' with `metrics_only`."""
    columns = {column.key: column for column in table.columns}
    strong = sorted(
        (
            pair
            for pair in correlations.iter_rows(named=True)
            if abs(pair["r"])
            >= (pair["noise_floor"] if min_correlation is None else min_correlation)
        ),
        key=lambda pair: -abs(pair["r"]),
    )
    # a metric's plot shows which trials passed, so its requirement needs no plot against the same input
    measured = {
        (pair["input"], columns[pair["output"]].name)
        for pair in strong
        if columns[pair["output"]].kind == "metric"
    }
    chosen = [
        (columns[pair["input"]], columns[pair["output"]], pair)
        for pair in strong
        if columns[pair["output"]].kind == "metric"
        or (
            not metrics_only
            and (pair["input"], columns[pair["output"]].name) not in measured
        )
    ]
    if warn and len(chosen) > max_plots:
        logger.warning(
            f"{len(chosen)} pairs of inputs and outputs stand out, and only the strongest {max_plots} are plotted. Raise `max_plots` for more"
        )
    return chosen[:max_plots]


def _correlation_title(output: str, source: str, pair: dict[str, Any]) -> str:
    return f"{output} against {source}\nrank correlation {pair['r']:+.2f} over {pair['trials']} trials"


def _scatter(
    records: trendify.RecordList,
    tags: trendify.Tags,
    x: NDArray[np.float64],
    y: NDArray[np.float64],
    color: str,
    symbol: str,
    label: str | None,
    *,
    size: float = 20,
    zorder: float = 3,
) -> None:
    if x.size == 0:
        return
    trendify.Scatter2D(
        tags=tags,
        x=x,
        y=y,
        marker=trendify.Marker(
            label=label, color=color, symbol=symbol, size=size, zorder=zorder
        ),
    ).append_to_list(records)


def _add_scatter(
    records: trendify.RecordList,
    tags: trendify.Tags,
    table: JobTable,
    source: JobColumn,
    metric: JobColumn,
    title: str,
    include_terminated: bool,
    look: _Look,
) -> None:
    """A metric against an input, with the trials that failed the metric's limits marked, and the nominal trial as a star."""
    plottable = (pl.col(source.key).is_finite(), pl.col(metric.key).is_finite())
    rows = table.sampled(include_terminated).filter(*plottable)
    nominal = table.nominal(include_terminated).filter(*plottable)
    x = rows[source.key].to_numpy()
    y = rows[metric.key].to_numpy()
    verdict = next(
        (c for c in table.of_kind("requirement") if c.name == metric.name), None
    )
    if verdict is None:
        _scatter(records, tags, x, y, CYAN, "o", None)
    else:
        passed = rows[verdict.key].fill_null(False).to_numpy().astype(bool)
        _scatter(records, tags, x[passed], y[passed], CYAN, "o", "passed")
        _scatter(records, tags, x[~passed], y[~passed], ROSE, "X", "failed")
    _scatter(
        records,
        tags,
        nominal[source.key].to_numpy(),
        nominal[metric.key].to_numpy(),
        INK,
        "*",
        "nominal",
        size=110,
        zorder=4,
    )
    for limit in _limits(metric):
        _line(
            records,
            tags,
            limit,
            trendify.LineOrientation.HORIZONTAL,
            "limit",
            ROSE,
            "--",
        )
    legend = verdict is not None or _limits(metric) or not nominal.is_empty()
    trendify.Format2D(
        tags=tags,
        title_ax=title,
        label_x=source.label,
        label_y=metric.label,
        legend=trendify.Legend() if legend else None,
        grid=look.grid,
        renderer=look.renderer,
    ).append_to_list(records)


def _add_pass_curve(
    records: trendify.RecordList,
    tags: trendify.Tags,
    table: JobTable,
    source: JobColumn,
    requirement: JobColumn,
    title: str,
    look: _Look,
) -> None:
    """The fraction of trials that passed a requirement, over groups of an input."""
    rows = table.sampled(include_terminated=True).filter(
        pl.col(source.key).is_finite(), pl.col(requirement.key).is_not_null()
    )
    x = rows[source.key].to_numpy()
    passed = rows[requirement.key].to_numpy().astype(float)
    values = np.unique(x)
    if values.size <= MAX_GROUPS:
        groups = [np.flatnonzero(x == value) for value in values]
    else:
        # groups of equal count, so no point rests on a handful of trials in a tail
        count = min(MAX_GROUPS, max(2, x.size // 10))
        groups = np.array_split(np.argsort(x, kind="stable"), count)
    middles = np.array([np.median(x[group]) for group in groups])
    fractions = np.array([passed[group].mean() for group in groups])
    trendify.Trace2D(
        tags=tags,
        x=middles,
        y=fractions,
        pen=trendify.Pen(color=CYAN, size=2),
    ).append_to_list(records)
    _scatter(records, tags, middles, fractions, CYAN, "o", None)
    trendify.Format2D(
        tags=tags,
        title_ax=title,
        label_x=source.label,
        label_y="Fraction passed",
        lim_y=(-0.05, 1.05),
        legend=None,
        grid=look.grid,
        renderer=look.renderer,
    ).append_to_list(records)


def _add_any_effects(
    records: trendify.RecordList,
    table: JobTable,
    correlations: pl.DataFrame,
    include_terminated: bool,
    max_plots: int,
    look: _Look,
    *,
    optimized: bool,
    note: str,
    warn: bool,
) -> None:
    """The matrix and table of any effect, and a plot of each pair with a clear effect that its rank correlation does not stand out for."""
    effects = table.any_effects(include_terminated)
    if effects.is_empty():
        return
    columns = {column.key: column for column in table.columns}
    cells: dict[tuple[str, str], _Cell] = {}
    for effect in effects.iter_rows(named=True):
        _entry(
            records,
            look.tags("correlation", "any_effect", "table"),
            columns[effect["input"]].label,
            columns[effect["output"]].label,
            round(effect["strength"], 4),
        )
        stands_out = effect["p_value"] < 1 - CONFIDENCE
        # the strength grows like a squared correlation, so its root colors it on the same footing
        fill = _blend(VIOLET, math.sqrt(effect["strength"])) if stands_out else NEUTRAL
        cells[effect["input"], effect["output"]] = _Cell(
            size=effect["strength"],
            text=f"{effect['strength']:.2f}",
            fill=fill,
            stands_out=stands_out,
        )
    _add_grid(
        records,
        table,
        cells,
        look.tags("correlation", "any_effect", "matrix"),
        look,
        title="Any effect (HSIC)",
        footnote=f"From 0 to 1: how much the output depends on the input in any way. Gray: no more than chance. Up to {effects['trials'].max()} trials. {note}",
    )

    ranked = {
        (pair["input"], pair["output"]): pair
        for pair in correlations.iter_rows(named=True)
    }
    missed = [
        effect
        for effect in effects.sort("strength", descending=True).iter_rows(named=True)
        if effect["p_value"] < CLEAR_P_VALUE
        and (pair := ranked.get((effect["input"], effect["output"]))) is not None
        and abs(pair["r"]) < pair["noise_floor"]
    ]
    # a metric's plot shows which trials passed, so its requirement needs no plot against the same input
    measured = {
        (effect["input"], columns[effect["output"]].name)
        for effect in missed
        if columns[effect["output"]].kind == "metric"
    }
    chosen = [
        effect
        for effect in missed
        if columns[effect["output"]].kind == "metric"
        or (
            not optimized
            and (effect["input"], columns[effect["output"]].name) not in measured
        )
    ]
    if warn and len(chosen) > max_plots:
        logger.warning(
            f"{len(chosen)} inputs have an effect a rank correlation misses, and only the strongest {max_plots} are plotted. Raise `max_plots` for more"
        )
    for effect in chosen[:max_plots]:
        source, output = columns[effect["input"]], columns[effect["output"]]
        shown = output.name if output.kind == "metric" else f"passes {output.name}"
        title = f"{shown} against {source.name}\nany effect {effect['strength']:.2f} (HSIC) over {effect['trials']} trials, which a rank correlation misses"
        kind = "scatter" if output.kind == "metric" else "pass_rate"
        tags = look.tags("correlation", "any_effect", kind, output.name, source.name)
        if output.kind == "metric":
            _add_scatter(
                records, tags, table, source, output, title, include_terminated, look
            )
        else:
            _add_pass_curve(records, tags, table, source, output, title, look)


def _add_input_pairs(
    records: trendify.RecordList, table: JobTable, include_terminated: bool, look: _Look
) -> None:
    """For each metric, a table of the pairs of inputs that explain most of it, and a map of the leading one when the two explain clearly more together than either does alone."""
    if len(table.numeric_inputs()) < 2:
        return
    columns = {column.key: column for column in table.columns}
    for metric in table.of_kind("metric"):
        pairs = table.input_pairs(metric.key, include_terminated)
        if pairs.is_empty():
            continue
        tags = look.tags("correlation", "pairs", metric.name, "table")
        for pair in pairs.head(PAIRS_LISTED).iter_rows(named=True):
            row = f"{columns[pair['first']].label} and {columns[pair['second']].label}"
            _entry(records, tags, row, "explained together", round(pair["together"], 4))
            _entry(records, tags, row, "best alone", round(pair["alone"], 4))
        leading = pairs.row(0, named=True)
        if (
            leading["together"] >= MAPPED_SHARE
            and leading["together"] - leading["alone"] >= PAIRING_ADDS
        ):
            _add_trade_off(
                records,
                table,
                columns[leading["first"]],
                columns[leading["second"]],
                metric,
                leading,
                include_terminated,
                look,
            )


def _add_trade_off(
    records: trendify.RecordList,
    table: JobTable,
    first: JobColumn,
    second: JobColumn,
    metric: JobColumn,
    pair: dict[str, Any],
    include_terminated: bool,
    look: _Look,
) -> None:
    """The trials over two inputs, with the lines where a surface fitted to them is at the metric's limits, or through its middle without any. Passes and failures are told apart, or else thirds of the metric."""
    plottable = [pl.col(c.key).is_finite() for c in (first, second, metric)]
    rows = table.sampled(include_terminated).filter(plottable)
    nominal = table.nominal(include_terminated).filter(plottable)
    x = rows[first.key].to_numpy()
    y = rows[second.key].to_numpy()
    z = rows[metric.key].to_numpy()
    surface = fit_surface(
        x, y, z, trade_off_levels(metric.lower, metric.upper, z.tolist())
    )
    if surface is None:
        return
    tags = look.tags("correlation", "pairs", metric.name, "trade_off")
    verdict = next(
        (c for c in table.of_kind("requirement") if c.name == metric.name), None
    )
    if verdict is None:
        low, high = (float(v) for v in np.quantile(z, (1 / 3, 2 / 3)))
        third = np.searchsorted([low, high], z, side="right")
        labels = (f"under {low:.4g}", f"{low:.4g} to {high:.4g}", f"over {high:.4g}")
        for number, (color, label) in enumerate(zip(THIRDS, labels)):
            _scatter(
                records, tags, x[third == number], y[third == number], color, "o", label
            )
    else:
        passed = rows[verdict.key].fill_null(False).to_numpy().astype(bool)
        _scatter(records, tags, x[passed], y[passed], CYAN, "o", "passed")
        _scatter(records, tags, x[~passed], y[~passed], ROSE, "X", "failed")
    _scatter(
        records,
        tags,
        nominal[first.key].to_numpy(),
        nominal[second.key].to_numpy(),
        INK,
        "*",
        "nominal",
        size=110,
        zorder=4,
    )
    guides_named = False
    for line in surface.contours:
        guide = line.level == "guide"
        for number, (across, up) in enumerate(zip(line.x, line.y)):
            # the guides look alike, so the legend names them once and each carries its value
            label = None
            if guide and not guides_named:
                label, guides_named = "values of the surface", True
            elif not guide and number == 0:
                label = f"{line.level} {line.value:.4g}"
            trendify.Trace2D(
                tags=tags,
                x=np.array(across),
                y=np.array(up),
                pen=trendify.Pen(
                    label=label,
                    color=INK if guide else ROSE,
                    size=1.5,
                    linestyle=":" if guide else "--",
                    zorder=5,
                ),
            ).append_to_list(records)
        if guide and line.x:
            longest = max(range(len(line.x)), key=lambda i: len(line.x[i]))
            # near an end, clear of the nominal trial in the middle
            at = len(line.x[longest]) * 9 // 10
            _text(
                records,
                tags,
                line.x[longest][at],
                line.y[longest][at],
                f"{line.value:.4g}",
                va="bottom",
                offset=(0, 3),
                font_size=11,
            )
    trendify.Format2D(
        tags=tags,
        title_ax=f"{metric.name} over {first.name} and {second.name}\ntogether they explain {pair['together']:.0%} of it, the better one alone {pair['alone']:.0%}",
        label_x=first.label,
        label_y=second.label,
        legend=trendify.Legend(),
        grid=look.grid,
        renderer=look.renderer,
    ).append_to_list(records)
