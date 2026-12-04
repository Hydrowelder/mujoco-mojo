"""
A `trendify` record generator for what a Monte Carlo measured: tables of every trial and of the pass rates, a matrix of the rank correlation of each input with each metric and requirement, a histogram of each metric, and a plot of each pair that stands out from chance.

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
from mujoco_mojo.utils.defaults import STUDY_DB_FNAME
from mujoco_mojo.utils.input_histograms import (
    as_tag_prefixes,
    is_first_trial,
    read_job_status,
    rice_bins,
)
from mujoco_mojo.utils.job_table import (
    CONFIDENCE,
    DESIGN_VARIABLES_NOTE,
    JobColumn,
    JobTable,
    read_job_table,
)
from mujoco_mojo.utils.log import get_logger
from mujoco_mojo.utils.statusing import JobType

__all__ = ["generate_records"]

logger = get_logger(__name__)

# cyan and rose stay apart for readers who cannot tell red from green, and the marker shapes differ too. the Dojo draws its correlations in the same two
CYAN = trendify.Color.CYAN_500
ROSE = trendify.Color.ROSE_500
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

SCORE_LABEL = "objective score"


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
    renderer: trendify.Rastered | trendify.Vector | None = None,
    grid: trendify.Grid | None = None,
    tag_prefix: trendify.Tag | trendify.Tags = "outputs",
    warn: bool = True,
) -> trendify.RecordList:
    """
    Returns the statistics of a whole job from its first trial, and nothing from any other.

    The nominal trial and errored trials are left out of the statistics, and a Monte Carlo without metrics or requirements gives nothing. The nominal trial is still marked on each scatter plot, and a Monte Carlo lists it by itself in `tables/nominal`.

    An optimizer chooses its design variables, so an optimization gets no pass rates or histograms. It gets a table of its trials, the nominal one included, a plot of its objective score against trial number, read from the `study.db` Optuna saves in the workdir, and the correlations of the inputs it drew from distributions, with a plot of each metric pair that stands out.

    Args:
        trial_dir: A trial's folder, `<workdir>/trials/<trial>`.
        inputs: Names of the inputs to correlate. `None` takes every input, unless `categories` is given.
        categories: Categories of the inputs to correlate. An input is taken if it is in `inputs` or in one of these.
        outputs: Names of the metrics and requirements to report. `None` takes all of them.
        min_correlation: The size a rank correlation has to reach for its pair to get a plot of its own. `None` is the size that stands out from chance for the number of trials.
        max_plots: The most pair plots to draw, taken strongest first.
        include_terminated: Also use the metrics of trials a requirement terminated, which were measured over a shorter run.
        renderer: `trendify.Rastered()` for an image, the default, or `trendify.Vector()` for an SVG.
        grid: The grid of the plots with axes. `None` is trendify's MATLAB theme, and `trendify.Grid()` has none.
        tag_prefix: What each tag starts with, which sets the folder. A tuple nests folders, and a list writes every record under each prefix.
        warn: Whether to log a warning for anything that looks wrong.

    Returns:
        The records, tagged `(*tag_prefix, ...)`: everything about correlations under `correlation`, an optimization's score plot as `objective`, and the rest under `histograms` and `tables`.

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
    rates = {
        row["requirement"]: row for row in table.pass_rates().iter_rows(named=True)
    }
    _add_trial_table(records, table, table.sampled(include_terminated), look)
    # by itself, so the spread under the other table stays one of random draws
    _add_trial_table(
        records, table, table.nominal(include_terminated), look, name="nominal"
    )
    _add_pass_rate_table(records, rates, look)
    for metric in table.of_kind("metric"):
        _add_histogram(records, table, metric, rates, include_terminated, look)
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
    """The table and matrix of the rank correlations, and a plot of each pair that stands out. An `optimized` job's pass rates depend on the designs it tried, so its requirements get no pass rate plot."""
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
        if output.kind == "metric":
            _add_scatter(records, table, source, output, pair, include_terminated, look)
        else:
            _add_pass_curve(records, table, source, output, pair, look)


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
    records: trendify.RecordList, rates: dict[str, dict[str, Any]], look: _Look
) -> None:
    tags = look.tags("tables", "pass_rates")
    for name, rate in rates.items():
        for col, value in (
            ("passed", rate["passed"]),
            ("trials", rate["trials"]),
            ("pass rate", round(rate["pass_rate"], 4)),
            (f"at least ({CONFIDENCE:.0%} confidence)", round(rate["lower_bound"], 4)),
        ):
            _entry(records, tags, name, col, float(value))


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


def _blend(r: float) -> str:
    """The fill of a cell: gray at no correlation, toward cyan where the output rises with the input and rose where it falls."""
    start = np.array(to_rgb(NEUTRAL))
    end = np.array(to_rgb(CYAN if r >= 0 else ROSE))
    red, green, blue = np.rint(255 * (start + (end - start) * min(abs(r), 1.0)))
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
    tags = look.tags("correlation", "matrix")
    pairs = {
        (pair["input"], pair["output"]): pair
        for pair in correlations.iter_rows(named=True)
    }
    outputs = [
        column
        for column in [*table.of_kind("metric"), *table.of_kind("requirement")]
        if any(output == column.key for _, output in pairs)
    ]
    strongest: dict[str, float] = {}
    for (source, _), pair in pairs.items():
        strongest[source] = max(strongest.get(source, 0.0), abs(pair["r"]))
    sources = sorted(
        (c for c in table.of_kind("input") if c.key in strongest),
        key=lambda c: -strongest[c.key],
    )
    rows, cols = len(sources), len(outputs)
    headers = [_wrap_name(c.label, HEADER_CHARACTERS) for c in outputs]
    trials = max(pair["trials"] for pair in pairs.values())
    footnote = textwrap.fill(
        f"Cyan: rises with the input. Rose: falls. Gray: no stronger than chance. Up to {trials} trials. {note}".strip(),
        max(30, int(cols * CELL_WIDTH / CHARACTER_WIDTH)),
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
            pair = pairs.get((source.key, output.key))
            stands_out = pair is not None and abs(pair["r"]) >= pair["noise_floor"]
            fill = _blend(pair["r"]) if pair is not None and stands_out else NEUTRAL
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
                "-" if pair is None else f"{pair['r']:+.2f}",
                va="center",
                # dark text reads on both colors at any strength
                color=INK if stands_out else MUTED,
            )
    for j, text in enumerate(headers):
        _text(records, tags, j + 0.5, rows, text, offset=(0, 4))
    _text(
        records,
        tags,
        cols / 2,
        rows + header / CELL_HEIGHT,
        "Rank correlation",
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


def _add_histogram(
    records: trendify.RecordList,
    table: JobTable,
    metric: JobColumn,
    rates: dict[str, dict[str, Any]],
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
        title += f"\npassed {rate['passed']} of {rate['trials']} trials, at least {rate['lower_bound']:.1%} at {CONFIDENCE:.0%} confidence"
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
    table: JobTable,
    source: JobColumn,
    metric: JobColumn,
    pair: dict[str, Any],
    include_terminated: bool,
    look: _Look,
) -> None:
    """A metric against an input, with the trials that failed the metric's limits marked, and the nominal trial as a star."""
    tags = look.tags("correlation", "scatter", metric.name, source.name)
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
        title_ax=_correlation_title(metric.name, source.name, pair),
        label_x=source.label,
        label_y=metric.label,
        legend=trendify.Legend() if legend else None,
        grid=look.grid,
        renderer=look.renderer,
    ).append_to_list(records)


def _add_pass_curve(
    records: trendify.RecordList,
    table: JobTable,
    source: JobColumn,
    requirement: JobColumn,
    pair: dict[str, Any],
    look: _Look,
) -> None:
    """The fraction of trials that passed a requirement, over groups of an input."""
    tags = look.tags("correlation", "pass_rate", requirement.name, source.name)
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
        title_ax=_correlation_title(f"passes {requirement.name}", source.name, pair),
        label_x=source.label,
        label_y="Fraction passed",
        lim_y=(-0.05, 1.05),
        legend=None,
        grid=look.grid,
        renderer=look.renderer,
    ).append_to_list(records)
