# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""The plots of what the trials measured: a histogram of each metric, the pairs of inputs and outputs that stand out, and the pairs of inputs that explain a metric."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import polars as pl
import trendify

from mujoco_mojo.stochas import NOMINAL_TRIAL_NUM
from mujoco_mojo.utils.curve_fits import fit_surface
from mujoco_mojo.utils.dependence import CLEAR_P_VALUE
from mujoco_mojo.utils.job_table import (
    CONFIDENCE,
    PAIRING_ADDS,
    JobColumn,
    JobTable,
    rounded_down,
    trade_off_levels,
)
from mujoco_mojo.utils.log import get_logger
from mujoco_mojo.utils.post_processing.common import (
    DRAWN,
    IDEAL,
    INK,
    LIMIT,
    NOMINAL,
    rice_bins,
)
from mujoco_mojo.utils.post_processing.output_statistics._drawing import (
    Look,
    add_entry,
    add_line,
    add_points,
    add_text,
    as_percent,
    limits_of,
)
from mujoco_mojo.utils.post_processing.output_statistics._matrices import (
    NEUTRAL,
    Cell,
    add_grid,
    blend,
)

logger = get_logger(__name__)

# the low, middle and high thirds of a metric are in order, so they are one hue from light to dark
THIRDS = (trendify.Color.CYAN_500, trendify.Color.CYAN_700, trendify.Color.CYAN_900)

# the deepest a cell of the any effect matrix gets, past which its dark text would be hard to read on violet
ANY_EFFECT_DEPTH = 0.75

# a pass rate is plotted against at most this many groups of an input
MAX_GROUPS = 8

# the pairs of inputs listed for each metric, and the least the leading one explains to get a map
PAIRS_LISTED = 5
MAPPED_SHARE = 0.5


def add_metric_histogram(
    records: trendify.RecordList,
    table: JobTable,
    metric: JobColumn,
    rates: dict[str, dict[str, Any]],
    bound: dict[str, Any],
    include_terminated: bool,
    look: Look,
) -> None:
    """The histogram `metrics/<metric>` of what the trials measured, with the limits, the nominal run and the bounds."""
    values = table.sampled(include_terminated)[metric.key].drop_nulls()
    values = values.filter(values.is_finite())
    if values.is_empty():
        return
    tags = look.tags("metrics", metric.name)
    # every entry's style has to be equal, or they are binned as separate histograms
    style = trendify.HistogramStyle(
        label="trials", bins=rice_bins(len(values)), color=DRAWN
    )
    for value in values:
        trendify.HistogramEntry(
            tags=tags, value=float(value), style=style
        ).append_to_list(records)
    for limit in limits_of(metric):
        add_line(
            records,
            tags,
            limit,
            trendify.LineOrientation.VERTICAL,
            "limit",
            LIMIT,
            "--",
        )
    nominal = table.data.filter(pl.col("trial") == NOMINAL_TRIAL_NUM)[metric.key]
    if len(nominal) and (value := nominal[0]) is not None:
        add_line(
            records,
            tags,
            float(value),
            trendify.LineOrientation.VERTICAL,
            "nominal",
            NOMINAL,
            "--",
            size=2,
        )
    title = metric.name
    if rate := rates.get(metric.name):
        title += f"\npassed {rate['passed']} of {rate['trials']} trials, at least {as_percent(rounded_down(rate['lower_bound']))} at {as_percent(bound['confidence'])} confidence"
    if bound["under"] is not None:
        share = as_percent(bound["coverage"])
        for side in ("under", "over"):
            add_line(
                records,
                tags,
                bound[side],
                trendify.LineOrientation.VERTICAL,
                f"{share} stay {side}",
                IDEAL,
                "-",
            )
        title += f"\n{share} of trials stay under {bound['under']:.6g}, and {share} over {bound['over']:.6g}\nat {as_percent(bound['confidence'])} confidence"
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


def add_standout_plots(
    records: trendify.RecordList,
    table: JobTable,
    correlations: pl.DataFrame,
    include_terminated: bool,
    min_correlation: float | None,
    max_plots: int,
    look: Look,
    *,
    optimized: bool,
    warn: bool,
) -> None:
    """A plot of each pair of an input and an output whose rank correlation stands out. An `optimized` job's pass rates depend on the designs it tried, so its requirements get no pass rate plot."""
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
            _add_scatter_plot(
                records, tags, table, source, output, title, include_terminated, look
            )
        else:
            tags = look.tags("correlation", "pass_rate", output.name, source.name)
            _add_pass_curve(records, tags, table, source, output, title, look)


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


def _add_scatter_plot(
    records: trendify.RecordList,
    tags: trendify.Tags,
    table: JobTable,
    source: JobColumn,
    metric: JobColumn,
    title: str,
    include_terminated: bool,
    look: Look,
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
        add_points(records, tags, x, y, DRAWN, "o", None)
    else:
        passed = rows[verdict.key].fill_null(False).to_numpy().astype(bool)
        add_points(records, tags, x[passed], y[passed], DRAWN, "o", "passed")
        add_points(records, tags, x[~passed], y[~passed], LIMIT, "X", "failed")
    add_points(
        records,
        tags,
        nominal[source.key].to_numpy(),
        nominal[metric.key].to_numpy(),
        NOMINAL,
        "*",
        "nominal",
        size=110,
        zorder=4,
    )
    for limit in limits_of(metric):
        add_line(
            records,
            tags,
            limit,
            trendify.LineOrientation.HORIZONTAL,
            "limit",
            LIMIT,
            "--",
        )
    legend = verdict is not None or limits_of(metric) or not nominal.is_empty()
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
    look: Look,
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
        pen=trendify.Pen(color=DRAWN, size=2),
    ).append_to_list(records)
    add_points(records, tags, middles, fractions, DRAWN, "o", None)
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


def add_any_effects(
    records: trendify.RecordList,
    table: JobTable,
    correlations: pl.DataFrame,
    include_terminated: bool,
    max_plots: int,
    look: Look,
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
    cells: dict[tuple[str, str], Cell] = {}
    for effect in effects.iter_rows(named=True):
        add_entry(
            records,
            look.tags("correlation", "any_effect", "table"),
            columns[effect["input"]].label,
            columns[effect["output"]].label,
            round(effect["strength"], 4),
        )
        stands_out = effect["p_value"] < 1 - CONFIDENCE
        # the strength grows like a squared correlation, so its root colors it on the same footing. an effect in any way has no direction, so it takes neither color of a correlation
        fill = (
            blend(IDEAL, ANY_EFFECT_DEPTH * math.sqrt(effect["strength"]))
            if stands_out
            else NEUTRAL
        )
        cells[effect["input"], effect["output"]] = Cell(
            size=effect["strength"],
            text=f"{effect['strength']:.2f}",
            fill=fill,
            stands_out=stands_out,
        )
    add_grid(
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
            _add_scatter_plot(
                records, tags, table, source, output, title, include_terminated, look
            )
        else:
            _add_pass_curve(records, tags, table, source, output, title, look)


def add_input_pairs(
    records: trendify.RecordList, table: JobTable, include_terminated: bool, look: Look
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
            add_entry(
                records, tags, row, "explained together", round(pair["together"], 4)
            )
            add_entry(records, tags, row, "best alone", round(pair["alone"], 4))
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
    look: Look,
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
            add_points(
                records, tags, x[third == number], y[third == number], color, "o", label
            )
    else:
        passed = rows[verdict.key].fill_null(False).to_numpy().astype(bool)
        add_points(records, tags, x[passed], y[passed], DRAWN, "o", "passed")
        add_points(records, tags, x[~passed], y[~passed], LIMIT, "X", "failed")
    add_points(
        records,
        tags,
        nominal[first.key].to_numpy(),
        nominal[second.key].to_numpy(),
        NOMINAL,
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
                    color=IDEAL if guide else LIMIT,
                    size=1.5,
                    linestyle=":" if guide else "--",
                    zorder=5,
                ),
            ).append_to_list(records)
        if guide and line.x:
            longest = max(range(len(line.x)), key=lambda i: len(line.x[i]))
            # near an end, clear of the nominal trial in the middle
            at = len(line.x[longest]) * 9 // 10
            add_text(
                records,
                tags,
                line.x[longest][at],
                line.y[longest][at],
                f"{line.value:.4g}",
                va="bottom",
                offset=(0, 3),
                color=INK,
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
