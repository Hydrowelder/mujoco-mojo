# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""The tables of the trials, of the pass rates, of the bounds on each metric and of the rank correlations."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import polars as pl
import trendify

from mujoco_mojo.utils.job_table import (
    JobTable,
    further_trials_text,
    rounded_down,
)
from mujoco_mojo.utils.post_processing.output_statistics._drawing import (
    SCORE_LABEL,
    Look,
    add_entry,
    as_percent,
)


def add_trial_table(
    records: trendify.RecordList,
    table: JobTable,
    rows: pl.DataFrame,
    look: Look,
    *,
    scores: Mapping[int, float] | None = None,
    name: str = "trials",
) -> None:
    """The table `tables/<name>` of the inputs and metrics of each trial of `rows`, and its objective score when `scores` has one. Trendify writes it as a CSV with a row for each trial and another of the minimum, mean, maximum and 3 sigma of each column."""
    tags = look.tags("tables", name)
    columns = [*table.of_kind("input"), *table.of_kind("metric")]
    for row in rows.iter_rows(named=True):
        if scores and (score := scores.get(row["trial"])) is not None:
            add_entry(records, tags, str(row["trial"]), SCORE_LABEL, score)
        for column in columns:
            if (value := row[column.key]) is not None:
                add_entry(
                    records,
                    tags,
                    str(row["trial"]),
                    column.label,
                    value,
                    column.unit,
                )


def add_pass_rate_table(
    records: trendify.RecordList,
    rates: dict[str, dict[str, Any]],
    coverage: float,
    confidence: float,
    left_out: int,
    look: Look,
) -> None:
    """The table `metrics/pass_rates` of how often each requirement passed, and whether it is met: passes as often as `coverage` asks."""
    tags = look.tags("metrics", "pass_rates")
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
                f"at least ({as_percent(confidence)} confidence)",
                rounded_down(rate["lower_bound"]),
            ),
            (
                f"verdict at {as_percent(coverage)}",
                "met" if rate["verdict"] == "met" else "not met",
            ),
            ("to meet it", to_meet),
        ]
        if left_out:
            values.append(("errored, left out", float(left_out)))
        for col, value in values:
            add_entry(records, tags, name, col, value)


def add_bounds_table(
    records: trendify.RecordList, table: JobTable, bounds: dict[str, Any], look: Look
) -> None:
    """The table `metrics/percentile_bounds` of what a share of all possible trials stays under and over for each metric."""
    tags = look.tags("metrics", "percentile_bounds")
    for metric in table.of_kind("metric"):
        bound = bounds[metric.name]
        sure = f"{as_percent(bound['confidence'])} confidence"
        written = {
            side: f"needs {bound['needed']} trials"
            if bound[side] is None
            else f"{bound[side]:.6g}"
            for side in ("under", "over")
        }
        for col, value in (
            ("share of trials", as_percent(bound["coverage"])),
            (f"stays under ({sure})", written["under"]),
            (f"stays over ({sure})", written["over"]),
            ("trials", str(bound["trials"])),
            ("left out", str(bound["left_out"])),
        ):
            add_entry(records, tags, metric.label, col, value)


def add_correlation_table(
    records: trendify.RecordList,
    table: JobTable,
    correlations: pl.DataFrame,
    look: Look,
) -> None:
    """The table `correlation/table` of the rank correlation of each input with each metric and requirement."""
    tags = look.tags("correlation", "table")
    labels = {column.key: column.label for column in table.columns}
    for pair in correlations.iter_rows(named=True):
        add_entry(
            records,
            tags,
            labels[pair["input"]],
            labels[pair["output"]],
            round(pair["r"], 4),
        )
