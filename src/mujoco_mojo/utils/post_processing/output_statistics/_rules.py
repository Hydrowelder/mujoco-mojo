# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""The rules of thumb: a table of each one's formula, and a plot of what it says against what was measured."""

from __future__ import annotations

import textwrap

import numpy as np
import trendify

from mujoco_mojo.utils.job_table import JobColumn, JobTable
from mujoco_mojo.utils.post_processing.common import DRAWN, IDEAL, LIMIT
from mujoco_mojo.utils.post_processing.output_statistics._drawing import (
    Look,
    add_entry,
    add_line,
    add_points,
    limits_of,
)
from mujoco_mojo.utils.rules import Rule

# the most characters of a pass condition on a line of a plot's title
RULE_TITLE_CHARS = 62


def add_rules(
    records: trendify.RecordList,
    table: JobTable,
    include_terminated: bool,
    look: Look,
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
        add_entry(records, tags, column.label, "formula", rule.equation)
        if column.kind == "metric":
            explained = f"{rule.explained:.1%}"
            add_entry(records, tags, column.label, "explains (held out)", explained)
        if judged := rule.pass_rule:
            add_entry(records, tags, column.label, "passes when", judged.condition)
            right = f"{judged.right} of {judged.trials}"
            add_entry(records, tags, column.label, "right", right)
            add_entry(records, tags, column.label, "guessing", str(judged.guessing))
        add_entry(records, tags, column.label, "how it was found", rule.method_text())
        _add_rule_plot(records, table, column, rule, numbers, look)


def _add_rule_plot(
    records: trendify.RecordList,
    table: JobTable,
    column: JobColumn,
    rule: Rule,
    numbers: list[int],
    look: Look,
) -> None:
    """What was measured against what the rule says of each trial, found without it. A pass or fail is plotted as 1 or 0 against the score, with the score that divides them."""
    tags = look.tags("correlation", "rules", column.name)
    predicted = np.array(rule.predicted)
    measured = np.array(rule.measured)
    verdict = next(
        (c for c in table.of_kind("requirement") if c.name == column.name), None
    )
    if verdict is None:
        add_points(records, tags, predicted, measured, DRAWN, "o", "trials")
    else:
        by_trial = dict(zip(table.data["trial"], table.data[verdict.key]))
        passed = np.array([bool(by_trial[number]) for number in numbers])
        add_points(
            records, tags, predicted[passed], measured[passed], DRAWN, "o", "passed"
        )
        add_points(
            records, tags, predicted[~passed], measured[~passed], LIMIT, "X", "failed"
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
                label="formula is exact", color=IDEAL, size=1, linestyle=":"
            ),
        ).append_to_list(records)
        for limit in limits_of(column):
            for orientation in (
                trendify.LineOrientation.HORIZONTAL,
                trendify.LineOrientation.VERTICAL,
            ):
                add_line(records, tags, limit, orientation, "limit", LIMIT, "--")
    elif rule.pass_rule and rule.pass_rule.threshold is not None:
        add_line(
            records,
            tags,
            rule.pass_rule.threshold,
            trendify.LineOrientation.VERTICAL,
            "divides them",
            IDEAL,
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
