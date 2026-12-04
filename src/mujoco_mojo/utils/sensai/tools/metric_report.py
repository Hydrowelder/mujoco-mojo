"""
What SensAI can say about what a job measured: the metrics of its trials, and how the sampled inputs correlate with its metrics and requirements.

Both read the job through `dojo/correlations.py`, the table and the matrix the Mosaic page draws, so SensAI and the page cannot disagree on a number.
"""

from __future__ import annotations

import polars as pl

from mujoco_mojo.stochas import NOMINAL_TRIAL_NUM
from mujoco_mojo.utils.job_table import JobColumn, JobTable
from mujoco_mojo.utils.layers.dojo.correlations import (
    Correlation,
    CorrelationColumn,
    cached_table,
    correlation_report,
)
from mujoco_mojo.utils.statusing import JobStatus

from .job_report import limits_text, pick_name, trial_numbers

__all__ = ["describe_correlations", "describe_metrics"]

_MAX_PAIRS = 20
_MAX_SECTIONS = 6
_EXTREMES = 5

NO_METRICS = (
    "No finished trial has recorded a metric. A runtime registers one with `rm.metric`."
)

_HOW_TO_READ = "Rank correlations (Spearman, -1 to +1) over the trials besides the nominal one. Positive means the metric rises, or the requirement passes more often, as the input rises."


def describe_metrics(job: JobStatus, name: str = "") -> str:
    """Each metric's limits and spread over the trials; for one named metric, its highest and lowest trials and those that failed it."""
    table = cached_table(job)
    metrics = table.of_kind("metric")
    if not metrics:
        return NO_METRICS
    if not name:
        return "\n".join(
            [
                "Metrics, each measured at the end of a trial. A spread leaves out the nominal, errored and terminated trials:",
                *(f"  {_spread(job, table, metric)}" for metric in metrics),
            ]
        )
    names = [metric.name for metric in metrics]
    wanted = pick_name(names, name)
    if wanted is None:
        return f"No metric is named '{name}'. The metrics are: {', '.join(names)}."
    metric = next(metric for metric in metrics if metric.name == wanted)
    lines = [_spread(job, table, metric)]

    values = _values(table, metric).sort(metric.key, "trial")
    if not values.is_empty():
        for what, rows in (
            ("Highest", values.tail(_EXTREMES).reverse()),
            ("Lowest", values.head(_EXTREMES)),
        ):
            listed = ", ".join(
                f"trial {trial} {value:.6g}{_unit(metric)}"
                for trial, value in rows.iter_rows()
            )
            lines.append(f"{what}: {listed}.")

    failed: list[int] = []
    silent: dict[int, str] = {}
    for trial_num in job.trial_nums:
        if (status := job.get_trial_status(trial_num)) is None:
            continue
        if any(r.name == wanted and not r.passed for r in status.requirements):
            failed.append(trial_num)
        for result in status.metrics:
            if result.name == wanted and result.value is None:
                silent[trial_num] = result.message
    if failed:
        lines.append(f"Failed its limits in trials: {trial_numbers(failed)}.")
    if silent:
        first = " ".join(next(iter(silent.values())).split())
        lines.append(f"No value in trials: {trial_numbers(silent)} ({first}).")
    return "\n".join(lines)


def _unit(metric: JobColumn) -> str:
    return f" {metric.unit}" if metric.unit else ""


def _values(table: JobTable, metric: JobColumn) -> pl.DataFrame:
    """The trial and value of each sampled trial that has a number for `metric`."""
    return (
        table.sampled()
        .select("trial", metric.key)
        .filter(pl.col(metric.key).is_finite())
    )


def _spread(job: JobStatus, table: JobTable, metric: JobColumn) -> str:
    unit = _unit(metric)
    text = metric.name
    if metric.limits_vary:
        text += " (limits differ between trials)"
    elif limits := limits_text(metric.lower, metric.upper, unit):
        text += f" ({limits})"
    values = _values(table, metric)[metric.key]
    if values.is_empty():
        text += ": no sampled trial has a value"
    else:
        median, mean, least, most = (
            f"{number:.4g}{unit}"
            for number in (
                values.median(),
                values.mean(),
                values.min(),
                values.max(),
            )
        )
        text += f": median {median}, mean {mean}, from {least} to {most}, over {len(values)} trials"
    nominal = table.data.filter(pl.col("trial") == NOMINAL_TRIAL_NUM)[metric.key]
    if len(nominal) and nominal[0] is not None:
        text += f"; the nominal trial gave {nominal[0]:.4g}{unit}"
    # the counts get_requirement_results gives, so the two agree. unlike the spread, they hold every trial checked
    nominal_status = job.get_trial_status(NOMINAL_TRIAL_NUM)
    checked = nominal_status is not None and any(
        result.name == metric.name for result in nominal_status.requirements
    )
    for row in job.requirement_summary:
        if row["name"] == metric.name:
            text += (
                f"; failed its limits in {row['n_failed']} of {row['n_trials']} trials"
            )
            if checked:
                text += ", the nominal included"
    return text


def _label(column: CorrelationColumn) -> str:
    return f"passing {column.name}" if column.kind == "requirement" else column.label


def _strength(pair: Correlation) -> str:
    text = f"r = {pair.r:+.2f} over {pair.trials} trials"
    if abs(pair.r) < pair.noise_floor:
        text += f", no stronger than chance (under {pair.noise_floor:.2f})"
    return text


def describe_correlations(job: JobStatus, name: str = "", count: int = 5) -> str:
    """The strongest rank correlations of the job's inputs with its metrics and requirements; for a name, what moves that output or what that input moves."""
    report = correlation_report(job)
    if report.reason:
        return f"{report.reason} {report.note}".strip()
    intro = [_HOW_TO_READ, *([report.note] if report.note else [])]
    columns = [*report.outputs, *report.inputs]
    by_key = {column.key: column for column in columns}
    shown = max(1, min(count, _MAX_PAIRS))
    ranked = sorted(report.pairs, key=lambda pair: -abs(pair.r))

    def both(pair: Correlation) -> str:
        return f"  {_label(by_key[pair.output])} against {by_key[pair.input].label}: {_strength(pair)}"

    if not name:
        strong = [pair for pair in ranked if abs(pair.r) >= pair.noise_floor]
        if not strong:
            return "\n".join(
                [
                    *intro,
                    "No input moves a metric or requirement by more than chance would. The closest:",
                    both(ranked[0]),
                ]
            )
        lines = [*intro, "The strongest that stand out from chance:"]
        lines += [both(pair) for pair in strong[:shown]]
        if len(strong) > shown:
            lines.append(f"  and {len(strong) - shown} more stand out.")
        return "\n".join(lines)

    wanted = name.strip().lower()
    matched = [c for c in columns if c.name.lower() == wanted] or [
        c for c in columns if wanted in c.name.lower()
    ]
    if not matched:
        outputs = dict.fromkeys(column.name for column in report.outputs)
        inputs = (column.name for column in report.inputs)
        return f"Nothing correlated is named '{name}'. The metrics and requirements are: {', '.join(outputs)}. The inputs are: {', '.join(inputs)}."
    lines = [*intro]
    for column in matched[:_MAX_SECTIONS]:
        is_input = column.kind == "input"
        lines.append(
            f"What {column.label} moves:"
            if is_input
            else f"What moves {_label(column)}:"
        )
        pairs = [
            pair
            for pair in ranked
            if column.key == (pair.input if is_input else pair.output)
        ]
        for pair in pairs[:shown]:
            other = by_key[pair.output if is_input else pair.input]
            lines.append(f"  {_label(other)}: {_strength(pair)}")
    return "\n".join(lines)
