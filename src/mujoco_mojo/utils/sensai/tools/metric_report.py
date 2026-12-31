# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""What SensAI can say about what a job measured: the metrics of its trials and the bounds on them, how the sampled inputs correlate with its metrics and requirements, what they affect in ways a correlation misses, the rules of thumb for how they work together, and which two inputs explain a metric together.

Both read the job through `dojo/correlations.py`, which is what the Mosaic page draws from, so SensAI and the page cannot disagree on a number.
"""

from __future__ import annotations

import polars as pl

from mujoco_mojo.stochas import NOMINAL_TRIAL_NUM
from mujoco_mojo.utils.dependence import CLEAR_P_VALUE
from mujoco_mojo.utils.job_table import (
    PAIRING_ADDS,
    JobColumn,
    JobTable,
    default_confidence,
    rounded_down,
)
from mujoco_mojo.utils.layers.dojo.correlations import (
    AnyEffect,
    Correlation,
    CorrelationColumn,
    CorrelationReport,
    any_effect_report,
    bounds_report,
    cached_table,
    correlation_report,
    group_ranking,
    metric_values,
    rule_report,
)
from mujoco_mojo.utils.statusing import JobStatus, limits_text

from .job_report import pick_name, trial_numbers

__all__ = ["describe_correlations", "describe_metrics"]

_MAX_PAIRS = 20
_MAX_SECTIONS = 6
_EXTREMES = 5

NO_METRICS = (
    "No finished trial has recorded a metric. A runtime registers one with `rm.metric`."
)

_HOW_TO_READ = "Rank correlations (Spearman, -1 to +1) over the trials besides the nominal one. Positive means the metric rises, or the requirement passes more often, as the input rises."


def describe_metrics(job: JobStatus, name: str = "", value: float | None = None) -> str:
    """Each metric's limits and spread over the trials; for one named metric, its highest and lowest trials, those that failed it, what nearly every trial stays within, and how likely one is to land at or under `value`, in the metric's unit."""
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
    lines.append(_bounds(job, metric))
    if value is not None:
        lines.append(_at(job, metric, value))
    return "\n".join(lines)


def _at(job: JobStatus, metric: JobColumn, value: float) -> str:
    """How likely a trial is to land on either side of a value."""
    confidence = default_confidence()
    found = metric_values(job, metric.key, at=value, confidence=confidence)
    if found is None or (share := found.at_or_under) is None:
        return f"No trial has a value to compare with {value:g}."
    at = f"{value:g}{_unit(metric)}"
    return f"A trial lands at or under {at} with probability {share.probability:.1%} ({share.low:.1%} to {share.high:.1%}), and over it with probability {1 - share.probability:.1%} ({1 - share.high:.1%} to {1 - share.low:.1%}), each range at {confidence * 100:g}% confidence, from {share.trials} trials."


def _bounds(job: JobStatus, metric: JobColumn) -> str:
    """What nearly every possible trial stays within, or what it would take to say."""
    report = bounds_report(job)
    if report.reason:
        return report.reason
    bound = next(b for b in report.metrics if b.column.key == metric.key)
    share = f"{report.coverage * 100:g}%"
    met = _limits_met(job, metric, report.coverage, report.confidence)
    if bound.under is None or bound.over is None:
        return f"{met}Bounding {share} of all possible trials at {report.confidence * 100:g}% confidence takes {report.needed} trials, and {bound.trials} have a value."
    unit = _unit(metric)
    text = f"{met}At {report.confidence * 100:g}% confidence each, {share} of all possible trials stay under {bound.under:.6g}{unit}, and {share} over {bound.over:.6g}{unit}, from {bound.trials} trials."
    if bound.left_out:
        text += f" The bounds leave out {bound.left_out} ended trials that errored, were terminated or gave no value."
    return text


def _limits_met(
    job: JobStatus, metric: JobColumn, coverage: float, confidence: float
) -> str:
    """How often a metric's limits were met, and the least that says of all possible trials. Nothing without limits."""
    rates = cached_table(job).pass_rates(coverage, confidence)
    rates = rates.filter(pl.col("requirement") == metric.name)
    if rates.is_empty():
        return ""
    rate = rates.row(0, named=True)
    least = f"{rounded_down(rate['lower_bound']) * 100:g}%"
    return f"Its limits were met in {rate['passed']} of {rate['trials']} trials, so at least {least} of all possible trials meet them, with {confidence * 100:g}% confidence. "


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

    missed = _missed(job, report)

    def unsteady(effects: list[AnyEffect]) -> list[str]:
        if not effects:
            return []
        return [
            "Clear effects a rank correlation misses, such as a best value in the middle (any effect, HSIC, from 0 to 1):",
            *(
                f"  {_label(by_key[e.output])} on {by_key[e.input].label}: {e.strength:.2f} over {e.trials} trials"
                for e in effects[:shown]
            ),
        ]

    if not name:
        strong = [pair for pair in ranked if abs(pair.r) >= pair.noise_floor]
        if not strong:
            return "\n".join(
                [
                    *intro,
                    "No input moves a metric or requirement by more than chance would. The closest:",
                    both(ranked[0]),
                    *unsteady(missed),
                ]
            )
        lines = [*intro, "The strongest that stand out from chance:"]
        lines += [both(pair) for pair in strong[:shown]]
        if len(strong) > shown:
            lines.append(f"  and {len(strong) - shown} more stand out.")
        return "\n".join([*lines, *unsteady(missed)])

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
        lines += unsteady(
            [e for e in missed if column.key == (e.input if is_input else e.output)]
        )
        # a requirement with a metric of its own passes where the metric's rule says
        if column.kind == "metric" or (
            column.kind == "requirement"
            and column.name not in {c.name for c in matched if c.kind == "metric"}
        ):
            lines += _rule(job, column)
        if column.kind == "metric":
            lines += _together(job, column)
    return "\n".join(lines)


def _rule(job: JobStatus, outcome: CorrelationColumn) -> list[str]:
    """The rule of thumb for a metric or requirement, when there is one."""
    report = rule_report(job, outcome.key)
    if report is None or report.rule is None:
        return []
    rule = report.rule
    lines: list[str] = []
    if outcome.kind == "metric":
        lines.append(
            f"Rule of thumb: {_typeset(rule.tex)}, which explains {rule.explained:.1%} of it on trials it was not found from."
        )
    if judged := rule.pass_rule:
        lines.append(
            f"Trials pass {outcome.name} when {_typeset(judged.tex)}: right on {judged.right} of {judged.trials} trials, where calling every trial the same gets {judged.guessing}."
        )
    lines.append(f"How it was found: {rule.method_text()}")
    return lines


def _typeset(pieces: list[str]) -> str:
    """The pieces of a formula as the inline math the chat typesets."""
    return f"${' '.join(piece.removeprefix('{} ') for piece in pieces)}$"


def _missed(job: JobStatus, report: CorrelationReport) -> list[AnyEffect]:
    """The clear effects whose rank correlation does not stand out from chance, strongest first."""
    weak = {(p.input, p.output) for p in report.pairs if abs(p.r) < p.noise_floor}
    effects = [
        effect
        for effect in any_effect_report(job).pairs
        if effect.p_value < CLEAR_P_VALUE and (effect.input, effect.output) in weak
    ]
    return sorted(effects, key=lambda effect: -effect.strength)


def _together(job: JobStatus, metric: CorrelationColumn) -> list[str]:
    """Which two inputs explain a metric together, when that says more than one input does."""
    ranking = group_ranking(job, metric.key, count=1, seconds=None)
    if ranking is None or not ranking.groups:
        return []
    top = ranking.groups[0]
    first, second = top.inputs
    alone, together = top.shares
    if together - alone < PAIRING_ADDS:
        return [
            f"No pair of inputs explains clearly more of {metric.name} than one input does: the best pair {together:.0%}, one alone {alone:.0%}."
        ]
    return [
        f"Together, {first.label} and {second.label} explain {together:.0%} of {metric.name}, the better one alone {alone:.0%}. The Mosaic's Input Pairs section maps how they trade off."
    ]
