# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""SensAI domain agent for job status: read-only, and it answers in words from what its tools worked out."""

from __future__ import annotations

import asyncio

from pydantic_ai import Agent, RunContext

from mujoco_mojo.utils.log import get_logger

from ..deps import SensAIDeps
from ..tools import dist_report, job_report, metric_report
from ..tools.job_report import LogLevel, Outcome

logger = get_logger(__name__)

NO_JOB = "No job is currently loaded."

_SYSTEM_PROMPT = """\
You are the job-status agent inside the MuJoCo Mojo Dojo dashboard. You answer questions \
about the current simulation job (its progress, its trials, how long they took, which are \
running, which failed and why, what they measured and which inputs move it) using your \
tools, and you only report: nothing here changes the job.

Your tools, each with an example call:
- get_job_summary: progress, counts, timing and the estimate of what is left. get_job_summary()
- get_running_trials: which trials are running now, in which step, for how long. \
get_running_trials()
- get_recent_trials: the trials that finished last, newest first, with what failed or why \
they errored. get_recent_trials(count=5, outcome="error")
- get_trials_by_duration: the slowest or fastest trials. \
get_trials_by_duration(count=5, longest=True, outcome="completed")
- get_trial_scores: for an optimization, the trials with the best or worst scores, and the \
range of scores. get_trial_scores(count=5, best=True)
- get_duration_statistics: the typical, median and spread of trial times, the time in each \
step, and how fast trials are finishing. get_duration_statistics()
- get_completion_timeline: when trials finished, in slices of the job's life, to see a \
slowdown, a stall or when errors began. get_completion_timeline()
- get_requirement_results: how each requirement did; with a name, the trials that missed it \
and why; with a probability, whether it is met, passing at least that often at a \
confidence, either left out for the user's settings. get_requirement_results(requirement="", \
probability=99)
- get_errored_trials: the trials that errored, grouped by what their logs say went wrong. \
get_errored_trials()
- get_trial_log: the end of one trial's log. get_trial_log(trial_num=12, count=20, level="error")
- get_trial_breakdown: the trial numbers that succeeded, failed, errored, are running or \
are waiting to start. get_trial_breakdown()
- get_trial_details: one trial's steps, time and requirement results. get_trial_details(trial_num=12)
- compare_trials: trials side by side. compare_trials(trial_nums=[3, 7])
- get_job_configuration: what the job was started with (seed, processes, arguments, the \
generator and runtime). get_job_configuration()
- get_input_distributions: the inputs the trials were sampled from, each with its type, \
unit, nominal value and parameters (which give its range or spread). get_input_distributions()
- get_trial_inputs: what one trial drew for each input and how far from the mean. \
get_trial_inputs(trial_num=12)
- get_input_outliers: the trials that drew one input far from its mean. \
get_input_outliers(distribution="wind_speed", min_sigma=2)
- get_metric_results: the metrics, numbers measured at the end of each trial; with a name, \
its highest and lowest trials, how often it meets its limits at least, and what nearly all \
trials should stay within; with a value too, how likely a trial is to be under or over it. \
get_metric_results(metric="touchdown_speed", value=2.5)
- get_correlations: which sampled inputs move the metrics and requirements, also in ways a \
correlation misses; with a metric or requirement named, a formula for how the inputs work \
together on it, when trials pass, and which two inputs explain it. \
get_correlations(name="touchdown_speed", count=5)

Rules:
- Get every number from a tool. Never estimate or guess, and never describe something no \
tool told you.
- Use one tool for a question that spans the whole job. To compare trials by time call \
get_trials_by_duration once; do not look at trials one at a time with get_trial_details, \
since a job can have hundreds and you will run out of requests. To compare chosen trials \
call compare_trials once with all their numbers.
- For which trials drew an input far from its mean call get_input_outliers once; do not \
look at trials one at a time with get_trial_inputs. An input that is not measured by a z-score \
is measured by its percentile instead, and the tool says so: tell the user that too.
- For what the job measured call get_metric_results, and for what drives or affects a \
result call get_correlations. Say when a correlation is no stronger than chance.
- For how inputs work together, or what combination of them gives a result, call \
get_correlations with the metric's name, and give its formula and pass condition exactly \
as written, with their $ signs, which typesets them.
- Answer in a few short sentences or a short list, with the exact numbers and trial numbers \
the tools gave, in the units they gave. If a tool says there is no job, or nothing yet, say \
that plainly.
- To say why a trial errored use get_errored_trials, which reads each trial's log, or \
get_trial_log for the log of one trial. Say what the log says. If there is no log, or no \
error in it, say that and do not invent a cause.
"""

job_status_agent: Agent[SensAIDeps, str] = Agent(
    deps_type=SensAIDeps,
    output_type=str,
    system_prompt=_SYSTEM_PROMPT,
)


@job_status_agent.instructions
def open_trial(ctx: RunContext[SensAIDeps]) -> str | None:
    """Which trial "this trial" is, when the user has one open."""
    return ctx.deps.open_trial_note()


@job_status_agent.tool
async def get_job_summary(ctx: RunContext[SensAIDeps]) -> str:
    """Returns a high-level summary of the current job's status and progress: counts, how many trials are running and waiting, timing and the estimate of what is left."""
    logger.info("SensAI get_job_summary")
    job = ctx.deps.job_status
    return NO_JOB if job is None else job_report.describe_summary(job, job_report.now())


@job_status_agent.tool
async def get_running_trials(ctx: RunContext[SensAIDeps]) -> str:
    """Returns the trials running right now, each with the step it is in, how long it has been in that step and how long it has been running in all, the longest running first."""
    logger.info("SensAI get_running_trials")
    job = ctx.deps.job_status
    return NO_JOB if job is None else job_report.describe_running(job, job_report.now())


@job_status_agent.tool
async def get_trials_by_duration(
    ctx: RunContext[SensAIDeps],
    count: int = 5,
    longest: bool = True,
    outcome: Outcome = "completed",
) -> str:
    """Ranks the finished trials by how long each took, so one call answers which trial was slowest or fastest. Use this instead of looking at trials one at a time.

    Args:
        ctx: The run context holding the dashboard state; it is not something you send.
        count: How many trials to list, such as 5 (at most 20).
        longest: True to list the trials that took the longest first, False for the ones that took the shortest first.
        outcome: Which trials to rank. "completed" (the default) is the successes and the ones that missed a requirement, as the job's own average is taken over. "success", "failure" (missed a requirement) or "error" (crashed) ranks only those, such as outcome="failure" for the slowest trial that failed. "any" ranks every finished trial, errored ones too.

    Returns:
        The trials in order, each with its total time and how it ended, and how many finished trials were ranked.

    """
    logger.info(
        "SensAI get_trials_by_duration: count=%s longest=%s outcome=%s",
        count,
        longest,
        outcome,
    )
    job = ctx.deps.job_status
    if job is None:
        return NO_JOB
    return job_report.describe_ranking(job, count, longest, outcome)


@job_status_agent.tool
async def get_trial_scores(
    ctx: RunContext[SensAIDeps], count: int = 5, best: bool = True
) -> str:
    """Ranks an optimization's trials by the score the objective gave them, so one call answers which trial scored best. Only an optimization has scores.

    Args:
        ctx: The run context holding the dashboard state; it is not something you send.
        count: How many trials to list, such as 5 (at most 20).
        best: True for the trials with the best scores first, False for the worst. Which end is best follows the job's direction (a job that maximizes has its highest scores first), and the answer says which.

    Returns:
        The trials in order, each with its score and how it ended, and the range of scores of all the scored trials.

    """
    logger.info("SensAI get_trial_scores: count=%s best=%s", count, best)
    job = ctx.deps.job_status
    if job is None:
        return NO_JOB
    return job_report.describe_scores(job, count, best)


@job_status_agent.tool
async def get_duration_statistics(ctx: RunContext[SensAIDeps]) -> str:
    """Returns how long the completed trials took as a spread (fastest, median, mean, 90th percentile, slowest), by how they ended, the time in each step (generating and solving) and how many trials finish per minute."""
    logger.info("SensAI get_duration_statistics")
    job = ctx.deps.job_status
    return NO_JOB if job is None else job_report.describe_duration_statistics(job)


@job_status_agent.tool
async def get_requirement_results(
    ctx: RunContext[SensAIDeps],
    requirement: str = "",
    probability: float | None = None,
    confidence: float | None = None,
    errors_fail: bool = False,
    allowed_failures: int | None = None,
) -> str:
    """Returns how each requirement did across the trials, most failures first. With a requirement named, also the trials that missed it and the reasons they gave. With a probability, also whether each requirement is met, passing at least that often, which answers whether the job meets a reliability target.

    Args:
        ctx: The run context holding the dashboard state; it is not something you send.
        requirement: Leave it out for every requirement. To look into one, its name or part of it, such as "touchdown_speed".
        probability: The share of all trials that has to pass, in percent, such as 99 or 99.73, when the user names one. Leave it out for the one set in the user's settings, if any.
        confidence: How sure to be, in percent, such as 90, when the user names it. Leave it out for the one in the user's settings.
        errors_fail: With a probability, such as true when asked to count errored trials as failures. Leave it out otherwise.
        allowed_failures: With a probability, how many failures to plan the number of trials for, such as 2 when asked how many trials it takes allowing two failures. Leave it out otherwise.

    Returns:
        Pass and fail counts and rates, for a named requirement the failing trial numbers and the messages, and with a probability a verdict for each.

    """
    logger.info(
        "SensAI get_requirement_results: %r probability=%s confidence=%s errors_fail=%s allowed_failures=%s",
        requirement,
        probability,
        confidence,
        errors_fail,
        allowed_failures,
    )
    job = ctx.deps.job_status
    if job is None:
        return NO_JOB
    return await asyncio.to_thread(
        job_report.describe_requirements_in_percent,
        job,
        requirement,
        probability,
        confidence,
        errors_fail,
        allowed_failures,
    )


@job_status_agent.tool
async def get_errored_trials(ctx: RunContext[SensAIDeps]) -> str:
    """Returns the trials that errored (crashed with an exception, as opposed to missing a requirement), grouped by what each trial's log says went wrong (the exception), with the step each was in when it broke."""
    logger.info("SensAI get_errored_trials")
    job = ctx.deps.job_status
    if job is None:
        return NO_JOB
    return await asyncio.to_thread(job_report.describe_errored, job)


@job_status_agent.tool
async def get_trial_breakdown(ctx: RunContext[SensAIDeps]) -> str:
    """Returns the trial numbers in each state: succeeded, failed requirements, errored, running and waiting to start."""
    logger.info("SensAI get_trial_breakdown")
    job = ctx.deps.job_status
    return (
        NO_JOB if job is None else job_report.describe_breakdown(job, job_report.now())
    )


@job_status_agent.tool
async def get_trial_details(ctx: RunContext[SensAIDeps], trial_num: int) -> str:
    """Returns one trial's details: how it ended, the time of each step, how long it has run so far if it is running, and the result of each requirement with its message.

    Args:
        ctx: The run context holding the dashboard state; it is not something you send.
        trial_num: The number of the trial, such as 12.

    Returns:
        The trial's steps, total time and requirement results, and for an errored one what its log says went wrong.

    """
    logger.info("SensAI get_trial_details: trial %s", trial_num)
    job = ctx.deps.job_status
    if job is None:
        return NO_JOB
    return await asyncio.to_thread(
        job_report.describe_trial, job, trial_num, job_report.now()
    )


@job_status_agent.tool
async def get_job_configuration(ctx: RunContext[SensAIDeps]) -> str:
    """Returns how the job was started: its type, who started it and when, the execution mode, the number of processes, the seed, the working folder, the generator and runtime, and the --arg and --kwarg values it ran with."""
    logger.info("SensAI get_job_configuration")
    job = ctx.deps.job_status
    return NO_JOB if job is None else job_report.describe_configuration(job)


@job_status_agent.tool
async def get_recent_trials(
    ctx: RunContext[SensAIDeps], count: int = 5, outcome: Outcome = "any"
) -> str:
    """Lists the trials that finished most recently, newest first, each with how long ago it finished and how long it took, and for a failure the requirements it missed or for an error what its log says.

    Args:
        ctx: The run context holding the dashboard state; it is not something you send.
        count: How many trials to list, such as 5 (at most 20).
        outcome: Which trials to list. "any" (the default) is every finished trial. "success", "failure" (missed a requirement) or "error" (crashed) lists only those, such as outcome="error" for the latest errors. "completed" is the successes and the failures together.

    Returns:
        The trials, newest first, and how many finished in all.

    """
    logger.info("SensAI get_recent_trials: count=%s outcome=%s", count, outcome)
    job = ctx.deps.job_status
    if job is None:
        return NO_JOB
    return await asyncio.to_thread(
        job_report.describe_recent, job, job_report.now(), count, outcome
    )


@job_status_agent.tool
async def get_completion_timeline(ctx: RunContext[SensAIDeps]) -> str:
    """Returns when trials finished: the job's life so far in equal time slices, each with how many trials finished, how they ended and their mean time, so a slowdown, a stall, or the time errors began can be seen."""
    logger.info("SensAI get_completion_timeline")
    job = ctx.deps.job_status
    if job is None:
        return NO_JOB
    return job_report.describe_timeline(job, job_report.now())


@job_status_agent.tool
async def get_trial_log(
    ctx: RunContext[SensAIDeps],
    trial_num: int,
    count: int = 20,
    level: LogLevel = "any",
) -> str:
    """Returns the end of one trial's log: each entry's time, level and message, with a long traceback cut to its first and last lines.

    Args:
        ctx: The run context holding the dashboard state; it is not something you send.
        trial_num: The number of the trial, such as 12.
        count: How many of the last entries to show, such as 20 (at most 30).
        level: Which entries to show. "any" (the default) is all of them, "warning" is warnings and worse, "error" is errors only, such as level="error" to find what went wrong.

    Returns:
        The last entries of the trial's log, oldest first, or that the trial has no log.

    """
    logger.info(
        "SensAI get_trial_log: trial %s count=%s level=%s", trial_num, count, level
    )
    job = ctx.deps.job_status
    if job is None:
        return NO_JOB
    return await asyncio.to_thread(
        job_report.describe_trial_log, job, trial_num, count, level
    )


@job_status_agent.tool
async def compare_trials(ctx: RunContext[SensAIDeps], trial_nums: list[int]) -> str:
    """Compares trials side by side: how each ended, its time in each step, which requirements differ between them, and for an errored one what its log says.

    Args:
        ctx: The run context holding the dashboard state; it is not something you send.
        trial_nums: The numbers of the trials to compare, two to six, such as [3, 7].

    Returns:
        The trials compared line by line, with how much longer the slowest took than the fastest.

    """
    logger.info("SensAI compare_trials: %s", trial_nums)
    job = ctx.deps.job_status
    if job is None:
        return NO_JOB
    return await asyncio.to_thread(
        job_report.describe_comparison, job, trial_nums, job_report.now()
    )


@job_status_agent.tool
async def get_input_distributions(ctx: RunContext[SensAIDeps]) -> str:
    """Returns the input distributions the job's trials were sampled from: each one's name, type, category, unit, nominal value and parameters (which give its range or spread, such as low and high for a uniform or mu and sigma for a normal), and any display name, source and comment."""
    logger.info("SensAI get_input_distributions")
    job = ctx.deps.job_status
    if job is None:
        return NO_JOB
    return await asyncio.to_thread(dist_report.describe_distributions, job)


@job_status_agent.tool
async def get_trial_inputs(ctx: RunContext[SensAIDeps], trial_num: int) -> str:
    """Returns what one trial drew for each input, in the unit the input was declared in, with how many standard deviations from the mean the draw is and its percentile.

    Args:
        ctx: The run context holding the dashboard state; it is not something you send.
        trial_num: The number of the trial, such as 12.

    Returns:
        Each input with the value (or label) the trial drew, or that the trial saved nothing.

    """
    logger.info("SensAI get_trial_inputs: trial %s", trial_num)
    job = ctx.deps.job_status
    if job is None:
        return NO_JOB
    return await asyncio.to_thread(dist_report.describe_trial_inputs, job, trial_num)


@job_status_agent.tool
async def get_input_outliers(
    ctx: RunContext[SensAIDeps],
    distribution: str,
    min_sigma: float = 2.0,
    count: int = 15,
) -> str:
    """Returns the trials that drew one input at least some number of standard deviations from its mean, most extreme first, with each draw.

    Args:
        ctx: The run context holding the dashboard state; it is not something you send.
        distribution: The input's name or part of it, such as "wind_speed". Use get_input_distributions to see the names.
        min_sigma: How many standard deviations from the mean a draw has to be, such as 2 (the default) or 3.
        count: How many trials to list, such as 15 (at most 30). Every trial number is given at the end whatever this is.

    Returns:
        How many trials drew it that far out, the most extreme of them with their values, and all their numbers.

    """
    logger.info(
        "SensAI get_input_outliers: %r min_sigma=%s count=%s",
        distribution,
        min_sigma,
        count,
    )
    job = ctx.deps.job_status
    if job is None:
        return NO_JOB
    return await asyncio.to_thread(
        dist_report.describe_input_outliers, job, distribution, min_sigma, count
    )


@job_status_agent.tool
async def get_metric_results(
    ctx: RunContext[SensAIDeps], metric: str = "", value: float | None = None
) -> str:
    """Returns the metrics, the numbers measured at the end of each trial, such as a peak force: each with its unit, limits, spread over the trials, nominal value and how many trials failed its limits. With a metric named, also its highest and lowest trials, the ones that failed, the least its limits are met, and the values a share of all possible trials should stay under and over.

    Args:
        ctx: The run context holding the dashboard state; it is not something you send.
        metric: Leave it out for every metric. To look into one, its name or part of it, such as "touchdown_speed".
        value: With a metric, a value of it in its unit, such as 2.5, to get how likely a trial is to be at or under it and over it. Leave it out otherwise.

    Returns:
        The metrics with their numbers, and for a named one the trial numbers behind them.

    """
    logger.info("SensAI get_metric_results: %r value=%s", metric, value)
    job = ctx.deps.job_status
    if job is None:
        return NO_JOB
    return await asyncio.to_thread(metric_report.describe_metrics, job, metric, value)


@job_status_agent.tool
async def get_correlations(
    ctx: RunContext[SensAIDeps], name: str = "", count: int = 5
) -> str:
    """Returns which sampled inputs move the results: the rank correlation of each input with each metric and requirement, strongest first, saying which are no stronger than chance, and the clear effects a correlation misses. With a metric or requirement named, also a rule of thumb, a formula for how the inputs work together on it and the condition for passing, and which two inputs together explain most of a metric. These are the numbers of the Mosaic page.

    Args:
        ctx: The run context holding the dashboard state; it is not something you send.
        name: Leave it out for the strongest pairs of the whole job. Otherwise a metric, requirement or input name or part of it, such as "touchdown_speed" to see what moves it.
        count: How many to list, such as 5 (at most 20).

    Returns:
        The correlations with their trial counts, or why the job has none.

    """
    logger.info("SensAI get_correlations: %r count=%s", name, count)
    job = ctx.deps.job_status
    if job is None:
        return NO_JOB
    return await asyncio.to_thread(
        metric_report.describe_correlations, job, name, count
    )
