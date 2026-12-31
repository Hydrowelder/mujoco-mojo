# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""SensAI's docs and job tools as a Model Context Protocol (MCP) server, for assistants outside Mojo such as Claude Code. `mujoco-mojo mcp` serves it over stdio.

No model runs here: the client picks the tools and writes the answer. The docs tools are the docs agent's own functions. The job agent's tools read the job the Dojo has open, and there is no Dojo here, so each has a counterpart that takes the job's working folder and calls the same report function.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable
from importlib.metadata import version
from pathlib import Path
from typing import Annotated

from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import Field

from mujoco_mojo.settings import MujocoMojoSettings
from mujoco_mojo.utils.log import get_logger
from mujoco_mojo.utils.statusing import JOB_STATUS_FNAME, JobStatus

from .agents import docs, job_status
from .tools import dist_report, job_report, metric_report
from .tools.job_report import LogLevel, Outcome

__all__ = ["server"]

logger = get_logger(__name__)

_INSTRUCTIONS = """\
Tools for MuJoCo Mojo, a Python framework for MuJoCo simulations.

The docs, API and settings tools answer how to use the installed version of Mojo. The job tools report on a job (a Monte Carlo run or an optimization), running or finished, and change nothing. Each takes `workdir`, the job's working folder, which is the one that holds job_status.json. Get a job's numbers from these tools rather than working them out from its files.
"""

server = MCPServer(
    "mujoco-mojo", version=version("mujoco-mojo"), instructions=_INSTRUCTIONS
)

Workdir = Annotated[
    str,
    Field(
        description='The job\'s working folder, the one that holds job_status.json, such as "workdir". A relative path starts from the folder the server was started in.'
    ),
]

# plain text results, since a structured one reaches the model as JSON with the line breaks escaped
for _tool in (
    docs.search_docs,
    docs.read_docs,
    docs.search_api,
    docs.read_api,
    docs.read_settings,
):
    server.add_tool(_tool, description=inspect.getdoc(_tool), structured_output=False)


def _counterpart_of[F: Callable[..., str]](
    sensai_tool: Callable[..., object],
) -> Callable[[F], F]:
    """Registers the decorated function under the docstring of the job agent's tool it stands in for."""
    lines = (inspect.getdoc(sensai_tool) or "").splitlines()
    # no client sends `ctx`
    description = "\n".join(
        line for line in lines if not line.lstrip().startswith("ctx:")
    )
    return server.tool(description=description, structured_output=False)


def _load_job(workdir: str) -> JobStatus:
    """The job in `workdir` as it is on disk now. Nothing is written."""
    folder = Path(workdir).expanduser().resolve()
    logger.info("SensAI MCP reading the job in %s", folder)
    try:
        text = (folder / JOB_STATUS_FNAME).read_text(encoding="utf-8")
        job = JobStatus.model_validate_json(text)
    except (OSError, ValueError) as exc:
        # the client is only told the message of a `ToolError`
        raise ToolError(str(exc)) from exc
    # the file names the folder the job ran in, which a copied job has left
    job.workdir = folder
    job.refresh_from_disk(n_proc=MujocoMojoSettings().general.n_proc, persist=False)
    return job


@_counterpart_of(job_status.get_job_summary)
def get_job_summary(workdir: Workdir) -> str:
    return job_report.describe_summary(_load_job(workdir), job_report.now())


@_counterpart_of(job_status.get_running_trials)
def get_running_trials(workdir: Workdir) -> str:
    return job_report.describe_running(_load_job(workdir), job_report.now())


@_counterpart_of(job_status.get_trials_by_duration)
def get_trials_by_duration(
    workdir: Workdir,
    count: int = 5,
    longest: bool = True,
    outcome: Outcome = "completed",
) -> str:
    return job_report.describe_ranking(_load_job(workdir), count, longest, outcome)


@_counterpart_of(job_status.get_trial_scores)
def get_trial_scores(workdir: Workdir, count: int = 5, best: bool = True) -> str:
    return job_report.describe_scores(_load_job(workdir), count, best)


@_counterpart_of(job_status.get_duration_statistics)
def get_duration_statistics(workdir: Workdir) -> str:
    return job_report.describe_duration_statistics(_load_job(workdir))


@_counterpart_of(job_status.get_requirement_results)
def get_requirement_results(
    workdir: Workdir,
    requirement: str = "",
    probability: float | None = None,
    confidence: float | None = None,
    errors_fail: bool = False,
    allowed_failures: int | None = None,
) -> str:
    return job_report.describe_requirements_in_percent(
        _load_job(workdir),
        requirement,
        probability,
        confidence,
        errors_fail,
        allowed_failures,
    )


@_counterpart_of(job_status.get_errored_trials)
def get_errored_trials(workdir: Workdir) -> str:
    return job_report.describe_errored(_load_job(workdir))


@_counterpart_of(job_status.get_trial_breakdown)
def get_trial_breakdown(workdir: Workdir) -> str:
    return job_report.describe_breakdown(_load_job(workdir), job_report.now())


@_counterpart_of(job_status.get_trial_details)
def get_trial_details(workdir: Workdir, trial_num: int) -> str:
    return job_report.describe_trial(_load_job(workdir), trial_num, job_report.now())


@_counterpart_of(job_status.get_job_configuration)
def get_job_configuration(workdir: Workdir) -> str:
    return job_report.describe_configuration(_load_job(workdir))


@_counterpart_of(job_status.get_recent_trials)
def get_recent_trials(
    workdir: Workdir, count: int = 5, outcome: Outcome = "any"
) -> str:
    return job_report.describe_recent(
        _load_job(workdir), job_report.now(), count, outcome
    )


@_counterpart_of(job_status.get_completion_timeline)
def get_completion_timeline(workdir: Workdir) -> str:
    return job_report.describe_timeline(_load_job(workdir), job_report.now())


@_counterpart_of(job_status.get_trial_log)
def get_trial_log(
    workdir: Workdir, trial_num: int, count: int = 20, level: LogLevel = "any"
) -> str:
    return job_report.describe_trial_log(_load_job(workdir), trial_num, count, level)


@_counterpart_of(job_status.compare_trials)
def compare_trials(workdir: Workdir, trial_nums: list[int]) -> str:
    return job_report.describe_comparison(
        _load_job(workdir), trial_nums, job_report.now()
    )


@_counterpart_of(job_status.get_input_distributions)
def get_input_distributions(workdir: Workdir) -> str:
    return dist_report.describe_distributions(_load_job(workdir))


@_counterpart_of(job_status.get_trial_inputs)
def get_trial_inputs(workdir: Workdir, trial_num: int) -> str:
    return dist_report.describe_trial_inputs(_load_job(workdir), trial_num)


@_counterpart_of(job_status.get_input_outliers)
def get_input_outliers(
    workdir: Workdir, distribution: str, min_sigma: float = 2.0, count: int = 15
) -> str:
    return dist_report.describe_input_outliers(
        _load_job(workdir), distribution, min_sigma, count
    )


@_counterpart_of(job_status.get_metric_results)
def get_metric_results(
    workdir: Workdir, metric: str = "", value: float | None = None
) -> str:
    return metric_report.describe_metrics(_load_job(workdir), metric, value)


@_counterpart_of(job_status.get_correlations)
def get_correlations(workdir: Workdir, name: str = "", count: int = 5) -> str:
    return metric_report.describe_correlations(_load_job(workdir), name, count)
