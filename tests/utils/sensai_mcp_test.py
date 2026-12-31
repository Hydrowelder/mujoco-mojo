# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for `sensai/mcp_server.py`, SensAI's docs and job tools served over MCP, called through the SDK's in-memory client."""

import asyncio
import importlib
import pkgutil
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from mcp.client import Client
from mcp_types import CallToolResult, TextContent, Tool
from pydantic_ai import Agent, FunctionToolset

from mujoco_mojo.utils.sensai import agents
from mujoco_mojo.utils.sensai.agents.job_status import job_status_agent
from mujoco_mojo.utils.sensai.mcp_server import server
from mujoco_mojo.utils.statusing import (
    JOB_STATUS_FNAME,
    TRIAL_STATUS_FNAME,
    Completion,
    ExecutionMode,
    JobStatus,
    JobType,
    StepStatus,
    TrialStatus,
)

pytestmark = pytest.mark.usefixtures("default_statistics")

_HAND_OFF = "hands a request to a specialist, and an MCP client picks the tools itself"
_BROWSER_SIGNALS = "reads the signal list the browser sends"
_BROWSER_PLOT = "reads or changes the plot open in the browser"
_BROWSER_LAB = "reads or changes the lab open in the browser"

LEFT_OUT = {
    "ask_column_manifest_agent": _HAND_OFF,
    "ask_docs_agent": _HAND_OFF,
    "ask_job_status_agent": _HAND_OFF,
    "ask_lab_agent": _HAND_OFF,
    "ask_plot_config_agent": _HAND_OFF,
    "add_nodes": _BROWSER_LAB,
    "inspect_lab": _BROWSER_LAB,
    "name_lab": _BROWSER_LAB,
    "propose_move": _BROWSER_LAB,
    "describe_operations": "only helps with changing a lab",
    "edit_nodes": _BROWSER_LAB,
    "remove_nodes": _BROWSER_LAB,
    "start_new_lab": _BROWSER_LAB,
    "make_template": _BROWSER_LAB,
    "copy_lab": _BROWSER_LAB,
    "get_available_signals": _BROWSER_SIGNALS,
    "get_quat_signals": _BROWSER_SIGNALS,
    "get_rotatable_signals": _BROWSER_SIGNALS,
    "find_signals": _BROWSER_SIGNALS,
    "find_variables": "reads the trial open in the browser, to build a lab with",
    "add_signals": _BROWSER_PLOT,
    "describe_filters": "only helps with changing the plot",
    "edit_plot_config": _BROWSER_PLOT,
    "edit_signal": _BROWSER_PLOT,
    "get_trendify_script": _BROWSER_PLOT,
    "list_saved_plot_configs": "there is no tool here that uses a profile",
    "load_plot_config": _BROWSER_PLOT,
    "remove_signals": _BROWSER_PLOT,
    "set_versus": _BROWSER_PLOT,
}
"""The SensAI tools the MCP server does not offer on purpose, each with why."""


def listed_tools() -> dict[str, Tool]:
    async def run() -> list[Tool]:
        async with Client(server) as client:
            return (await client.list_tools()).tools

    return {tool.name: tool for tool in asyncio.run(run())}


def call(name: str, **arguments: Any) -> CallToolResult:
    async def run() -> CallToolResult:
        async with Client(server) as client:
            return await client.call_tool(name, arguments)

    return asyncio.run(run())


def text_of(result: CallToolResult) -> str:
    return "\n".join(
        part.text for part in result.content if isinstance(part, TextContent)
    )


def agent_tools(agent: Agent[Any, Any]) -> dict[str, dict[str, Any]]:
    """The parameters of each of an agent's tools, as the schema its model is given."""
    return {
        name: tool.function_schema.json_schema
        for toolset in agent.toolsets
        if isinstance(toolset, FunctionToolset)
        for name, tool in toolset.tools.items()
    }


def sensai_tools() -> set[str]:
    """The name of every tool of every SensAI agent, found by going through the agent modules so that a new agent is not missed."""
    return {
        name
        for module in pkgutil.iter_modules(agents.__path__)
        for value in vars(
            importlib.import_module(f"{agents.__name__}.{module.name}")
        ).values()
        if isinstance(value, Agent)
        for name in agent_tools(value)
    }


def write_job(workdir: Path, n_trial: int = 2) -> JobStatus:
    job = JobStatus(
        job_type=JobType.MONTE_CARLO,
        execution_mode=ExecutionMode.LOCAL,
        workdir=workdir,
        n_proc=1,
        padding_style="02",
        seed=7,
        generator=("generate", None, None),
        runtime=("runtime", None, None),
        objective=("objective", None, None),
        trial_nums=list(range(n_trial)),
    )
    job.dump_to_path(workdir / JOB_STATUS_FNAME)
    return job


def finish(job: JobStatus, workdir: Path, trial_num: int) -> None:
    """Writes the status file of a trial that succeeded into `workdir`."""
    started = datetime.now(UTC)
    folder = workdir / "trials" / job.trial_num_to_path(trial_num).name
    folder.mkdir(parents=True, exist_ok=True)
    status = TrialStatus(
        trial_num=trial_num,
        completion=Completion.SUCCESS,
        step="solving",
        pending=StepStatus(started=started, elapsed=0.0),
        generating=StepStatus(started=started, elapsed=1.0),
        solving=StepStatus(started=started, elapsed=2.0),
    )
    (folder / TRIAL_STATUS_FNAME).write_text(status.model_dump_json())


class TestTheToolsOffered:
    def test_every_sensai_tool_is_offered_or_left_out_on_purpose(self) -> None:
        assert set(listed_tools()) == sensai_tools() - set(LEFT_OUT)

    def test_every_tool_left_out_still_exists(self) -> None:
        assert set(LEFT_OUT) <= sensai_tools()

    @pytest.mark.parametrize("name", sorted(agent_tools(job_status_agent)))
    def test_a_job_tool_takes_what_the_agents_does_and_the_workdir(
        self, name: str
    ) -> None:
        offered = listed_tools()[name].input_schema
        original = agent_tools(job_status_agent)[name]

        properties = dict(offered["properties"])
        assert "workdir" in properties
        del properties["workdir"]
        assert set(properties) == set(original["properties"])
        for parameter, schema in properties.items():
            assert schema.get("default") == original["properties"][parameter].get(
                "default"
            ), parameter
        assert set(offered["required"]) == {"workdir", *original.get("required", [])}

    def test_no_description_speaks_of_the_run_context(self) -> None:
        for tool in listed_tools().values():
            assert tool.description
            assert "ctx" not in tool.description, tool.name

    def test_the_arguments_are_still_described(self) -> None:
        description = listed_tools()["get_metric_results"].description
        assert description is not None
        assert "touchdown_speed" in description


class TestCallingATool:
    def test_a_job_tool_reads_the_job_as_it_is_now(self, tmp_path: Path) -> None:
        job = write_job(tmp_path)
        before = text_of(call("get_trial_breakdown", workdir=str(tmp_path)))

        finish(job, tmp_path, 0)
        after = text_of(call("get_trial_breakdown", workdir=str(tmp_path)))

        assert before != after

    def test_nothing_is_written_to_the_job(self, tmp_path: Path) -> None:
        job = write_job(tmp_path)
        finish(job, tmp_path, 0)
        status_file = tmp_path / JOB_STATUS_FNAME
        written = status_file.read_bytes()

        call("get_job_summary", workdir=str(tmp_path))

        assert status_file.read_bytes() == written

    def test_a_copied_job_is_read_from_where_it_is(self, tmp_path: Path) -> None:
        ran_in = tmp_path / "ran_in"
        copy = tmp_path / "copy"
        ran_in.mkdir()
        copy.mkdir()
        job = write_job(ran_in)
        (copy / JOB_STATUS_FNAME).write_bytes((ran_in / JOB_STATUS_FNAME).read_bytes())
        finish(job, copy, 1)

        result = call("get_trial_details", workdir=str(copy), trial_num=1)

        assert "success" in text_of(result).lower()

    def test_a_folder_with_no_job_is_an_error_that_says_why(
        self, tmp_path: Path
    ) -> None:
        result = call("get_job_summary", workdir=str(tmp_path))

        assert result.is_error
        assert str(tmp_path / JOB_STATUS_FNAME) in text_of(result)

    def test_a_docs_tool_answers_in_plain_text(self) -> None:
        result = call("search_docs", query="submit a job to SLURM")

        assert not result.is_error
        assert result.structured_content is None
        assert "running-jobs" in text_of(result)
