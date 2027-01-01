# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for how the SensAI agents change the plot: the plot-config agent's tools, and the chat route that sends the browser an updated config only when the plot really changed.

No real model is called. A scripted `FunctionModel` plays the part of the model, calling the tools a model would, so these check what the server does with each call.
"""

import asyncio
import itertools
import json
import logging
from collections.abc import AsyncIterator, Callable, Iterable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any, ClassVar

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import BaseModel
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai import ModelAPIError
from pydantic_ai.exceptions import ModelHTTPError, ModelUnavailableError
from pydantic_ai.models import Model
from pydantic_ai.models.fallback import FallbackModel
from pydantic_ai.models.function import (
    AgentInfo,
    DeltaToolCall,
    DeltaToolCalls,
    FunctionModel,
)
from starlette.types import ASGIApp, Message, Scope

import mujoco_mojo as mojo
from mujoco_mojo import MojoModel
from mujoco_mojo.stochas import DistName, NormalDistribution
from mujoco_mojo.settings import (
    DEFAULT_MAX_REQUESTS,
    DEFAULT_MAX_VERSUS_TRIALS,
    SensAIFeatures,
    SensAISettings,
)
from mujoco_mojo.utils.dataframe import ColumnManifest
from mujoco_mojo.utils.defaults import (
    NAMED_VALUES_FNAME,
    STOCHAS_DIR_NAME,
    STOCHAS_DISTS_FNAME,
)
from mujoco_mojo.utils.signal_metadata import ColumnMetadata
from mujoco_mojo.utils.layers.dojo.plot_config import (
    PLOT_COLORS,
    PlotConfig,
    VersusState,
)
from mujoco_mojo.utils import chat_store
from mujoco_mojo.utils.layers.dojo.routers import mosaic
from mujoco_mojo.utils.layers.dojo.routers import sensai as sensai_router
from mujoco_mojo.utils.sensai.agents import plot_config as plot_agent_module
from mujoco_mojo.utils.sensai.agents.chat import chat_agent
from mujoco_mojo.utils.sensai.agents.column_manifest import column_manifest_agent
from mujoco_mojo.utils.sensai.agents.docs import docs_agent
from mujoco_mojo.utils.sensai.agents.job_status import job_status_agent
from mujoco_mojo.utils.sensai.agents.plot_config import plot_config_agent
from mujoco_mojo.utils.sensai.deps import SensAIDeps
from mujoco_mojo.utils.sensai.tools import job_report
from mujoco_mojo.utils.sensai.tools.tour import PageControl
from mujoco_mojo.utils.statusing import (
    Completion,
    ExecutionMode,
    JobStatus,
    JobType,
    RequirementResult,
    StepStatus,
    TrialStatus,
)


COLUMNS = [
    "time",
    "Bodies/box1/xpos:x",
    "Bodies/box1/xvelr:y",
    "Bodies/box2/xpos:x",
    "Bodies/box2/xvelr:y",
]
SIGNAL = "Bodies/box1/xvelr:y"
UNIT_FILTER = {
    "type": "unit",
    "enabled": True,
    "fromUnit": "rad/s",
    "toUnit": "deg/s",
}

Step = Callable[[list[ModelMessage]], ModelResponse]


def call(tool: str, **args: Any) -> Step:
    """A model step that calls one tool. A hand-off takes a message as not asking how unless `asks_how` says otherwise."""
    if tool.startswith("ask_"):
        args.setdefault("asks_how", False)
    return lambda _messages: ModelResponse(parts=[ToolCallPart(tool, args)])


def say(text: str) -> Step:
    """A model step that answers in text."""
    return lambda _messages: ModelResponse(parts=[TextPart(text)])


def make_config() -> PlotConfig:
    return PlotConfig.model_validate(
        {
            "yAxes": {SIGNAL: {"color": "#00bc7d", "filters": [UNIT_FILTER]}},
            "title": "Velocity",
        }
    )


def make_two() -> PlotConfig:
    """The config with a second signal plotted next to the first."""
    return PlotConfig.model_validate(
        {
            "yAxes": {
                SIGNAL: {"color": "#00bc7d", "filters": [UNIT_FILTER]},
                "Bodies/box1/xpos:x": {"color": "#3080ff"},
            },
            "title": "Velocity",
        }
    )


def instructions(messages: list[ModelMessage]) -> str:
    """The instructions the model was sent with its latest request, which is where the plot agent shows it the plot."""
    last = messages[-1]
    assert isinstance(last, ModelRequest)
    return last.instructions or ""


def plot_shown(messages: list[ModelMessage]) -> dict[str, Any]:
    """The plot the model was shown with its latest request."""
    text = instructions(messages)
    assert text.startswith("The plot right now:\n"), text
    return json.loads(text.split("\n", 1)[1])


def make_job(
    workdir: Path,
    trials: dict[int, tuple[float, Completion]],
    n_trial: int | None = None,
) -> JobStatus:
    """A job whose finished trials took the given seconds and ended as given, with `n_trial` expected in all."""
    job = JobStatus(
        job_type=JobType.MONTE_CARLO,
        execution_mode=ExecutionMode.LOCAL,
        workdir=workdir,
        n_proc=1,
        padding_style="02",
        seed=0,
        generator=("generate", None, None),
        runtime=("runtime", None, None),
        objective=("objective", None, None),
        trial_nums=list(range(len(trials) if n_trial is None else n_trial)),
    )
    for trial_num, (seconds, completion) in trials.items():
        job.update_trial(
            TrialStatus(
                trial_num=trial_num,
                completion=completion,
                solving=StepStatus(elapsed=seconds),
            ),
            save=False,
        )
    return job


def make_deps(
    config: PlotConfig | None,
    columns: list[str] | None = None,
    job: JobStatus | None = None,
    versus: VersusState | None = None,
    max_versus_trials: int = DEFAULT_MAX_VERSUS_TRIALS,
    metadata: dict[str, ColumnMetadata] | None = None,
) -> SensAIDeps:
    manifest: ColumnManifest = {
        "all": COLUMNS if columns is None else columns,
        "rotatable_vectors": [],
        "available_quats": [],
        "column_metadata": metadata or {},
    }
    return SensAIDeps(
        job_status=job,
        column_manifest=manifest,
        current_plot_config=config,
        versus=versus,
        max_versus_trials=max_versus_trials,
    )


def tool_results(messages: list[ModelMessage]) -> list[Any]:
    """The tool results and retry notes the model was just sent, in order."""
    last = messages[-1]
    assert isinstance(last, ModelRequest)
    # a refusal reaches the model as a "retry-prompt" part in older pydantic-ai and as a
    # tool return marked retried in newer, so the part kind is read instead of a class
    return [
        part.content
        for part in last.parts
        if isinstance(part, ToolReturnPart) or part.part_kind == "retry-prompt"
    ]


def scripted(*steps: Step) -> FunctionModel:
    remaining = iter(steps)

    def function(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        return next(remaining)(messages)

    return FunctionModel(function)


def run_plot_agent(model: FunctionModel, deps: SensAIDeps) -> str:
    # asyncio.run closes its loop; the agent's run_sync leaves one open, whose
    # warning then lands in whichever test is running when it is collected
    return asyncio.run(plot_config_agent.run("do it", model=model, deps=deps)).output


def run_job_agent(model: FunctionModel, deps: SensAIDeps) -> str:
    return asyncio.run(job_status_agent.run("do it", model=model, deps=deps)).output


JOB_TOOLS = (
    "get_job_summary",
    "get_running_trials",
    "get_recent_trials",
    "get_trials_by_duration",
    "get_trial_scores",
    "get_duration_statistics",
    "get_completion_timeline",
    "get_requirement_results",
    "get_errored_trials",
    "get_trial_log",
    "get_trial_breakdown",
    "get_trial_details",
    "compare_trials",
    "get_job_configuration",
    "get_input_distributions",
    "get_trial_inputs",
    "get_input_outliers",
    "get_metric_results",
    "get_correlations",
)
NO_JOB = "No job is currently loaded."
NOW = datetime(2026, 3, 1, 12, 0, 0, tzinfo=UTC)
"""The clock the job agent's tools read in these tests."""


# the draws of `wind`, a normal input with mu 10 and sigma 1: trials 1 and 3 are 2.5 and
# 2.6 standard deviations out
WIND_DRAWS = {0: 10.0, 1: 12.5, 2: 10.2, 3: 7.4, 4: 9.9, 5: 10.1}


def write_inputs(job: JobStatus, draws: dict[int, float]) -> None:
    """Saves the normal input `wind` and what each trial in `draws` drew of it, where the Dojo's distributions panel and SensAI read them."""
    model = MojoModel()
    model.sample_dist(
        NormalDistribution(
            name=DistName("wind"), nominal=10.0, mu=10.0, sigma=1.0, category="env"
        )
    )
    folder = job.workdir / STOCHAS_DIR_NAME
    folder.mkdir(exist_ok=True)
    (folder / STOCHAS_DISTS_FNAME).write_text(model.dists.model_dump_json())
    for trial, value in draws.items():
        trial_dir = job.trial_num_to_path(trial)
        trial_dir.mkdir(parents=True, exist_ok=True)
        (trial_dir / NAMED_VALUES_FNAME).write_text(
            json.dumps({"wind": {"stored_value": [value]}})
        )


class TestJobAgent:
    """The job agent answers from what its tools work out, and says it in words: the chat agent sees only the agent's output, so its tool results have to be in it."""

    @staticmethod
    def ask(deps: SensAIDeps, tool: str, **args: Any) -> str:
        """What one tool returned to the model."""
        seen: list[Any] = []

        def finish(messages: list[ModelMessage]) -> ModelResponse:
            seen.extend(tool_results(messages))
            return say("done")(messages)

        run_job_agent(scripted(call(tool, **args), finish), deps)
        return str(seen[0])

    @pytest.fixture(autouse=True)
    def clock(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(job_report, "now", lambda: NOW)

    def job(self, tmp_path: Path) -> JobStatus:
        return make_job(
            tmp_path,
            {
                0: (4.0, Completion.SUCCESS),
                1: (9.5, Completion.ERROR),
                2: (1.25, Completion.FAILURE),
            },
            n_trial=5,
        )

    def running_job(self, tmp_path: Path) -> JobStatus:
        """Trial 0 finished, trial 3 began generating 90 seconds ago, trial 4 is solving, 1 and 2 wait."""
        job = make_job(tmp_path, {0: (4.0, Completion.SUCCESS)}, n_trial=5)
        job.update_trial(
            TrialStatus(
                trial_num=3,
                generating=StepStatus(started=NOW - timedelta(seconds=90)),
            ),
            save=False,
        )
        job.update_trial(
            TrialStatus(
                trial_num=4,
                step="solving",
                generating=StepStatus(
                    started=NOW - timedelta(seconds=40), elapsed=10.0
                ),
                solving=StepStatus(started=NOW - timedelta(seconds=30)),
            ),
            save=False,
        )
        return job

    def test_it_offers_a_tool_for_each_question_and_no_other(self) -> None:
        tools, _prompt = self.offered()

        assert set(tools) == set(JOB_TOOLS)

    @pytest.mark.parametrize(
        ("tool", "args"),
        [
            ("get_job_summary", {}),
            ("get_running_trials", {}),
            ("get_recent_trials", {"count": 3}),
            ("get_trials_by_duration", {"count": 3}),
            ("get_duration_statistics", {}),
            ("get_completion_timeline", {}),
            ("get_requirement_results", {"requirement": "x"}),
            ("get_errored_trials", {}),
            ("get_trial_log", {"trial_num": 1}),
            ("get_trial_breakdown", {}),
            ("get_trial_details", {"trial_num": 1}),
            ("compare_trials", {"trial_nums": [1, 2]}),
            ("get_job_configuration", {}),
            ("get_input_distributions", {}),
            ("get_trial_inputs", {"trial_num": 1}),
            ("get_input_outliers", {"distribution": "wind"}),
            ("get_metric_results", {}),
            ("get_correlations", {}),
        ],
    )
    def test_every_tool_says_so_when_no_job_is_loaded(
        self, tool: str, args: dict[str, Any]
    ) -> None:
        assert self.ask(make_deps(None), tool, **args) == NO_JOB

    def inputs_deps(self, tmp_path: Path) -> SensAIDeps:
        job = make_job(tmp_path, {}, n_trial=len(WIND_DRAWS))
        write_inputs(job, WIND_DRAWS)
        return make_deps(None, job=job)

    def test_the_inputs_the_trials_were_sampled_from_are_described(
        self, tmp_path: Path
    ) -> None:
        text = self.ask(self.inputs_deps(tmp_path), "get_input_distributions")

        assert "wind (normal)" in text
        assert "category env" in text
        assert "mu=10" in text
        assert "sigma=1" in text

    def test_one_trials_draws_come_with_their_distance_from_the_mean(
        self, tmp_path: Path
    ) -> None:
        text = self.ask(self.inputs_deps(tmp_path), "get_trial_inputs", trial_num=1)

        assert "12.5" in text
        assert "+2.50 standard deviations from the mean" in text

    def test_the_trials_that_drew_an_input_far_out_come_back_in_one_call(
        self, tmp_path: Path
    ) -> None:
        text = self.ask(
            self.inputs_deps(tmp_path),
            "get_input_outliers",
            distribution="wind",
            min_sigma=2,
        )

        assert "2 of 6 trials drew it 2 or more standard deviations" in text
        assert text.index("trial 3:") < text.index("trial 1:")
        assert "All of them: 1, 3." in text

    def test_the_answer_is_the_text_the_model_wrote(self, tmp_path: Path) -> None:
        output = run_job_agent(
            scripted(call("get_job_summary"), say("Trial 1 was slowest at 9.50s.")),
            make_deps(None, job=self.job(tmp_path)),
        )

        assert output == "Trial 1 was slowest at 9.50s."

    def test_the_chat_agent_is_handed_that_answer_and_not_the_job_status(
        self, tmp_path: Path
    ) -> None:
        """The job agent's output used to be the whole `JobStatus`, so what its tools found (the ranking, say) never reached the chat agent, which then asked again until the request limit."""
        handed: list[Any] = []

        def look(messages: list[ModelMessage]) -> ModelResponse:
            handed.extend(tool_results(messages))
            return say("Trial 0 was the slowest.")(messages)

        model = TestChatRoute.router_model(
            [call("ask_job_status_agent", request="which trial took longest?"), look],
            [
                call("get_trials_by_duration", count=1),
                say("Trial 0 took the longest: 4.00s."),
            ],
        )

        asyncio.run(
            chat_agent.run(
                "which trial took longest?",
                model=model,
                deps=make_deps(None, job=self.job(tmp_path)),
            )
        )

        assert handed == ["Trial 0 took the longest: 4.00s."]

    def test_the_model_gets_the_tools_result_to_write_its_answer_from(
        self, tmp_path: Path
    ) -> None:
        seen: list[Any] = []

        def finish(messages: list[ModelMessage]) -> ModelResponse:
            seen.extend(tool_results(messages))
            return say("done")(messages)

        run_job_agent(
            scripted(call("get_errored_trials"), finish),
            make_deps(None, job=self.job(tmp_path)),
        )

        assert "1 trials errored: 1." in seen[0]

    class TestDurations:
        """The question that ran the model into the request limit was which trial took the longest: the only per-trial tool took one trial number at a time, so it would have had to look at all of them."""

        @staticmethod
        def ranked(job: JobStatus, **args: Any) -> list[str]:
            return TestJobAgent.ask(
                make_deps(None, job=job), "get_trials_by_duration", **args
            ).splitlines()

        def test_the_longest_completed_trials_come_first(self, tmp_path: Path) -> None:
            job = TestJobAgent().job(tmp_path)

            assert self.ranked(job, count=2) == [
                "Longest 2 of 2 completed trials:",
                "  Trial 0: 4.00s (success)",
                "  Trial 2: 1.25s (failure)",
            ]

        def test_an_errored_trial_is_left_out_unless_it_is_asked_for(
            self, tmp_path: Path
        ) -> None:
            job = TestJobAgent().job(tmp_path)

            assert "Trial 1" not in "\n".join(self.ranked(job, count=10))
            assert self.ranked(job, outcome="error") == [
                "Longest 1 of 1 errored trials:",
                "  Trial 1: 9.50s (error)",
            ]

        def test_the_shortest_can_be_asked_for_instead(self, tmp_path: Path) -> None:
            job = TestJobAgent().job(tmp_path)

            assert self.ranked(job, count=1, longest=False) == [
                "Shortest 1 of 2 completed trials:",
                "  Trial 2: 1.25s (failure)",
            ]

        def test_an_outcome_that_is_not_one_of_the_four_is_sent_back_to_the_model(
            self, tmp_path: Path
        ) -> None:
            """The model is told which values there are and asked again, and no ranking is made."""
            job = TestJobAgent().job(tmp_path)

            note = TestJobAgent.ask(
                make_deps(None, job=job), "get_trials_by_duration", outcome="slowest"
            )

            assert "outcome" in note
            assert "Trial" not in note
            for allowed in ("completed", "success", "failure", "error"):
                assert allowed in note

        def test_a_running_trial_is_not_ranked_even_with_time_logged(
            self, tmp_path: Path
        ) -> None:
            """A running trial has some time recorded but has not taken that long yet, so ranking it would name the wrong trial as the slowest."""
            job = make_job(
                tmp_path,
                {0: (3.0, Completion.SUCCESS), 1: (99.0, Completion.INCOMPLETE)},
            )

            assert self.ranked(job, count=5) == [
                "Longest 1 of 1 completed trials:",
                "  Trial 0: 3.00s (success)",
            ]

        def test_it_says_so_when_nothing_has_finished(self, tmp_path: Path) -> None:
            job = make_job(tmp_path, {}, n_trial=3)

            assert "No completed trial has finished yet" in "\n".join(self.ranked(job))

    def test_the_running_trials_are_told_with_their_step_and_how_long(
        self, tmp_path: Path
    ) -> None:
        text = self.ask(
            make_deps(None, job=self.running_job(tmp_path)), "get_running_trials"
        )

        assert text.splitlines() == [
            "Running now: 2 of 5 trials (2 waiting to start, 1 finished). Longest running first:",
            "  Trial 3: generating for 90.00s (1m 30s), running 90.00s (1m 30s) in all",
            "  Trial 4: solving for 30.00s, running 40.00s in all",
        ]

    def test_one_trial_is_told_with_how_long_it_has_run(self, tmp_path: Path) -> None:
        text = self.ask(
            make_deps(None, job=self.running_job(tmp_path)),
            "get_trial_details",
            trial_num=4,
        )

        assert "  running for 40.00s so far, in solving for 30.00s" in text

    def test_the_breakdown_separates_running_from_waiting(self, tmp_path: Path) -> None:
        text = self.ask(
            make_deps(None, job=self.running_job(tmp_path)), "get_trial_breakdown"
        )

        assert "Running (2): 3-4" in text
        assert "Waiting to start (2): 1-2" in text

    def test_the_summary_counts_the_running_trials(self, tmp_path: Path) -> None:
        text = self.ask(
            make_deps(None, job=self.running_job(tmp_path)), "get_job_summary"
        )

        assert "Running now: 2" in text
        assert "Waiting to start: 2" in text

    def test_a_requirement_can_be_looked_into_by_name(self, tmp_path: Path) -> None:
        job = make_job(tmp_path, {}, n_trial=2)
        job.update_trial(
            TrialStatus(
                trial_num=0,
                completion=Completion.FAILURE,
                requirements=[
                    RequirementResult(name="speed", passed=False, message="too fast")
                ],
            ),
            save=False,
        )

        everything = self.ask(make_deps(None, job=job), "get_requirement_results")
        one = self.ask(
            make_deps(None, job=job), "get_requirement_results", requirement="speed"
        )

        assert "speed: failed in 1 of 1 trials" in everything
        assert "  too fast" in one

    def test_a_probability_is_taken_in_percent(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        job = make_job(tmp_path, {}, n_trial=2)
        job.update_trial(
            TrialStatus(
                trial_num=0,
                completion=Completion.SUCCESS,
                requirements=[RequirementResult(name="speed", passed=True, message="")],
            ),
            save=False,
        )
        asked: list[tuple[Any, ...]] = []

        def described(job: JobStatus, *args: Any) -> str:
            asked.append(args)
            return "judged"

        monkeypatch.setattr(job_report, "describe_requirements", described)

        self.ask(
            make_deps(None, job=job),
            "get_requirement_results",
            probability=99.73,
            confidence=90,
        )

        ((_, probability, confidence, errors_fail, allowed_failures),) = asked
        assert (probability, confidence) == (pytest.approx(0.9973), 0.9)
        assert errors_fail is False
        assert allowed_failures is None

    def test_the_configuration_is_told(self, tmp_path: Path) -> None:
        text = self.ask(
            make_deps(None, job=self.job(tmp_path)), "get_job_configuration"
        )

        assert "Seed: 0" in text
        assert f"Working folder: {tmp_path}" in text

    def test_the_statistics_are_told(self, tmp_path: Path) -> None:
        text = self.ask(
            make_deps(None, job=self.job(tmp_path)), "get_duration_statistics"
        )

        assert text.startswith("2 completed trials")

    def logged_job(self, tmp_path: Path) -> JobStatus:
        """Three finished trials: 0 succeeded, 1 errored (with a log that says why), 2 missed a requirement."""
        job = make_job(tmp_path, {}, n_trial=4)
        job.start_time = NOW - timedelta(seconds=100)
        for trial_num, began, took, completion, requirements in (
            (0, 100, 40.0, Completion.SUCCESS, []),
            (1, 80, 30.0, Completion.ERROR, []),
            (
                2,
                60,
                3.0,
                Completion.FAILURE,
                [RequirementResult(name="speed", passed=False, message="too fast")],
            ),
        ):
            job.update_trial(
                TrialStatus(
                    trial_num=trial_num,
                    completion=completion,
                    step="solving",
                    solving=StepStatus(
                        started=NOW - timedelta(seconds=began), elapsed=took
                    ),
                    requirements=requirements,
                ),
                save=False,
            )
        folder = job.trial_num_to_path(1)
        folder.mkdir(parents=True)
        entry = {
            "timestamp": (NOW - timedelta(seconds=55)).timestamp() * 1000,
            "level": "ERROR",
            "message": "Trial 1 failed with the following error: bad mass\n"
            "Traceback (most recent call last):\n"
            "ValueError: bad mass",
        }
        (folder / "mojo.log").write_text(json.dumps(entry) + "\n")
        return job

    def test_the_most_recent_trials_are_told_with_why_they_failed(
        self, tmp_path: Path
    ) -> None:
        text = self.ask(
            make_deps(None, job=self.logged_job(tmp_path)), "get_recent_trials", count=3
        )

        assert text.splitlines() == [
            "Most recent 3 of 3 trials, newest first:",
            "  Trial 1: error, finished 50.00s ago, took 30.00s, ValueError: bad mass",
            "  Trial 2: failure, finished 57.00s ago, took 3.00s, missed speed",
            "  Trial 0: success, finished 60.00s (1m 0s) ago, took 40.00s",
        ]

    def test_only_the_recent_errors_can_be_asked_for(self, tmp_path: Path) -> None:
        text = self.ask(
            make_deps(None, job=self.logged_job(tmp_path)),
            "get_recent_trials",
            outcome="error",
        )

        assert (
            text.splitlines()[0] == "Most recent 1 of 1 errored trials, newest first:"
        )

    def test_the_timeline_is_told(self, tmp_path: Path) -> None:
        text = self.ask(
            make_deps(None, job=self.logged_job(tmp_path)), "get_completion_timeline"
        )

        assert text.splitlines()[0] == (
            "3 trials finished in the 50.00s the job has run, in 8 slices of 6s:"
        )

    def test_a_trials_log_is_told(self, tmp_path: Path) -> None:
        text = self.ask(
            make_deps(None, job=self.logged_job(tmp_path)),
            "get_trial_log",
            trial_num=1,
            level="error",
        )

        assert text.splitlines()[0] == (
            "Last 1 of 1 error-or-worse log entries of trial 1, oldest first:"
        )
        assert "ValueError: bad mass" in text

    def test_trials_are_compared(self, tmp_path: Path) -> None:
        text = self.ask(
            make_deps(None, job=self.logged_job(tmp_path)),
            "compare_trials",
            trial_nums=[0, 2],
        )

        assert text.splitlines()[:2] == [
            "Comparing trials 0, 2:",
            "  outcome: trial 0 success, trial 2 failure",
        ]

    def test_the_errored_trials_and_one_errored_trial_give_what_the_log_says(
        self, tmp_path: Path
    ) -> None:
        deps = make_deps(None, job=self.logged_job(tmp_path))

        errored = self.ask(deps, "get_errored_trials")
        details = self.ask(deps, "get_trial_details", trial_num=1)

        assert "  ValueError: bad mass: trial 1, broke while solving" in errored
        assert "  broke while solving: ValueError: bad mass" in details

    @staticmethod
    def offered() -> tuple[dict[str, Any], str]:
        """The tools the model is offered, each with its parameters' schemas, and the system prompt."""
        tools: dict[str, Any] = {}
        prompt: list[str] = []

        def look(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            for tool in info.function_tools:
                tools[tool.name] = tool.parameters_json_schema["properties"]
            first = messages[0]
            assert isinstance(first, ModelRequest)
            prompt.extend(
                str(part.content)
                for part in first.parts
                if part.part_kind == "system-prompt"
            )
            return ModelResponse(parts=[TextPart("ok")])

        run_job_agent(FunctionModel(look), make_deps(None))
        return tools, "\n".join(prompt)

    def test_every_parameter_says_what_to_send_and_a_text_or_number_one_gives_an_example(
        self,
    ) -> None:
        tools, _prompt = self.offered()

        for name, parameters in tools.items():
            for parameter, schema in parameters.items():
                assert schema.get("description"), (name, parameter)
                if schema.get("type") != "boolean":
                    assert "such as" in schema["description"], (name, parameter)

    def test_the_outcome_parameters_offer_the_five_outcomes(self) -> None:
        tools, _prompt = self.offered()

        for tool in ("get_trials_by_duration", "get_recent_trials"):
            schema = tools[tool]["outcome"]
            assert set(schema["enum"]) == {
                "any",
                "completed",
                "success",
                "failure",
                "error",
            }, tool

    def test_the_log_level_parameter_offers_its_three_levels(self) -> None:
        tools, _prompt = self.offered()

        assert set(tools["get_trial_log"]["level"]["enum"]) == {
            "any",
            "warning",
            "error",
        }

    def test_the_prompt_shows_a_call_of_every_tool(self) -> None:
        _tools, prompt = self.offered()

        for name in JOB_TOOLS:
            assert f"{name}(" in prompt, name

    def test_the_prompt_points_at_the_ranking_for_slowest_and_fastest(self) -> None:
        _tools, prompt = self.offered()

        assert "call get_trials_by_duration once" in prompt
        assert "do not look at trials one at a time" in prompt

    def test_the_prompt_sends_the_model_to_the_logs_for_why_a_trial_errored(
        self,
    ) -> None:
        """The status files keep that a trial errored, not the exception, but the trial's log has it, so the model is told to read that and not to make a cause up when there is none."""
        _tools, prompt = self.offered()

        assert "use get_errored_trials, which reads each trial's log" in prompt
        assert "get_trial_log for the log of one trial" in prompt
        assert "do not invent a cause" in prompt

    def test_the_prompt_says_to_compare_chosen_trials_with_one_call(self) -> None:
        _tools, prompt = self.offered()

        assert "call compare_trials once with all their numbers" in prompt

    def test_the_prompt_is_one_paragraph_per_rule_without_stray_backslashes(
        self,
    ) -> None:
        """The prompt's line continuations are written in a Python string, where a doubled backslash would be sent to the model as one."""
        _tools, prompt = self.offered()

        assert "\\" not in prompt


def run_docs_agent(model: FunctionModel) -> str:
    return asyncio.run(docs_agent.run("do it", model=model)).output


class TestDocsAgent:
    """The agent that answers "how do I use Mojo" from the docs that ship with the package."""

    @staticmethod
    def results(*calls: Step) -> list[Any]:
        """What each of the tool calls returned, in order."""
        seen: list[Any] = []

        def collecting(step: Step) -> Step:
            def run(messages: list[ModelMessage]) -> ModelResponse:
                seen.extend(tool_results(messages))
                return step(messages)

            return run

        run_docs_agent(
            scripted(
                calls[0], *[collecting(c) for c in calls[1:]], collecting(say("done"))
            )
        )
        return seen

    def test_a_search_lists_the_matches_with_their_path_section_and_link(self) -> None:
        seen = self.results(call("search_docs", query="submit a job to SLURM"))

        text = str(seen[0])
        assert text.startswith(
            "1. user-guides/workflow/running-jobs/running-jobs.md | Running Jobs"
        )
        assert (
            "https://hydrowelder.github.io/mujoco-mojo/user-guides/workflow/running-jobs/running-jobs/"
            in text
        )

    def test_a_search_shows_the_text_of_its_best_matches(self) -> None:
        seen = self.results(call("search_docs", query="submit a job to SLURM"))

        text = str(seen[0])
        assert "--- Text of 1: Running Jobs" in text
        assert "--- Text of 2:" in text
        assert "--- Text of 3:" not in text

    def test_the_tools_are_turned_off_once_the_lookups_are_spent(self) -> None:
        choices: list[str | None] = []

        def search(_messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            choice = (info.model_settings or {}).get("tool_choice")
            choices.append(choice if isinstance(choice, str) else None)
            if choice == "none":
                return ModelResponse(parts=[TextPart("done")])
            return ModelResponse(
                parts=[ToolCallPart("search_docs", {"query": "slurm"})]
            )

        assert run_docs_agent(FunctionModel(search)) == "done"
        assert choices == [None, None, None, "none"]

    def test_a_search_that_matches_nothing_says_so_and_points_at_the_list(self) -> None:
        seen = self.results(call("search_docs", query="zzzqqq"))

        assert "Nothing in the docs matches" in str(seen[0])

    def test_a_page_is_read_with_its_link_on_top(self) -> None:
        seen = self.results(
            call("read_docs", path="features/pose-context/pose-context.md")
        )

        assert str(seen[0]).startswith(
            "Pose Context (https://hydrowelder.github.io/mujoco-mojo/user-guides/features/pose-context/pose-context/)"
        )

    def test_a_section_of_a_page_can_be_read(self) -> None:
        seen = self.results(
            call(
                "read_docs",
                path="workflow/runtime-script.md",
                section="Video Recording",
            )
        )

        assert str(seen[0]).startswith("Runtime Script > Video Recording (")

    def test_a_path_that_is_not_a_page_is_answered_with_the_pages_not_an_error(
        self,
    ) -> None:
        seen = self.results(call("read_docs", path="workflow/nope.md"))

        assert "There is no page at 'workflow/nope.md'" in str(seen[0])
        assert "workflow/getting-started.md" in str(seen[0])

    def test_the_instructions_list_the_pages_and_say_to_answer_only_from_them(
        self,
    ) -> None:
        prompts: list[str] = []

        def look(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
            prompts.append(instructions(messages))
            return ModelResponse(parts=[TextPart("ok")])

        run_docs_agent(FunctionModel(look))

        prompt = prompts[0]
        assert "- user-guides/workflow/getting-started.md: Getting Started" in prompt
        assert (
            "- user-guides/features/requirements/requirements.md: Requirements Checker"
            in prompt
        )
        assert "and only from them" in prompt
        assert "Do not answer from memory" in prompt
        assert 'search_docs(query="submit a job to SLURM")' in prompt
        assert "See [Title](link)" in prompt
        # the changelog is one of the pages, and the agent is told what it is for
        assert "- changelog.md: Changelog" in prompt
        assert "changelog.md lists what changed in each release" in prompt
        # a backslash at the end of a line of the source continues it; written twice it showed up in the prompt
        assert "\\" not in prompt

    def test_every_parameter_of_a_tool_says_what_to_send_with_an_example(self) -> None:
        tools: dict[str, Any] = {}

        def look(_messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            for tool in info.function_tools:
                tools[tool.name] = tool.parameters_json_schema["properties"]
            return ModelResponse(parts=[TextPart("ok")])

        run_docs_agent(FunctionModel(look))

        assert set(tools) == {
            "search_docs",
            "read_docs",
            "search_api",
            "read_api",
            "read_settings",
        }
        for name, parameters in tools.items():
            for parameter, schema in parameters.items():
                assert "such as" in schema.get("description", ""), (name, parameter)

    def test_what_it_searched_for_and_read_is_logged(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        caplog.set_level(logging.INFO)

        run_docs_agent(
            scripted(
                call("search_docs", query="submit a job to SLURM"),
                call("read_docs", path="workflow/init.md", section="Generated Files"),
                say("done"),
            )
        )

        assert "SensAI search_docs 'submit a job to SLURM':" in caplog.text
        assert "SensAI read_docs: workflow/init.md Generated Files" in caplog.text

    def test_what_it_asked_the_settings_for_is_logged(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        caplog.set_level(logging.INFO)

        run_docs_agent(scripted(call("read_settings", section="dojo"), say("done")))

        assert "SensAI read_settings 'dojo'" in caplog.text

    def test_a_search_of_the_api_lists_names_with_what_they_are(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        caplog.set_level(logging.INFO)

        seen = self.results(call("search_api", query="accelerometer sensor"))

        assert str(seen[0]).startswith(
            "1. mojo.SensorAccelerometer (class): This element creates a 3-axis"
        )
        assert "SensAI search_api 'accelerometer sensor':" in caplog.text

    def test_a_search_of_the_api_that_matches_nothing_says_so(self) -> None:
        seen = self.results(call("search_api", query="zzzqqq"))

        assert "Nothing in the Python API matches" in str(seen[0])

    def test_a_class_of_the_api_is_read_with_how_to_import_it(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        caplog.set_level(logging.INFO)

        seen = self.results(call("read_api", name="mojo.SensorAccelerometer"))

        assert "import mujoco_mojo as mojo" in str(seen[0])
        assert "site: SiteName (required)" in str(seen[0])
        assert "SensAI read_api: mojo.SensorAccelerometer" in caplog.text

    @staticmethod
    def prompt() -> str:
        prompts: list[str] = []

        def look(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
            prompts.append(instructions(messages))
            return ModelResponse(parts=[TextPart("ok")])

        run_docs_agent(FunctionModel(look))
        return prompts[0]

    def test_it_is_told_to_turn_to_the_api_and_to_write_like_the_docs(self) -> None:
        prompt = self.prompt()

        assert "use search_api and read_api" in prompt
        assert "Write your answer in the style of the Mojo docs" in prompt

    def test_the_example_answer_it_is_shown_builds_a_model(self) -> None:
        """The model copies the example, so it has to be code that works."""
        code = self.prompt().split("```python\n")[1].split("```")[0]
        box = mojo.Body(name=mojo.BodyName("box"))
        mjcf = mojo.Mujoco(worldbody=mojo.WorldBody(bodies=[box]))

        exec(code, {"mojo": mojo, "box": box, "mojo_model": SimpleNamespace(mjcf=mjcf)})

        assert mjcf.prep_for_sim().model.sensor("imu_acc").dim.item() == 3


class TestEditingThePlot:
    def test_an_edit_changes_what_was_asked_and_nothing_else(self) -> None:
        config = make_config()
        deps = make_deps(config)

        output = run_plot_agent(
            scripted(
                call("edit_plot_config", changes={"title": "hello"}),
                say("Renamed the plot."),
            ),
            deps,
        )

        expected = config.model_dump(mode="json")
        expected["title"] = "hello"
        assert deps.current_plot_config is not None
        assert deps.current_plot_config.model_dump(mode="json") == expected
        assert output == "Renamed the plot."

    def test_the_tool_says_which_parts_changed(self) -> None:
        seen: list[Any] = []

        def finish(messages: list[ModelMessage]) -> ModelResponse:
            seen.extend(tool_results(messages))
            return ModelResponse(parts=[TextPart("ok")])

        run_plot_agent(
            scripted(
                call("edit_plot_config", changes={"title": "a", "grid": "none"}), finish
            ),
            make_deps(make_config()),
        )

        assert seen == ["Done. Changed: grid, title."]

    def test_the_config_it_started_from_is_not_edited_in_place(self) -> None:
        config = make_config()
        before = config.model_dump(mode="json")
        deps = make_deps(config)

        run_plot_agent(
            scripted(call("edit_plot_config", changes={"title": "x"}), say("ok")), deps
        )

        assert config.model_dump(mode="json") == before

    def test_a_signal_is_recolored_without_losing_its_filter(self) -> None:
        deps = make_deps(make_config())

        run_plot_agent(
            scripted(
                call(
                    "edit_plot_config",
                    changes={"yAxes": {SIGNAL: {"color": "#ff0000"}}},
                ),
                say("ok"),
            ),
            deps,
        )

        assert deps.current_plot_config is not None
        signal = deps.current_plot_config.y_axes[SIGNAL]
        assert signal.color == "#ff0000"
        assert [f.type for f in signal.filters] == ["unit"]

    def test_a_refused_edit_goes_back_to_the_model_with_the_reason(self) -> None:
        deps = make_deps(make_config())
        reasons: list[Any] = []

        def correct(messages: list[ModelMessage]) -> ModelResponse:
            reasons.extend(tool_results(messages))
            return ModelResponse(
                parts=[
                    ToolCallPart("edit_plot_config", {"changes": {"title": "fixed"}})
                ]
            )

        run_plot_agent(
            scripted(
                call("edit_plot_config", changes={"titel": "typo"}), correct, say("ok")
            ),
            deps,
        )

        assert len(reasons) == 1
        assert 'has no field "titel"' in str(reasons[0])
        assert "Did you mean: title" in str(reasons[0])
        assert deps.current_plot_config is not None
        assert deps.current_plot_config.title == "fixed"

    def test_a_refused_edit_leaves_the_plot_as_it_was(self) -> None:
        config = make_config()
        deps = make_deps(config)

        # the model gives up after the refusal, so the retry limit ends the run
        with pytest.raises(Exception, match="retries"):
            run_plot_agent(
                scripted(*[call("edit_plot_config", changes={"bogus": 1})] * 6), deps
            )

        assert deps.current_plot_config == config

    def test_a_mangled_signal_name_is_refused_with_the_real_names(self) -> None:
        deps = make_deps(make_config())
        reasons: list[Any] = []

        def finish(messages: list[ModelMessage]) -> ModelResponse:
            reasons.extend(tool_results(messages))
            return ModelResponse(parts=[TextPart("could not")])

        run_plot_agent(
            scripted(
                call("edit_plot_config", changes={"yAxes": {"Bodies": {}}}), finish
            ),
            deps,
        )

        assert "not a signal of this trial" in str(reasons[0])
        assert deps.current_plot_config is not None
        assert list(deps.current_plot_config.y_axes) == [SIGNAL]

    def test_nothing_is_changed_when_no_config_is_loaded(self) -> None:
        deps = make_deps(None)
        seen: list[Any] = []

        def finish(messages: list[ModelMessage]) -> ModelResponse:
            seen.extend(tool_results(messages))
            return ModelResponse(parts=[TextPart("nothing loaded")])

        run_plot_agent(
            scripted(call("edit_plot_config", changes={"title": "x"}), finish), deps
        )

        assert deps.current_plot_config is None
        assert "No plot config is currently loaded" in seen[0]

    def test_a_refusal_is_remembered_so_the_user_can_be_told(self) -> None:
        deps = make_deps(make_config())

        run_plot_agent(
            scripted(call("edit_plot_config", changes={"bogus": 1}), say("gave up")),
            deps,
        )

        assert deps.edit_refusal is not None
        assert 'has no field "bogus"' in deps.edit_refusal

    def test_a_good_edit_clears_the_remembered_refusal(self) -> None:
        deps = make_deps(make_config())

        run_plot_agent(
            scripted(
                call("edit_plot_config", changes={"bogus": 1}),
                call("edit_plot_config", changes={"title": "fixed"}),
                say("ok"),
            ),
            deps,
        )

        assert deps.edit_refusal is None

    def test_setting_a_value_it_already_has_reports_no_change(self) -> None:
        deps = make_deps(make_config())
        seen: list[Any] = []

        def finish(messages: list[ModelMessage]) -> ModelResponse:
            seen.extend(tool_results(messages))
            return ModelResponse(parts=[TextPart("already")])

        run_plot_agent(
            scripted(call("edit_plot_config", changes={"title": "Velocity"}), finish),
            deps,
        )

        assert seen == ["Nothing changed: the plot already has those values."]

    def test_null_for_every_signal_is_refused_and_the_model_can_add_instead(
        self,
    ) -> None:
        """The incident: asked to add a signal, a model sent `{"yAxes": null}` and the plot lost its signals. It is refused with a reason that lets the model send the right edit."""
        deps = make_deps(make_config())
        reasons: list[Any] = []

        def add(messages: list[ModelMessage]) -> ModelResponse:
            reasons.extend(tool_results(messages))
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        "edit_plot_config",
                        {"changes": {"yAxes": {"Bodies/box2/xpos:x": {}}}},
                    )
                ]
            )

        run_plot_agent(
            scripted(call("edit_plot_config", changes={"yAxes": None}), add, say("ok")),
            deps,
        )

        assert "yAxes cannot be null" in str(reasons[0])
        assert "remove_signals" in str(reasons[0])
        assert deps.current_plot_config is not None
        assert list(deps.current_plot_config.y_axes) == [SIGNAL, "Bodies/box2/xpos:x"]

    def test_null_never_empties_the_plot_even_if_the_model_insists(self) -> None:
        config = make_config()
        deps = make_deps(config)

        run_plot_agent(
            scripted(
                *[call("edit_plot_config", changes={"yAxes": None})] * 2,
                say("could not"),
            ),
            deps,
        )

        assert deps.current_plot_config == config


class TestRemovingSignals:
    def test_the_named_signal_stops_being_plotted_and_the_rest_stays(self) -> None:
        deps = make_deps(make_two())

        run_plot_agent(
            scripted(call("remove_signals", names=["Bodies/box1/xpos:x"]), say("ok")),
            deps,
        )

        assert deps.current_plot_config is not None
        assert list(deps.current_plot_config.y_axes) == [SIGNAL]
        assert deps.current_plot_config.title == "Velocity"

    def test_the_tool_says_which_part_changed(self) -> None:
        seen: list[Any] = []

        def finish(messages: list[ModelMessage]) -> ModelResponse:
            seen.extend(tool_results(messages))
            return ModelResponse(parts=[TextPart("ok")])

        run_plot_agent(
            scripted(call("remove_signals", names=[SIGNAL]), finish),
            make_deps(make_two()),
        )

        assert seen == ["Done. Changed: yAxes."]

    def test_a_signal_that_is_not_plotted_is_refused_with_what_is(self) -> None:
        config = make_two()
        deps = make_deps(config)
        reasons: list[Any] = []

        def finish(messages: list[ModelMessage]) -> ModelResponse:
            reasons.extend(tool_results(messages))
            return ModelResponse(parts=[TextPart("it was not plotted")])

        run_plot_agent(
            scripted(call("remove_signals", names=["Bodies/box2/xpos:x"]), finish),
            deps,
        )

        assert "Not plotted" in str(reasons[0])
        assert SIGNAL in str(reasons[0])
        assert deps.current_plot_config == config
        assert deps.edit_refusal is not None

    def test_a_good_removal_clears_the_remembered_refusal(self) -> None:
        deps = make_deps(make_two())

        run_plot_agent(
            scripted(
                call("remove_signals", names=["nope"]),
                call("remove_signals", names=[SIGNAL]),
                say("ok"),
            ),
            deps,
        )

        assert deps.edit_refusal is None

    def test_nothing_is_changed_when_no_config_is_loaded(self) -> None:
        deps = make_deps(None)
        seen: list[Any] = []

        def finish(messages: list[ModelMessage]) -> ModelResponse:
            seen.extend(tool_results(messages))
            return ModelResponse(parts=[TextPart("nothing loaded")])

        run_plot_agent(scripted(call("remove_signals", names=[SIGNAL]), finish), deps)

        assert deps.current_plot_config is None
        assert "No plot config is currently loaded" in seen[0]


class TestAddingSignals:
    BOX2 = "Bodies/box2/xvelr:y"

    def test_a_signal_is_added_and_the_plotted_ones_stay(self) -> None:
        deps = make_deps(make_config())

        run_plot_agent(
            scripted(call("add_signals", names=[self.BOX2]), say("ok")), deps
        )

        assert deps.current_plot_config is not None
        assert list(deps.current_plot_config.y_axes) == [SIGNAL, self.BOX2]
        assert deps.current_plot_config.y_axes[SIGNAL] == make_config().y_axes[SIGNAL]

    def test_several_signals_each_get_their_own_color(self) -> None:
        deps = make_deps(make_config())

        run_plot_agent(
            scripted(
                call("add_signals", names=[self.BOX2, "Bodies/box2/xpos:x"]), say("ok")
            ),
            deps,
        )

        assert deps.current_plot_config is not None
        colors = [y.color for y in deps.current_plot_config.y_axes.values()]
        assert len(colors) == 3
        assert len(set(colors)) == 3

    def test_the_tool_says_which_part_changed(self) -> None:
        seen: list[Any] = []

        def finish(messages: list[ModelMessage]) -> ModelResponse:
            seen.extend(tool_results(messages))
            return ModelResponse(parts=[TextPart("ok")])

        run_plot_agent(
            scripted(call("add_signals", names=[self.BOX2]), finish),
            make_deps(make_config()),
        )

        assert seen == ["Done. Changed: yAxes."]

    def test_a_signal_that_is_already_plotted_changes_nothing(self) -> None:
        seen: list[Any] = []

        def finish(messages: list[ModelMessage]) -> ModelResponse:
            seen.extend(tool_results(messages))
            return ModelResponse(parts=[TextPart("ok")])

        config = make_config()
        deps = make_deps(config)

        run_plot_agent(scripted(call("add_signals", names=[SIGNAL]), finish), deps)

        assert deps.current_plot_config == config
        assert seen[0].startswith("Nothing changed")

    def test_a_name_with_its_slashes_turned_to_underscores_is_refused_with_the_real_one(
        self,
    ) -> None:
        """The names the model sent in the incident, `Bodies_box2_xvelr_y`, which is not a signal, and the refusal points at the real name."""
        deps = make_deps(make_config())
        reasons: list[Any] = []

        def finish(messages: list[ModelMessage]) -> ModelResponse:
            reasons.extend(tool_results(messages))
            return ModelResponse(parts=[TextPart("could not")])

        run_plot_agent(
            scripted(call("add_signals", names=["Bodies_box2_xvelr_y"]), finish), deps
        )

        assert "not a signal of this trial" in str(reasons[0])
        assert self.BOX2 in str(reasons[0])
        assert deps.current_plot_config == make_config()

    def test_no_names_is_refused(self) -> None:
        reasons: list[Any] = []

        def finish(messages: list[ModelMessage]) -> ModelResponse:
            reasons.extend(tool_results(messages))
            return ModelResponse(parts=[TextPart("could not")])

        run_plot_agent(
            scripted(call("add_signals", names=[]), finish), make_deps(make_config())
        )

        assert "at least one signal" in str(reasons[0])

    def test_nothing_is_changed_when_no_config_is_loaded(self) -> None:
        deps = make_deps(None)
        seen: list[Any] = []

        def finish(messages: list[ModelMessage]) -> ModelResponse:
            seen.extend(tool_results(messages))
            return ModelResponse(parts=[TextPart("nothing loaded")])

        run_plot_agent(scripted(call("add_signals", names=[self.BOX2]), finish), deps)

        assert deps.current_plot_config is None
        assert "No plot config is currently loaded" in seen[0]

    def test_the_incident_every_malformed_edit_is_refused_and_the_plot_survives(
        self,
    ) -> None:
        """The edits a real model sent, in order, from `mojo.log` (the `...` values are the model's own). None may change the plot, each reason has to say what is wrong, and the call that works is accepted."""
        config = make_config()
        deps = make_deps(config)
        reasons: list[str] = []

        def note(messages: list[ModelMessage]) -> None:
            reasons.extend(str(r) for r in tool_results(messages))

        def then(step: Step) -> Step:
            def run(messages: list[ModelMessage]) -> ModelResponse:
                note(messages)
                return step(messages)

            return run

        run_plot_agent(
            scripted(
                call(
                    "edit_plot_config",
                    changes={"yAxes_add": [self.BOX2], "yAxes": {}},
                ),
                then(
                    call(
                        "edit_plot_config",
                        changes={
                            "yAxes": {"Bodies": "...", "Bodies_box2_xvelr_y": "..."}
                        },
                    )
                ),
                then(
                    call(
                        "edit_plot_config",
                        changes={
                            "yAxes": {
                                "Bodies_box2_xvelr_y": None,
                                "Bodies_box1_xvelr_y": None,
                                "Bodies": None,
                            }
                        },
                    )
                ),
                then(call("add_signals", names=[self.BOX2])),
                then(say("Added.")),
            ),
            deps,
        )

        assert 'has no field "yAxes_add"' in reasons[0]
        assert 'yAxes["Bodies"] must be an object' in reasons[1]
        assert "cannot be null" in reasons[2]
        assert reasons[3] == "Done. Changed: yAxes."
        assert deps.current_plot_config is not None
        assert list(deps.current_plot_config.y_axes) == [SIGNAL, self.BOX2]


class TestEditingOneSignal:
    def test_the_color_changes_and_the_filter_stays(self) -> None:
        deps = make_deps(make_config())

        run_plot_agent(
            scripted(
                call("edit_signal", name=SIGNAL, changes={"color": "#ff0000"}),
                say("ok"),
            ),
            deps,
        )

        assert deps.current_plot_config is not None
        signal = deps.current_plot_config.y_axes[SIGNAL]
        assert signal.color == "#ff0000"
        assert [f.type for f in signal.filters] == ["unit"]

    def test_the_other_signals_are_left_alone(self) -> None:
        config = make_two()
        deps = make_deps(config)

        run_plot_agent(
            scripted(call("edit_signal", name=SIGNAL, changes={"width": 6}), say("ok")),
            deps,
        )

        assert deps.current_plot_config is not None
        assert (
            deps.current_plot_config.y_axes["Bodies/box1/xpos:x"]
            == (config.y_axes["Bodies/box1/xpos:x"])
        )
        assert deps.current_plot_config.y_axes[SIGNAL].width == 6

    def test_a_signal_that_is_not_plotted_is_refused_and_add_signals_is_suggested(
        self,
    ) -> None:
        deps = make_deps(make_config())
        reasons: list[Any] = []

        def finish(messages: list[ModelMessage]) -> ModelResponse:
            reasons.extend(tool_results(messages))
            return ModelResponse(parts=[TextPart("could not")])

        run_plot_agent(
            scripted(
                call(
                    "edit_signal",
                    name="Bodies/box2/xvelr:y",
                    changes={"color": "#ff0000"},
                ),
                finish,
            ),
            deps,
        )

        assert "is not plotted" in str(reasons[0])
        assert "add_signals" in str(reasons[0])
        assert SIGNAL in str(reasons[0])
        assert deps.current_plot_config == make_config()

    def test_a_field_a_signal_does_not_have_is_refused(self) -> None:
        reasons: list[Any] = []

        def finish(messages: list[ModelMessage]) -> ModelResponse:
            reasons.extend(tool_results(messages))
            return ModelResponse(parts=[TextPart("could not")])

        run_plot_agent(
            scripted(
                call("edit_signal", name=SIGNAL, changes={"colour": "#ff0000"}), finish
            ),
            make_deps(make_config()),
        )

        assert 'has no field "colour"' in str(reasons[0])

    def test_null_is_refused(self) -> None:
        config = make_config()
        deps = make_deps(config)

        run_plot_agent(
            scripted(
                call("edit_signal", name=SIGNAL, changes={"label": None}), say("no")
            ),
            deps,
        )

        assert deps.edit_refusal is not None
        assert "cannot be null" in deps.edit_refusal
        assert deps.current_plot_config == config

    def test_nothing_is_changed_when_no_config_is_loaded(self) -> None:
        deps = make_deps(None)
        seen: list[Any] = []

        def finish(messages: list[ModelMessage]) -> ModelResponse:
            seen.extend(tool_results(messages))
            return ModelResponse(parts=[TextPart("nothing loaded")])

        run_plot_agent(
            scripted(call("edit_signal", name=SIGNAL, changes={"width": 5}), finish),
            deps,
        )

        assert "No plot config is currently loaded" in seen[0]


class TestWhatTheModelIsTold:
    """The model only sees what pydantic-ai passes on: a tool's summary and each parameter's description. A docstring's `Examples:` section is dropped, which is how a model once had no idea what shape to send."""

    EDITING_TOOLS = frozenset(
        {
            "add_signals",
            "remove_signals",
            "edit_signal",
            "edit_plot_config",
            "set_versus",
        }
    )

    @staticmethod
    def offered_tools_and_prompt() -> tuple[dict[str, Any], str]:
        tools: dict[str, Any] = {}
        prompt: list[str] = []

        def look(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            for tool in info.function_tools:
                tools[tool.name] = tool.parameters_json_schema["properties"]
            first = messages[0]
            assert isinstance(first, ModelRequest)
            prompt.extend(
                str(part.content)
                for part in first.parts
                if part.part_kind == "system-prompt"
            )
            return ModelResponse(parts=[TextPart("ok")])

        asyncio.run(
            plot_config_agent.run(
                "do it", model=FunctionModel(look), deps=make_deps(make_config())
            )
        )
        return tools, "\n".join(prompt)

    def test_every_parameter_of_an_editing_tool_says_what_to_send_with_an_example(
        self,
    ) -> None:
        tools, _prompt = self.offered_tools_and_prompt()

        assert self.EDITING_TOOLS <= set(tools)
        for name in self.EDITING_TOOLS:
            for parameter, schema in tools[name].items():
                assert "such as" in schema.get("description", ""), (name, parameter)

    def test_the_prompt_shows_a_call_of_each_editing_tool(self) -> None:
        _tools, prompt = self.offered_tools_and_prompt()

        for name in self.EDITING_TOOLS | {"find_signals"}:
            assert f"{name}(" in prompt, name

    def test_the_prompt_lists_the_palette_in_order(self) -> None:
        _tools, prompt = self.offered_tools_and_prompt()

        assert ", ".join(PLOT_COLORS) in prompt

    def test_the_prompt_says_to_use_the_palettes_color_for_a_named_color(
        self,
    ) -> None:
        """A user who asks for cyan should get the palette's cyan and not `#00ffff`."""
        _tools, prompt = self.offered_tools_and_prompt()

        assert "send the palette color closest to it" in prompt
        assert "#00ffff" in prompt

    def test_the_prompt_leaves_the_color_of_a_new_signal_to_the_server(self) -> None:
        _tools, prompt = self.offered_tools_and_prompt()

        assert "do not send a color for one unless the user asked for it" in prompt

    def test_the_prompt_says_how_to_plot_the_same_signal_for_another_body(
        self,
    ) -> None:
        _tools, prompt = self.offered_tools_and_prompt()

        assert "swap the body" in prompt
        assert "add_signals" in prompt

    def test_the_prompt_names_the_tool_that_changes_each_part_of_the_plot(
        self,
    ) -> None:
        _tools, prompt = self.offered_tools_and_prompt()

        assert "Plot-wide fields (change them with edit_plot_config)" in prompt
        assert "Signal fields (" in prompt
        assert "edit_signal" in prompt


class TestReadingThePlot:
    def test_a_question_leaves_the_plot_alone(self) -> None:
        config = make_config()
        deps = make_deps(config)

        output = run_plot_agent(scripted(say("You plot one signal.")), deps)

        assert deps.current_plot_config == config
        assert output == "You plot one signal."

    def test_the_current_config_is_given_without_its_defaults(self) -> None:
        seen: list[dict[str, Any]] = []

        def finish(messages: list[ModelMessage]) -> ModelResponse:
            seen.append(plot_shown(messages))
            return ModelResponse(parts=[TextPart("ok")])

        run_plot_agent(scripted(finish), make_deps(make_config()))

        assert seen[0]["title"] == "Velocity"
        assert seen[0]["yAxes"][SIGNAL]["filters"] == [UNIT_FILTER]
        assert "legendPos" not in seen[0]

    def test_it_says_so_when_nothing_is_loaded(self) -> None:
        seen: list[str] = []

        def finish(messages: list[ModelMessage]) -> ModelResponse:
            seen.append(instructions(messages))
            return ModelResponse(parts=[TextPart("ok")])

        run_plot_agent(scripted(finish), make_deps(None))

        assert seen == ["No plot config is currently loaded."]

    def test_the_plot_the_model_sees_follows_each_edit(self) -> None:
        """The model reads the plot from every request it makes, so after an edit it sees the new plot and does not have to look it up again."""
        seen: list[Any] = []

        def after_edit(messages: list[ModelMessage]) -> ModelResponse:
            seen.append(plot_shown(messages)["title"])
            return ModelResponse(parts=[TextPart("ok")])

        def first(messages: list[ModelMessage]) -> ModelResponse:
            seen.append(plot_shown(messages)["title"])
            return call("edit_plot_config", changes={"title": "Renamed"})(messages)

        run_plot_agent(scripted(first, after_edit), make_deps(make_config()))

        assert seen == ["Velocity", "Renamed"]

    def test_no_lookup_tool_is_offered_because_the_plot_is_already_shown(
        self,
    ) -> None:
        names: set[str] = set()

        def finish(_messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            names.update(t.name for t in info.function_tools)
            return ModelResponse(parts=[TextPart("ok")])

        asyncio.run(
            plot_config_agent.run(
                "do it", model=FunctionModel(finish), deps=make_deps(make_config())
            )
        )

        assert "get_current_plot_config" not in names
        assert {
            "edit_plot_config",
            "add_signals",
            "edit_signal",
            "remove_signals",
            "find_signals",
        } <= names

    def test_signals_are_found_by_words(self) -> None:
        seen: list[Any] = []

        def finish(messages: list[ModelMessage]) -> ModelResponse:
            seen.extend(tool_results(messages))
            return ModelResponse(parts=[TextPart("ok")])

        run_plot_agent(
            scripted(call("find_signals", queries=["box1 xvelr"]), finish),
            make_deps(make_config()),
        )

        assert seen == [{"box1 xvelr": [SIGNAL]}]

    def test_signals_are_found_by_their_descriptions(self) -> None:
        seen: list[Any] = []

        def finish(messages: list[ModelMessage]) -> ModelResponse:
            seen.extend(tool_results(messages))
            return ModelResponse(parts=[TextPart("ok")])

        text = "Angular velocity of body box1 in the world frame"
        run_plot_agent(
            scripted(call("find_signals", queries=["box1 angular velocity"]), finish),
            make_deps(
                make_config(), metadata={SIGNAL: ColumnMetadata(description=text)}
            ),
        )

        assert seen == [
            {"box1 angular velocity": [{"name": SIGNAL, "description": text}]}
        ]

    def test_a_match_with_no_description_is_still_named(self) -> None:
        seen: list[Any] = []

        def finish(messages: list[ModelMessage]) -> ModelResponse:
            seen.extend(tool_results(messages))
            return ModelResponse(parts=[TextPart("ok")])

        run_plot_agent(
            scripted(call("find_signals", queries=["xpos"]), finish),
            make_deps(
                make_config(),
                metadata={
                    "Bodies/box1/xpos:x": ColumnMetadata(description="Position of box1")
                },
            ),
        )

        assert seen == [
            {
                "xpos": [
                    {"name": "Bodies/box1/xpos:x", "description": "Position of box1"},
                    {"name": "Bodies/box2/xpos:x"},
                ]
            }
        ]

    def test_the_signal_search_says_so_when_the_trial_is_unknown(self) -> None:
        seen: list[Any] = []

        def finish(messages: list[ModelMessage]) -> ModelResponse:
            seen.extend(tool_results(messages))
            return ModelResponse(parts=[TextPart("ok")])

        run_plot_agent(
            scripted(call("find_signals", queries=["box1"]), finish),
            make_deps(make_config(), columns=[]),
        )

        assert "No signal list is available" in seen[0]

    def test_filters_are_described_on_request(self) -> None:
        seen: list[Any] = []

        def finish(messages: list[ModelMessage]) -> ModelResponse:
            seen.extend(tool_results(messages))
            return ModelResponse(parts=[TextPart("ok")])

        run_plot_agent(
            scripted(
                call("describe_filters"),
                lambda m: (
                    seen.extend(tool_results(m)),
                    call("describe_filters", filter_type="unit")(m),
                )[1],
                finish,
            ),
            make_deps(make_config()),
        )

        assert "- unit:" in seen[0]
        assert "fromUnit" in seen[1]
        assert "toUnit" in seen[1]


class TestTheTrendifyScript:
    def test_the_script_is_kept_for_the_reply_and_the_model_is_told_not_to_write_it(
        self,
    ) -> None:
        config = make_config()
        deps = make_deps(config)
        told: list[Any] = []

        def finish(messages: list[ModelMessage]) -> ModelResponse:
            told.extend(tool_results(messages))
            return ModelResponse(parts=[TextPart("It plots one signal.")])

        run_plot_agent(scripted(call("get_trendify_script"), finish), deps)

        assert deps.trendify_script == config.to_trendify_script()
        assert deps.current_plot_config == config
        assert "shown to the user under your reply" in told[0]
        assert "Do not write it out" in told[0]

    def test_there_is_no_script_when_no_plot_is_loaded(self) -> None:
        deps = make_deps(None)
        told: list[Any] = []

        def finish(messages: list[ModelMessage]) -> ModelResponse:
            told.extend(tool_results(messages))
            return ModelResponse(parts=[TextPart("Nothing to write.")])

        run_plot_agent(scripted(call("get_trendify_script"), finish), deps)

        assert deps.trendify_script is None
        assert told == ["No plot config is currently loaded."]

    def test_the_prompt_names_the_tool(self) -> None:
        tools, prompt = TestWhatTheModelIsTold.offered_tools_and_prompt()

        assert "get_trendify_script" in tools
        assert "never write it out" in prompt


class TestProfiles:
    @pytest.fixture(autouse=True)
    def profiles(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
        directory = tmp_path / "profiles"
        directory.mkdir()
        monkeypatch.setattr(mosaic, "_get_profiles_dir", lambda: directory)
        monkeypatch.setattr(plot_agent_module, "_get_profiles_dir", lambda: directory)
        return directory

    def save(self, directory: Path, name: str, config: PlotConfig) -> None:
        profile = {"version": 2, "tabs": [{"config": config.model_dump(mode="json")}]}
        path = directory / f"{name}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(profile), encoding="utf-8")

    def test_loading_a_profile_replaces_the_plot(self, profiles: Path) -> None:
        saved = PlotConfig.model_validate(
            {"yAxes": {"Bodies/box2/xpos:x": {"color": "#3080ff"}}, "title": "Saved"}
        )
        self.save(profiles, "robotics/baseline", saved)
        deps = make_deps(make_config())

        run_plot_agent(
            scripted(call("load_plot_config", name="robotics/baseline"), say("ok")),
            deps,
        )

        assert deps.current_plot_config == saved

    def test_a_missing_profile_is_a_retry_and_changes_nothing(
        self, profiles: Path
    ) -> None:
        config = make_config()
        deps = make_deps(config)
        reasons: list[Any] = []

        def finish(messages: list[ModelMessage]) -> ModelResponse:
            reasons.extend(tool_results(messages))
            return ModelResponse(parts=[TextPart("no such profile")])

        run_plot_agent(scripted(call("load_plot_config", name="nope"), finish), deps)

        assert "No saved profile named 'nope'" in str(reasons[0])
        assert deps.current_plot_config == config

    def test_a_good_load_clears_the_remembered_refusal(self, profiles: Path) -> None:
        self.save(profiles, "real", make_config())
        deps = make_deps(None)

        run_plot_agent(
            scripted(
                call("load_plot_config", name="nope"),
                call("load_plot_config", name="real"),
                say("ok"),
            ),
            deps,
        )

        assert deps.edit_refusal is None
        assert deps.current_plot_config == make_config()

    def test_saved_profiles_are_listed(self, profiles: Path) -> None:
        self.save(profiles, "a", make_config())
        self.save(profiles, "folder/b", make_config())
        seen: list[Any] = []

        def finish(messages: list[ModelMessage]) -> ModelResponse:
            seen.extend(tool_results(messages))
            return ModelResponse(parts=[TextPart("ok")])

        run_plot_agent(
            scripted(call("list_saved_plot_configs"), finish), make_deps(make_config())
        )

        assert sorted(seen[0]) == ["a", "folder/b"]


class TestSettingVersus:
    VERSUS = VersusState(vs_enabled=False, vs_range=(0, 2), vs_pinned=[])

    @staticmethod
    def failing(
        tmp_path: Path, n: int = 6, failing: tuple[int, ...] = (1, 2)
    ) -> JobStatus:
        """A job of `n` trials in which the `failing` ones missed `speed`."""
        job = make_job(tmp_path, {}, n_trial=n)
        for trial_num in range(n):
            missed = trial_num in failing
            job.update_trial(
                TrialStatus(
                    trial_num=trial_num,
                    completion=Completion.FAILURE if missed else Completion.SUCCESS,
                    requirements=[
                        RequirementResult(name="speed", passed=not missed, message="")
                    ],
                ),
                save=False,
            )
        return job

    def run(self, deps: SensAIDeps, *calls: tuple[str, dict[str, Any]]) -> list[str]:
        """Runs the plot agent through `calls` and returns what each tool told the model."""
        told: list[str] = []

        def step(tool: str, args: dict[str, Any]) -> Step:
            def run(messages: list[ModelMessage]) -> ModelResponse:
                last = messages[-1]
                if isinstance(last, ModelRequest):
                    told.extend(
                        str(p.content)
                        for p in last.parts
                        if isinstance(p, ToolReturnPart)
                    )
                return ModelResponse(parts=[ToolCallPart(tool, args)])

            return run

        def finish(messages: list[ModelMessage]) -> ModelResponse:
            last = messages[-1]
            assert isinstance(last, ModelRequest)
            told.extend(
                str(p.content) for p in last.parts if isinstance(p, ToolReturnPart)
            )
            return ModelResponse(parts=[TextPart("ok")])

        run_plot_agent(
            scripted(*(step(tool, args) for tool, args in calls), finish), deps
        )
        return told

    def test_the_trials_that_missed_a_requirement_are_pinned_and_it_is_turned_on(
        self, tmp_path: Path
    ) -> None:
        deps = make_deps(make_config(), job=self.failing(tmp_path), versus=self.VERSUS)

        self.run(
            deps, ("set_versus", {"failed_requirement": "speed", "no_range": True})
        )

        assert deps.versus == VersusState(
            vs_enabled=True, vs_range=None, vs_pinned=[1, 2]
        )

    def with_inputs(self, tmp_path: Path) -> JobStatus:
        """The job of `failing` (trials 1 and 2 missed `speed`), with `wind` drawn as in `WIND_DRAWS`."""
        job = self.failing(tmp_path)
        write_inputs(job, WIND_DRAWS)
        return job

    def test_the_trials_that_drew_an_input_far_from_its_mean_are_pinned(
        self, tmp_path: Path
    ) -> None:
        deps = make_deps(
            make_config(), job=self.with_inputs(tmp_path), versus=self.VERSUS
        )

        self.run(
            deps,
            (
                "set_versus",
                {"input_outliers": "wind", "min_sigma": 2, "no_range": True},
            ),
        )

        assert deps.versus == VersusState(
            vs_enabled=True, vs_range=None, vs_pinned=[1, 3]
        )

    def test_two_standard_deviations_is_the_default(self, tmp_path: Path) -> None:
        deps = make_deps(
            make_config(), job=self.with_inputs(tmp_path), versus=self.VERSUS
        )

        self.run(deps, ("set_versus", {"input_outliers": "wind", "no_range": True}))

        assert deps.versus is not None
        assert deps.versus.vs_pinned == [1, 3]

    def test_a_larger_distance_pins_fewer_trials(self, tmp_path: Path) -> None:
        deps = make_deps(
            make_config(), job=self.with_inputs(tmp_path), versus=self.VERSUS
        )

        self.run(
            deps,
            (
                "set_versus",
                {"input_outliers": "wind", "min_sigma": 2.55, "no_range": True},
            ),
        )

        assert deps.versus is not None
        assert deps.versus.vs_pinned == [3]

    def test_both_ways_of_picking_trials_add_to_each_other(
        self, tmp_path: Path
    ) -> None:
        deps = make_deps(
            make_config(), job=self.with_inputs(tmp_path), versus=self.VERSUS
        )

        self.run(
            deps,
            (
                "set_versus",
                {
                    "failed_requirement": "speed",
                    "input_outliers": "wind",
                    "no_range": True,
                },
            ),
        )

        assert deps.versus is not None
        assert deps.versus.vs_pinned == [1, 2, 3]

    def test_an_input_that_is_not_there_is_refused_with_the_names_that_are(
        self, tmp_path: Path
    ) -> None:
        deps = make_deps(
            make_config(), job=self.with_inputs(tmp_path), versus=self.VERSUS
        )

        [told] = self.run(deps, ("set_versus", {"input_outliers": "rain"}))[:1]

        assert "No input is named 'rain'. The inputs are: wind." in told
        assert deps.versus == self.VERSUS

    def test_no_trial_far_enough_says_there_is_nothing_to_show(
        self, tmp_path: Path
    ) -> None:
        deps = make_deps(
            make_config(), job=self.with_inputs(tmp_path), versus=self.VERSUS
        )

        [told] = self.run(
            deps, ("set_versus", {"input_outliers": "wind", "min_sigma": 5})
        )[:1]

        assert told == (
            "No trial drew 'wind' 5 or more standard deviations from its mean, "
            "so there is nothing to show."
        )
        assert deps.versus == self.VERSUS

    def test_without_a_job_there_are_no_inputs_to_look_up(self) -> None:
        deps = make_deps(make_config(), versus=self.VERSUS)

        [told] = self.run(deps, ("set_versus", {"input_outliers": "wind"}))[:1]

        assert "No job is loaded" in told
        assert deps.versus == self.VERSUS

    def test_without_no_range_the_old_range_stays_as_well(self, tmp_path: Path) -> None:
        deps = make_deps(make_config(), job=self.failing(tmp_path), versus=self.VERSUS)

        self.run(deps, ("set_versus", {"failed_requirement": "speed"}))

        assert deps.versus == VersusState(
            vs_enabled=True, vs_range=(0, 2), vs_pinned=[1, 2]
        )

    def test_the_reply_says_what_versus_is_set_to(self, tmp_path: Path) -> None:
        deps = make_deps(make_config(), job=self.failing(tmp_path), versus=self.VERSUS)

        [told] = self.run(
            deps, ("set_versus", {"failed_requirement": "speed", "no_range": True})
        )[:1]

        assert told == (
            "Done. Versus mode is on: no range, 2 pinned (1-2), comparing 2 trials."
        )

    def test_trials_past_the_limit_are_left_out_and_the_model_is_told_how_many(
        self, tmp_path: Path
    ) -> None:
        job = self.failing(tmp_path, n=130, failing=tuple(range(10, 130)))
        deps = make_deps(
            make_config(), job=job, versus=self.VERSUS, max_versus_trials=50
        )

        [told] = self.run(
            deps, ("set_versus", {"failed_requirement": "speed", "no_range": True})
        )[:1]

        assert deps.versus is not None
        assert deps.versus.vs_pinned == list(range(10, 60))
        assert "70 more trials were not added" in told
        assert "at most 50" in told
        assert "asking again adds the next batch" in told

    def test_asking_again_in_the_next_message_adds_the_next_batch(
        self, tmp_path: Path
    ) -> None:
        job = self.failing(tmp_path, n=130, failing=tuple(range(10, 130)))
        first = make_deps(
            make_config(), job=job, versus=self.VERSUS, max_versus_trials=50
        )
        self.run(
            first, ("set_versus", {"failed_requirement": "speed", "no_range": True})
        )

        second = make_deps(
            make_config(), job=job, versus=first.versus, max_versus_trials=50
        )
        self.run(
            second, ("set_versus", {"failed_requirement": "speed", "no_range": True})
        )

        assert second.versus is not None
        assert second.versus.vs_pinned == list(range(10, 110))

    def test_one_message_has_one_allowance_however_many_calls_it_makes(
        self, tmp_path: Path
    ) -> None:
        job = self.failing(tmp_path, n=130, failing=tuple(range(10, 130)))
        deps = make_deps(
            make_config(), job=job, versus=self.VERSUS, max_versus_trials=40
        )

        self.run(
            deps,
            ("set_versus", {"pin": list(range(10, 40)), "no_range": True}),
            ("set_versus", {"pin": list(range(40, 70))}),
        )

        assert deps.versus is not None
        assert len(deps.versus.vs_pinned) == 40
        assert deps.versus_trials_added == 40

    def test_a_requirement_that_does_not_exist_is_answered_with_the_real_ones(
        self, tmp_path: Path
    ) -> None:
        deps = make_deps(make_config(), job=self.failing(tmp_path), versus=self.VERSUS)

        [told] = self.run(deps, ("set_versus", {"failed_requirement": "fuel"}))[:1]

        assert "No requirement is named 'fuel'" in told
        assert "speed" in told
        assert deps.versus == self.VERSUS

    def test_a_requirement_no_trial_missed_changes_nothing(
        self, tmp_path: Path
    ) -> None:
        deps = make_deps(
            make_config(), job=self.failing(tmp_path, failing=()), versus=self.VERSUS
        )

        [told] = self.run(deps, ("set_versus", {"failed_requirement": "speed"}))[:1]

        assert "No trial missed 'speed'" in told
        assert deps.versus == self.VERSUS

    def test_failed_trials_cannot_be_looked_up_without_a_job(self) -> None:
        deps = make_deps(make_config(), versus=self.VERSUS)

        [told] = self.run(deps, ("set_versus", {"failed_requirement": "speed"}))[:1]

        assert "No job is loaded" in told
        assert deps.versus == self.VERSUS

    def test_without_a_trial_viewer_it_says_so_and_changes_nothing(self) -> None:
        deps = make_deps(make_config(), versus=None)

        [told] = self.run(deps, ("set_versus", {"enabled": True}))[:1]

        assert "no trial is open in the trial viewer" in told
        assert deps.versus is None

    def test_a_refused_change_goes_back_to_the_model_and_is_remembered(self) -> None:
        deps = make_deps(make_config(), versus=self.VERSUS)

        [told] = self.run(deps, ("set_versus", {"trial_range": [1, 2, 3]}))[:1]

        assert "two trial numbers" in told
        assert deps.edit_refusal is not None
        assert deps.versus == self.VERSUS

    def test_a_good_change_clears_the_remembered_refusal(self) -> None:
        deps = make_deps(make_config(), versus=self.VERSUS)

        self.run(
            deps,
            ("set_versus", {"trial_range": [1, 2, 3]}),
            ("set_versus", {"enabled": True}),
        )

        assert deps.edit_refusal is None
        assert deps.versus == VersusState(
            vs_enabled=True, vs_range=(0, 2), vs_pinned=[]
        )

    def test_a_trial_the_job_does_not_have_is_refused(self, tmp_path: Path) -> None:
        deps = make_deps(make_config(), job=self.failing(tmp_path), versus=self.VERSUS)

        [told] = self.run(deps, ("set_versus", {"pin": [99]}))[:1]

        assert "no trial 99" in told
        assert deps.versus == self.VERSUS

    def test_the_model_is_shown_versus_only_when_it_can_be_changed(self) -> None:
        shown: list[str] = []

        def look(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
            shown.append(instructions(messages))
            return ModelResponse(parts=[TextPart("ok")])

        run_plot_agent(
            FunctionModel(look),
            make_deps(
                make_config(),
                versus=VersusState(vs_enabled=True, vs_range=None, vs_pinned=[4]),
            ),
        )
        run_plot_agent(FunctionModel(look), make_deps(make_config(), versus=None))

        assert "Versus mode is on: no range, 1 pinned (4)" in shown[0]
        assert "Versus mode" not in shown[1]

    def test_the_prompt_shows_how_to_ask_for_only_some_trials(self) -> None:
        _tools, prompt = TestWhatTheModelIsTold.offered_tools_and_prompt()

        assert "set_versus(failed_requirement=" in prompt
        assert "set_versus(input_outliers=" in prompt
        assert "no_range=true" in prompt
        assert "clear_pins=true" in prompt


class _Settings(BaseModel):
    sensai: SensAISettings = SensAISettings(enabled=True)


class TestChatRoute:
    @pytest.fixture
    def client(self, monkeypatch: pytest.MonkeyPatch) -> TestClient:
        monkeypatch.setattr(sensai_router, "MujocoMojoSettings", _Settings)
        app = FastAPI()
        app.include_router(sensai_router.router, prefix="/sensai")
        return TestClient(app, client=("127.0.0.1", 50000))

    @staticmethod
    def router_model(
        chat: Iterable[Step], specialist: Iterable[Step], name: str | None = None
    ) -> FunctionModel:
        """One model for all the agents: the chat agent routes to a specialist (the plot agent unless a test asks another), whose steps are scripted separately."""
        chat_steps, specialist_steps = iter(chat), iter(specialist)

        def function(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            # only the chat agent hands off, and which hand-offs it has varies
            # the tutorial agent can ask a specialist too, but it answers through an output tool
            is_chat_agent = not info.output_tools and any(
                t.name.startswith("ask_") for t in info.function_tools
            )
            return next(chat_steps if is_chat_agent else specialist_steps)(messages)

        async def stream(
            messages: list[ModelMessage], info: AgentInfo
        ) -> AsyncIterator[str | DeltaToolCalls]:
            for part in function(messages, info).parts:
                if isinstance(part, TextPart):
                    yield part.content
                elif isinstance(part, ToolCallPart):
                    yield {
                        0: DeltaToolCall(
                            name=part.tool_name, json_args=json.dumps(part.args)
                        )
                    }

        return FunctionModel(function, stream_function=stream, model_name=name)

    @staticmethod
    def result(response_text: str) -> dict[str, Any]:
        """The data of the `result` event in an SSE response."""
        event = ""
        for line in response_text.splitlines():
            if line.startswith("event:"):
                event = line.split(":", 1)[1].strip()
            elif line.startswith("data:") and event == "result":
                return json.loads(line.split(":", 1)[1].strip())
        raise AssertionError(f"no result event in: {response_text[:300]}")

    @staticmethod
    def error(response_text: str) -> dict[str, Any]:
        """The data of the `error` event in an SSE response."""
        event = ""
        for line in response_text.splitlines():
            if line.startswith("event:"):
                event = line.split(":", 1)[1].strip()
            elif line.startswith("data:") and event == "error":
                return json.loads(line.split(":", 1)[1].strip())
        raise AssertionError(f"no error event in: {response_text[:300]}")

    @staticmethod
    def seed(context: list[dict[str, Any]]) -> None:
        """Saves a chat whose next message carries `context`."""
        chat_store.append("t1", {"role": "user", "content": "first"}, title="t")
        chat_store.set_context("t1", context, None)

    @staticmethod
    def kept() -> list[dict[str, Any]]:
        """The conversation the chat goes on from."""
        chat = chat_store.get("t1")
        assert chat is not None and chat.context is not None
        return chat.context

    def chat(
        self,
        client: TestClient,
        monkeypatch: pytest.MonkeyPatch,
        model: Model,
        message: str = "do it",
        columns: list[str] | None = None,
        column_metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        monkeypatch.setattr(sensai_router, "build_fallback_model", lambda: model)
        response = client.post(
            "/sensai/chat",
            json={
                "chat_id": "t1",
                "message": message,
                "all_columns": COLUMNS if columns is None else columns,
                "column_metadata": column_metadata or {},
                "current_plot_config_json": make_config().model_dump_json(),
            },
        )
        assert response.status_code == 200
        return self.result(response.text)

    def test_a_reply_carries_the_conversation_to_go_on_from_and_how_full_the_context_is(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        model = self.router_model(
            [call("ask_plot_config_agent", request="rename"), say("Renamed it.")],
            [call("edit_plot_config", changes={"title": "hello"}), say("Renamed.")],
        )

        data = self.chat(client, monkeypatch, model, message="rename the plot")

        # the user's own words: the dashboard state goes with the message, not in it,
        # and the tool calls behind the reply are left out
        conversation = self.kept()
        assert [(e["role"], e["content"]) for e in conversation] == [
            ("user", "rename the plot"),
            ("assistant", "Renamed it."),
        ]
        # the answer carries the provider's count of the request it came from, instructions
        # and tool definitions included, which is what the context is measured from
        assert conversation[-1]["input_tokens"] > 0
        assert "input_tokens" not in conversation[0]
        assert 0 < data["context"]["fraction"] < 0.01
        # a scripted model has no context window of its own, so the window is a guess
        assert data["context"]["estimated"] is True

    def test_the_dashboard_state_goes_as_instructions(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        seen: list[tuple[str, str]] = []

        def look(messages: list[ModelMessage]) -> ModelResponse:
            last = messages[-1]
            assert isinstance(last, ModelRequest)
            prompt = next(p for p in last.parts if isinstance(p, UserPromptPart))
            seen.append((str(prompt.content), last.instructions or ""))
            return ModelResponse(parts=[TextPart("ok")])

        self.chat(client, monkeypatch, self.router_model([look], []), message="hi")

        prompt, told = seen[0]
        assert prompt == "hi"
        assert "[Current dashboard state]" in told

    def test_a_count_an_answer_carries_goes_back_to_the_model_with_it(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        seen: list[int] = []

        def look(messages: list[ModelMessage]) -> ModelResponse:
            seen.extend(
                m.usage.input_tokens for m in messages if isinstance(m, ModelResponse)
            )
            return ModelResponse(parts=[TextPart("ok")])

        monkeypatch.setattr(
            sensai_router, "build_fallback_model", lambda: self.router_model([look], [])
        )
        self.seed(
            [
                {"role": "user", "content": "first"},
                {
                    "role": "assistant",
                    "content": "one",
                    "input_tokens": 1500,
                    "output_tokens": 20,
                },
            ]
        )
        response = client.post(
            "/sensai/chat", json={"chat_id": "t1", "message": "and then?"}
        )

        assert response.status_code == 200
        assert seen == [1500]

    def test_only_the_latest_question_carries_its_instructions(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """They are what the answer's count was made with, and only the latest set counts, so earlier ones would only make the chat's saved conversation heavier."""
        model = self.router_model([say("ok")], [])
        monkeypatch.setattr(sensai_router, "build_fallback_model", lambda: model)
        self.seed(
            [
                {
                    "role": "user",
                    "content": "first",
                    "instructions": "old instructions",
                },
                {
                    "role": "assistant",
                    "content": "one",
                    "input_tokens": 900,
                    "output_tokens": 10,
                },
            ]
        )
        client.post("/sensai/chat", json={"chat_id": "t1", "message": "and then?"})

        conversation = self.kept()
        questions = [e for e in conversation if e["role"] == "user"]
        assert "instructions" not in questions[0]
        assert "You are SensAI" in questions[-1]["instructions"]

    def test_a_summary_in_the_history_is_sent_as_one(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        seen: list[list[str]] = []

        def look(messages: list[ModelMessage]) -> ModelResponse:
            seen.append(
                [
                    type(part).__name__
                    for message in messages
                    if isinstance(message, ModelRequest)
                    for part in message.parts
                ]
            )
            return ModelResponse(parts=[TextPart("ok")])

        monkeypatch.setattr(
            sensai_router, "build_fallback_model", lambda: self.router_model([look], [])
        )
        self.seed(
            [
                {"role": "user", "content": "first"},
                {"role": "summary", "content": "what was said before"},
                {"role": "assistant", "content": "latest"},
            ]
        )
        response = client.post(
            "/sensai/chat", json={"chat_id": "t1", "message": "and then?"}
        )

        assert response.status_code == 200
        assert seen[0][:2] == ["UserPromptPart", "CompactionPart"]
        assert {"role": "summary", "content": "what was said before"} in self.kept()

    @staticmethod
    def summarizer() -> FunctionModel:
        """A model that answers a summary request with "summary"."""

        def reply(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
            last = messages[-1]
            asked_for = last.instructions if isinstance(last, ModelRequest) else None
            assert asked_for and "summarization" in asked_for
            return ModelResponse(parts=[TextPart("summary")])

        return FunctionModel(reply)

    def test_compact_summarizes_all_but_the_first_and_latest_questions(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(sensai_router, "build_fallback_model", self.summarizer)
        history = [
            entry
            for number in range(4)
            for entry in (
                {"role": "user", "content": f"question {number}"},
                {"role": "assistant", "content": f"answer {number}"},
            )
        ]

        self.seed(history)
        response = client.post("/sensai/compact", json={"chat_id": "t1"})

        assert response.status_code == 200
        data = response.json()
        assert data["compacted"] is True
        saved = chat_store.get("t1")
        assert saved is not None
        assert saved.messages[-1]["content"] == data["note"]
        conversation = self.kept()
        assert conversation[0] == {"role": "user", "content": "question 0"}
        assert {"role": "summary", "content": "summary"} in conversation
        assert [(e["role"], e["content"]) for e in conversation[-2:]] == [
            (e["role"], e["content"]) for e in history[-2:]
        ]
        assert {"role": "user", "content": "question 1"} not in conversation
        assert data["context"]["fraction"] > 0

    def test_compact_leaves_a_conversation_with_nothing_to_summarize(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(sensai_router, "build_fallback_model", self.summarizer)
        history = [
            {"role": "user", "content": "question 0"},
            {"role": "assistant", "content": "answer 0"},
        ]

        self.seed(history)
        data = client.post("/sensai/compact", json={"chat_id": "t1"}).json()

        assert data["compacted"] is False
        assert data["note"].startswith("Nothing to summarize")
        assert self.kept() == history

    @staticmethod
    async def post_and_hang_up(
        app: ASGIApp, path: str, payload: dict[str, Any], hang_up: asyncio.Event
    ) -> None:
        """Posts `payload` to `app` and closes the connection once `hang_up` is set, as the chat's Stop button does."""
        sent = False

        async def receive() -> Message:
            nonlocal sent
            if not sent:
                sent = True
                body = json.dumps(payload).encode()
                return {"type": "http.request", "body": body, "more_body": False}
            await hang_up.wait()
            return {"type": "http.disconnect"}

        async def send(_message: Message) -> None:
            pass

        scope: Scope = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": path,
            "raw_path": path.encode(),
            "query_string": b"",
            "root_path": "",
            "headers": [(b"content-type", b"application/json")],
            "client": ("127.0.0.1", 1),
            "server": ("127.0.0.1", 80),
        }
        await asyncio.wait_for(app(scope, receive, send), 5)

    def test_a_finished_chat_request_is_left_to_close_its_streams(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        closed: list[bool] = []

        async def slow_close() -> None:
            await asyncio.sleep(0.05)
            closed.append(True)

        async def stream(
            _messages: list[ModelMessage], _info: AgentInfo
        ) -> AsyncIterator[str]:
            yield "Done."

        monkeypatch.setattr(sensai_router, "close_abandoned_streams", slow_close)
        monkeypatch.setattr(
            sensai_router,
            "build_fallback_model",
            lambda: FunctionModel(stream_function=stream),
        )

        client.post("/sensai/chat", json={"chat_id": "t1", "message": "hi"})

        assert closed == [True]

    def test_a_chat_request_the_browser_drops_stops_the_model(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        stopped: list[bool] = []

        async def scenario() -> None:
            writing, ended = asyncio.Event(), asyncio.Event()

            async def stream(
                _messages: list[ModelMessage], _info: AgentInfo
            ) -> AsyncIterator[str]:
                yield "Type "
                writing.set()
                try:
                    await asyncio.sleep(30)
                except asyncio.CancelledError:
                    stopped.append(True)
                    raise
                finally:
                    ended.set()

            monkeypatch.setattr(
                sensai_router,
                "build_fallback_model",
                lambda: FunctionModel(stream_function=stream),
            )
            await self.post_and_hang_up(
                client.app, "/sensai/chat", {"chat_id": "t1", "message": "hi"}, writing
            )
            await asyncio.wait_for(ended.wait(), 5)

        asyncio.run(scenario())

        assert stopped == [True]
        saved = chat_store.get("t1")
        assert saved is not None
        assert [(m["role"], m["content"]) for m in saved.messages] == [
            ("user", "hi"),
            ("assistant", "Type "),
        ]
        assert saved.messages[-1]["stopped"] is True
        assert not chat_store.is_busy("t1")

    def test_a_summary_the_browser_drops_stops_the_model(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        stopped: list[bool] = []

        async def scenario() -> None:
            asked, ended = asyncio.Event(), asyncio.Event()

            async def summarize(
                _messages: list[ModelMessage], _info: AgentInfo
            ) -> ModelResponse:
                asked.set()
                try:
                    await asyncio.sleep(30)
                except asyncio.CancelledError:
                    stopped.append(True)
                    raise
                finally:
                    ended.set()
                return ModelResponse(parts=[TextPart("summary")])

            monkeypatch.setattr(
                sensai_router,
                "build_fallback_model",
                lambda: FunctionModel(summarize),
            )
            history = [
                entry
                for number in range(4)
                for entry in (
                    {"role": "user", "content": f"question {number}"},
                    {"role": "assistant", "content": f"answer {number}"},
                )
            ]
            self.seed(history)
            await self.post_and_hang_up(
                client.app, "/sensai/compact", {"chat_id": "t1"}, asked
            )
            await asyncio.wait_for(ended.wait(), 5)

        asyncio.run(scenario())

        assert stopped == [True]

    def test_the_open_trial_goes_to_the_chat_agent_and_the_specialist(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        told: list[str] = []

        def route(messages: list[ModelMessage]) -> ModelResponse:
            told.append(instructions(messages))
            return call("ask_job_status_agent", request="how did this trial do?")(
                messages
            )

        def look(messages: list[ModelMessage]) -> ModelResponse:
            told.append(instructions(messages))
            return ModelResponse(parts=[TextPart("It passed.")])

        model = self.router_model([route, say("It passed.")], [look])
        monkeypatch.setattr(sensai_router, "build_fallback_model", lambda: model)

        response = client.post(
            "/sensai/chat",
            json={"chat_id": "t1", "message": "how did this go?", "trial_num": 12},
        )

        assert response.status_code == 200
        assert len(told) == 2
        assert all(
            '"this trial" or "the current trial" means trial 12' in t for t in told
        )
        assert "Trial: none open" not in told[0]

    def test_compact_is_refused_while_sensai_is_off(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            sensai_router,
            "MujocoMojoSettings",
            lambda: _Settings(sensai=SensAISettings(enabled=False)),
        )

        response = client.post("/sensai/compact", json={"chat_id": "t1"})

        assert response.status_code == 403

    def test_an_edit_sends_the_changed_plot(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        model = self.router_model(
            [call("ask_plot_config_agent", request="rename"), say("Renamed it.")],
            [call("edit_plot_config", changes={"title": "hello"}), say("Renamed.")],
        )

        data = self.chat(client, monkeypatch, model)

        expected = make_config().model_dump(mode="json")
        expected["title"] = "hello"
        assert data["routed_to"] == "plot_config"
        assert data["message"] == "Renamed it."
        assert (
            PlotConfig.model_validate(data["plot_config_update"]).model_dump(
                mode="json"
            )
            == expected
        )

    def test_the_script_goes_under_the_reply_as_a_python_block(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        model = self.router_model(
            [call("ask_plot_config_agent", request="script"), say("Here it is.")],
            [call("get_trendify_script"), say("It plots one signal.")],
        )

        data = self.chat(client, monkeypatch, model, message="give me the script")

        script = make_config().to_trendify_script()
        said, block, use = data["message"].partition(
            f"```python\n{script.rstrip()}\n```"
        )
        assert said == "Here it is.\n\n"
        assert block
        assert "`*velocity_records(trial)`" in use
        assert "**Export > Trendify Script** copies the same code." in use
        assert data["plot_config_update"] is None

    @pytest.mark.parametrize(
        "made_up",
        [
            "```python\nfrom trendify import Invented\n\nInvented().show()\n```",
            "  ```\nfrom trendify import Invented\n  ```",
            # a block the model never closed would swallow the real one under it
            "```python\nfrom trendify import Invented",
        ],
    )
    def test_code_the_model_made_up_is_taken_out_of_a_reply_with_the_script(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch, made_up: str
    ) -> None:
        model = self.router_model(
            [
                call("ask_plot_config_agent", request="script"),
                say(f"Here is how:\n\n{made_up}"),
            ],
            [call("get_trendify_script"), say("It plots one signal.")],
        )

        data = self.chat(
            client, monkeypatch, model, message="how do I plot this in a script?"
        )

        script = make_config().to_trendify_script()
        assert data["message"].startswith(
            f"Here is how:\n\n```python\n{script.rstrip()}\n```\n\n"
        )
        assert "Invented" not in data["message"]

    def test_a_reply_that_was_not_about_the_script_has_no_block(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        model = self.router_model(
            [call("ask_plot_config_agent", request="rename"), say("Renamed it.")],
            [call("edit_plot_config", changes={"title": "hello"}), say("Renamed.")],
        )

        data = self.chat(client, monkeypatch, model)

        assert data["message"] == "Renamed it."

    def test_the_descriptions_in_the_request_reach_the_signal_search(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        model = self.router_model(
            [call("ask_plot_config_agent", request="find it"), say("ok")],
            [call("find_signals", queries=["box1 angular velocity"]), say("found")],
        )

        data = self.chat(
            client,
            monkeypatch,
            model,
            column_metadata={
                SIGNAL: {
                    "description": "Angular velocity of body box1 in the world frame"
                }
            },
        )

        search = next(c for c in data["tool_calls"] if c["name"] == "find_signals")
        assert SIGNAL in search["result"]
        assert "Angular velocity of body box1" in search["result"]

    def test_the_update_changes_only_what_was_asked(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The update is the user's own config with the edit applied, so nothing the model did not mention can be mangled."""
        model = self.router_model(
            [call("ask_plot_config_agent", request="rename"), say("ok")],
            [call("edit_plot_config", changes={"title": "hello"}), say("ok")],
        )

        update = self.chat(client, monkeypatch, model)["plot_config_update"]

        assert list(update["yAxes"]) == [SIGNAL]
        assert update["yAxes"][SIGNAL]["filters"][0]["toUnit"] == "deg/s"
        assert update["xAxisTitle"] == ""

    def test_a_question_sends_no_update(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        model = self.router_model(
            [
                call("ask_plot_config_agent", request="what is plotted"),
                say("One signal."),
            ],
            [say("You plot one signal.")],
        )

        data = self.chat(client, monkeypatch, model)

        assert data["plot_config_update"] is None
        assert data["routed_to"] == "plot_config"

    def test_a_refused_edit_that_is_not_fixed_sends_no_update(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        model = self.router_model(
            [call("ask_plot_config_agent", request="x"), say("That did not work.")],
            [call("edit_plot_config", changes={"bogus": 1}), say("I could not.")],
        )

        assert self.chat(client, monkeypatch, model)["plot_config_update"] is None

    def test_a_refused_edit_the_model_keeps_repeating_is_explained_not_raised(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A model that sends the same refused edit until it runs out of tries used to fail the whole reply with a library error."""
        model = self.router_model(
            [call("ask_plot_config_agent", request="add box2")],
            [call("edit_plot_config", changes={"yAxes": None})] * 4,
        )

        data = self.chat(client, monkeypatch, model)

        assert data["message"].startswith("The last change could not be applied:")
        assert "yAxes cannot be null" in data["message"]
        assert "remove_signals" in data["message"]
        assert data["plot_config_update"] is None
        assert data["routed_to"] == "plot_config"

    def test_a_missing_profile_the_model_keeps_asking_for_is_explained(
        self,
        client: TestClient,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        monkeypatch.setattr(mosaic, "_get_profiles_dir", lambda: tmp_path)
        model = self.router_model(
            [call("ask_plot_config_agent", request="load nope")],
            [call("load_plot_config", name="nope")] * 3,
        )

        data = self.chat(client, monkeypatch, model)

        assert "No saved profile named 'nope'" in data["message"]
        assert data["plot_config_update"] is None

    def test_a_model_that_cannot_use_its_tools_is_told_so_without_failing(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        model = self.router_model(
            [call("ask_plot_config_agent", request="x")],
            [call("no_such_tool")] * 4,
        )

        data = self.chat(client, monkeypatch, model)

        assert data["message"] == (
            "The last change could not be applied: the plot-config agent could not finish."
        )

    def test_a_failed_plot_edit_is_the_reply_and_the_chat_model_is_not_asked_again(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The incident's loop: told the change failed, the chat model sent the same request to the plot agent again, each round costing the plot agent's four or more requests again, until the limit ended the message. Now the plot agent's reason is the reply and the chat model's one request is all it makes."""
        requests: list[int] = []

        def counted(step: Step) -> Step:
            def run(messages: list[ModelMessage]) -> ModelResponse:
                requests.append(1)
                return step(messages)

            return run

        model = self.router_model(
            [counted(call("ask_plot_config_agent", request="add box2"))],
            [counted(call("edit_plot_config", changes={"yAxes": None}))] * 4,
        )

        data = self.chat(client, monkeypatch, model)

        assert data["message"].startswith("The last change could not be applied:")
        assert data["routed_to"] == "plot_config"
        # the chat agent's one request and the plot agent's four, with none after
        assert len(requests) == 5

    def test_a_later_failure_is_not_blamed_on_an_earlier_refusal(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The first request was refused an edit and then answered in words, so its refusal is still on record. The second fails without being refused anything, so it must not repeat the first one's reason."""
        model = self.router_model(
            [
                call("ask_plot_config_agent", request="first"),
                call("ask_plot_config_agent", request="second"),
            ],
            [
                call("edit_plot_config", changes={"bogus": 1}),
                say("I could not."),
                *[call("no_such_tool")] * 4,
            ],
        )

        message = self.chat(client, monkeypatch, model)["message"]

        assert message == (
            "The last change could not be applied: the plot-config agent could not finish."
        )

    def test_each_edit_to_the_plot_is_sent_as_it_is_made(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        model = self.router_model(
            [call("ask_plot_config_agent", request="rename twice"), say("Renamed.")],
            [
                call("edit_plot_config", changes={"title": "One"}),
                call("edit_plot_config", changes={"title": "Two"}),
                say("Renamed."),
            ],
        )
        monkeypatch.setattr(sensai_router, "build_fallback_model", lambda: model)

        response = client.post(
            "/sensai/chat",
            json={
                "chat_id": "t1",
                "message": "rename twice",
                "all_columns": COLUMNS,
                "current_plot_config_json": make_config().model_dump_json(),
            },
        )

        blocks = response.text.split("\r\n\r\n")
        steps = [
            json.loads(b.split("data: ", 1)[1])["title"]
            for b in blocks
            if b.startswith("event: plot_config_update")
        ]
        assert steps == ["One", "Two"]
        assert self.result(response.text)["plot_config_update"]["title"] == "Two"

    def test_the_edits_before_a_failure_still_reach_the_plot(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """What the plot agent got right before it gave up is kept: the rename is in the update, and the reason is the reply."""
        model = self.router_model(
            [call("ask_plot_config_agent", request="rename and add")],
            [
                call("edit_plot_config", changes={"title": "Renamed"}),
                *[call("edit_plot_config", changes={"bogus": 1})] * 4,
            ],
        )

        data = self.chat(client, monkeypatch, model)

        assert data["plot_config_update"]["title"] == "Renamed"
        assert "bogus" in data["message"]

    def test_the_same_signal_on_another_body_is_added_next_to_the_plotted_one(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The request from the incident, with the call it needed."""
        model = self.router_model(
            [
                call("ask_plot_config_agent", request="add box2's angular velocity"),
                say("Added box2's angular velocity."),
            ],
            [
                call("add_signals", names=["Bodies/box2/xvelr:y"]),
                say("Added."),
            ],
        )

        data = self.chat(client, monkeypatch, model)

        assert list(data["plot_config_update"]["yAxes"]) == [
            SIGNAL,
            "Bodies/box2/xvelr:y",
        ]
        assert data["message"] == "Added box2's angular velocity."

    def test_a_signal_the_trial_has_is_added(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        model = self.router_model(
            [call("ask_plot_config_agent", request="add it"), say("Added.")],
            [
                call(
                    "edit_plot_config",
                    changes={"yAxes": {"Bodies/box2/xpos:x": {}}},
                ),
                say("Added."),
            ],
        )

        update = self.chat(client, monkeypatch, model)["plot_config_update"]

        assert list(update["yAxes"]) == [SIGNAL, "Bodies/box2/xpos:x"]

    def test_a_signal_is_added_after_a_null_edit_is_refused_and_the_plot_keeps_its_own(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The incident end to end: the model's first edit is the one that used to wipe the plot, and what the browser gets is the old signal plus the new one."""
        model = self.router_model(
            [call("ask_plot_config_agent", request="add box2"), say("Added box2.")],
            [
                call("edit_plot_config", changes={"yAxes": None}),
                call("edit_plot_config", changes={"yAxes": {"Bodies/box2/xpos:x": {}}}),
                say("Added."),
            ],
        )

        data = self.chat(client, monkeypatch, model)

        assert list(data["plot_config_update"]["yAxes"]) == [
            SIGNAL,
            "Bodies/box2/xpos:x",
        ]
        assert data["message"] == "Added box2."

    def test_a_signal_is_removed_with_remove_signals(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        model = self.router_model(
            [call("ask_plot_config_agent", request="drop it"), say("Dropped.")],
            [call("remove_signals", names=[SIGNAL]), say("Dropped.")],
        )

        update = self.chat(client, monkeypatch, model)["plot_config_update"]

        assert update["yAxes"] == {}
        assert update["title"] == "Velocity"

    def test_a_normal_edit_stays_well_inside_the_request_limit(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Route, look a signal up, get one refusal, correct it, answer and reply: six requests, and the limit is higher so a message with a mistake or two still finishes."""
        requests = 0

        def counted(step: Step) -> Step:
            def run(messages: list[ModelMessage]) -> ModelResponse:
                nonlocal requests
                requests += 1
                return step(messages)

            return run

        model = self.router_model(
            [
                counted(call("ask_plot_config_agent", request="add box2")),
                counted(say("Added.")),
            ],
            [
                counted(call("find_signals", queries=["box2"])),
                counted(call("edit_plot_config", changes={"yAxes": None})),
                counted(
                    call(
                        "edit_plot_config",
                        changes={"yAxes": {"Bodies/box2/xpos:x": {}}},
                    )
                ),
                counted(say("Added.")),
            ],
        )

        data = self.chat(client, monkeypatch, model)

        assert requests == 6
        assert requests < DEFAULT_MAX_REQUESTS
        assert data["message"] == "Added."

    def chat_error(
        self,
        client: TestClient,
        monkeypatch: pytest.MonkeyPatch,
        model: Model,
    ) -> str:
        """The `detail` of the `error` event a message ends with, after checking that no `result` was sent."""
        monkeypatch.setattr(sensai_router, "build_fallback_model", lambda: model)
        response = client.post(
            "/sensai/chat",
            json={
                "chat_id": "t1",
                "message": "add box2",
                "all_columns": COLUMNS,
                "current_plot_config_json": make_config().model_dump_json(),
            },
        )
        assert response.status_code == 200
        assert "event: result" not in response.text
        detail = self.error(response.text)["detail"]
        assert isinstance(detail, str)
        return detail

    def test_a_reply_the_model_cuts_off_is_an_error_that_keeps_what_arrived(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The model fails after sending a word. That used to end as a finished, one-word reply, with nothing to say it went wrong."""

        def whole(_messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
            return ModelResponse(parts=[TextPart("First words")])

        async def cut_off(
            _messages: list[ModelMessage], _info: AgentInfo
        ) -> AsyncIterator[str]:
            yield "First"
            raise RuntimeError("503 UNAVAILABLE: high demand")

        detail = self.chat_error(
            client, monkeypatch, FunctionModel(whole, stream_function=cut_off)
        )

        assert detail.startswith("The reply was cut off.\n\n503 UNAVAILABLE")
        assert detail.endswith("What the model had written:\n\nFirst")

    def test_a_providers_response_is_not_shown(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def whole(_messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
            return ModelResponse(parts=[TextPart("never sent")])

        async def refuse(
            _messages: list[ModelMessage], _info: AgentInfo
        ) -> AsyncIterator[str]:
            raise ModelHTTPError.for_category(
                ModelUnavailableError,
                status_code=503,
                model_name="gemini-flash",
                body={"error": {"code": 503, "message": "high demand"}},
            )
            yield ""

        detail = self.chat_error(
            client, monkeypatch, FunctionModel(whole, stream_function=refuse)
        )

        assert detail == "No response from model.\n\ngemini-flash: high demand"

    def test_a_model_that_fails_before_writing_anything_is_an_error(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def whole(_messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
            return ModelResponse(parts=[TextPart("never sent")])

        async def refuse(
            _messages: list[ModelMessage], _info: AgentInfo
        ) -> AsyncIterator[str]:
            raise RuntimeError("503 UNAVAILABLE: high demand")
            yield ""

        detail = self.chat_error(
            client, monkeypatch, FunctionModel(whole, stream_function=refuse)
        )

        assert detail == "No response from model.\n\n503 UNAVAILABLE: high demand"

    @pytest.mark.parametrize(
        ("ask", "tool", "args", "while_", "advice", "not_said"),
        [
            (
                "ask_plot_config_agent",
                "find_signals",
                {"queries": ["box"]},
                "while changing the plot",
                "The plot was left as it was",
                "job",
            ),
            (
                "ask_job_status_agent",
                "get_job_summary",
                {},
                "while looking at the job",
                "a narrower question",
                "plot",
            ),
            (
                "ask_column_manifest_agent",
                "get_available_signals",
                {},
                "while looking up signals",
                "one kind of signal",
                "plot",
            ),
            (
                "ask_docs_agent",
                "search_docs",
                {"query": "slurm"},
                "while looking through the docs",
                "one thing at a time",
                "plot",
            ),
            (
                "ask_lab_agent",
                "describe_operations",
                {"operation": "clip"},
                "while working on the lab",
                "The lab was left as it was",
                "plot",
            ),
        ],
    )
    def test_a_specialist_that_never_stops_is_cut_off_with_the_plot_left_alone(
        self,
        client: TestClient,
        monkeypatch: pytest.MonkeyPatch,
        ask: str,
        tool: str,
        args: dict[str, Any],
        while_: str,
        advice: str,
        not_said: str,
    ) -> None:
        """The incident made 43 model calls for one message. The specialists share the message's count, so the limit counts the chat agent and whichever specialist it asked together."""
        requests: list[int] = []

        def counted(step: Step) -> Step:
            def run(messages: list[ModelMessage]) -> ModelResponse:
                requests.append(1)
                return step(messages)

            return run

        model = self.router_model(
            itertools.repeat(counted(call(ask, request="add box2"))),
            itertools.repeat(counted(call(tool, **args))),
        )

        detail = self.chat_error(client, monkeypatch, model)

        assert f"stopped after {DEFAULT_MAX_REQUESTS} model requests" in detail
        assert while_ in detail
        assert advice in detail
        # the message must describe what was actually going on: a job question
        # was once told that "the plot was left as it was"
        assert not_said not in detail
        assert len(requests) <= DEFAULT_MAX_REQUESTS

    def test_a_chat_agent_that_never_stops_is_cut_off_by_its_own_limit(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Here the specialist answers at once each time, so it is the chat agent's own request that goes over the limit."""
        requests: list[int] = []

        def counted(step: Step) -> Step:
            def run(messages: list[ModelMessage]) -> ModelResponse:
                requests.append(1)
                return step(messages)

            return run

        model = self.router_model(
            itertools.repeat(counted(call("ask_plot_config_agent", request="again"))),
            itertools.repeat(counted(say("nothing to do"))),
        )

        detail = self.chat_error(client, monkeypatch, model)

        assert f"stopped after {DEFAULT_MAX_REQUESTS} model requests" in detail
        assert len(requests) == DEFAULT_MAX_REQUESTS

    def test_the_result_names_the_model_that_answered(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        model = self.router_model(
            [call("ask_plot_config_agent", request="rename"), say("Renamed.")],
            [call("edit_plot_config", changes={"title": "x"}), say("Renamed.")],
            name="gemini-test-flash",
        )

        data = self.chat(client, monkeypatch, model)

        assert data["model"] == "gemini-test-flash"

    def test_the_model_is_the_one_of_the_chain_that_answered_not_the_chain(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The first model fails, so the second answers, and that is the name shown, which is what tells a reader a fallback was used."""

        def refuse(_messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
            raise ModelAPIError("first-model", "rate limited")

        async def refuse_stream(
            _messages: list[ModelMessage], _info: AgentInfo
        ) -> AsyncIterator[str]:
            raise ModelAPIError("first-model", "rate limited")
            yield ""

        first = FunctionModel(
            refuse, stream_function=refuse_stream, model_name="first-model"
        )
        second = self.router_model(
            [call("ask_plot_config_agent", request="rename"), say("Renamed.")],
            [call("edit_plot_config", changes={"title": "x"}), say("Renamed.")],
            name="second-model",
        )

        data = self.chat(client, monkeypatch, FallbackModel(first, second))

        assert data["message"] == "Renamed."
        assert data["model"] == "second-model"

    def test_the_model_is_the_one_behind_the_final_reply_when_the_chain_switches_midway(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The first model routes the request and is then rate limited, so the second writes the reply. The name is the second's, not the one that answered first."""
        calls = 0
        route = {"request": "rename", "asks_how": False}

        def flaky(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
            nonlocal calls
            calls += 1
            raise ModelAPIError("first-model", "rate limited")

        async def flaky_stream(
            _messages: list[ModelMessage], _info: AgentInfo
        ) -> AsyncIterator[str | DeltaToolCalls]:
            nonlocal calls
            calls += 1
            if calls > 1:
                raise ModelAPIError("first-model", "rate limited")
            yield {
                0: DeltaToolCall(
                    name="ask_plot_config_agent", json_args=json.dumps(route)
                )
            }

        first = FunctionModel(
            flaky, stream_function=flaky_stream, model_name="first-model"
        )
        second = self.router_model(
            [say("Renamed.")],
            [call("edit_plot_config", changes={"title": "x"}), say("Renamed.")],
            name="second-model",
        )

        data = self.chat(client, monkeypatch, FallbackModel(first, second))

        assert data["message"] == "Renamed."
        assert data["model"] == "second-model"

    def test_a_reply_the_server_wrote_has_no_model(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """When the plot agent gives up its reason is the reply as it is, so no model wrote it and none is claimed."""
        model = self.router_model(
            [call("ask_plot_config_agent", request="x")],
            [call("edit_plot_config", changes={"bogus": 1})] * 4,
            name="gemini-test-flash",
        )

        data = self.chat(client, monkeypatch, model)

        assert data["message"].startswith("The last change could not be applied:")
        assert data["model"] is None

    def test_an_undo_has_no_model(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def refuse(_messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
            raise AssertionError("the model must not be called for an undo")

        data = self.chat(
            client, monkeypatch, FunctionModel(refuse), message="undo that"
        )

        assert data.get("model") is None

    def test_a_how_to_question_is_answered_from_the_docs(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        answer = (
            "Submit it with `submit_slurm`. See [Running Jobs]"
            "(https://hydrowelder.github.io/mujoco-mojo/user-guides/workflow/running-jobs/running-jobs/)."
        )
        model = self.router_model(
            [call("ask_docs_agent", request="how do I submit to SLURM?"), say(answer)],
            [
                call("search_docs", query="submit a job to SLURM"),
                call("read_docs", path="workflow/running-jobs/running-jobs.md"),
                say(answer),
            ],
            name="gemini-test-flash",
        )

        data = self.chat(
            client, monkeypatch, model, message="how do I submit to SLURM?"
        )

        assert data["message"] == answer
        assert data["routed_to"] == "docs"
        assert data["plot_config_update"] is None
        assert data["model"] == "gemini-test-flash"

    def test_a_how_to_answer_reaches_the_chat_agent_whole(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """What the docs agent writes is what the chat agent is handed, code block and link included, for it to pass on."""
        answer = "Run it:\n\n```python\nrunner.run()\n```\n\nSee [Running Jobs](https://x.test/)."
        handed: list[Any] = []

        def relay(messages: list[ModelMessage]) -> ModelResponse:
            handed.extend(tool_results(messages))
            return ModelResponse(parts=[TextPart("relayed")])

        model = self.router_model(
            [call("ask_docs_agent", request="how do I run?"), relay], [say(answer)]
        )

        self.chat(client, monkeypatch, model)

        assert handed == [answer]

    def test_the_docs_agent_is_asked_once_a_message(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        handed: list[Any] = []

        def again(messages: list[ModelMessage]) -> ModelResponse:
            return call("ask_docs_agent", request="how do I add a line?")(messages)

        def relay(messages: list[ModelMessage]) -> ModelResponse:
            handed.extend(tool_results(messages))
            return ModelResponse(parts=[TextPart("relayed")])

        model = self.router_model(
            [call("ask_docs_agent", request="how do I draw?"), again, relay],
            # one answer only: a second run of the docs agent would find no step left
            [say("Use the Shapes button.")],
        )

        self.chat(client, monkeypatch, model)

        assert handed[-1].startswith("The docs agent has already answered")
        assert handed[-1].endswith("Use the Shapes button.")

    @staticmethod
    def chat_offers(
        deps: SensAIDeps,
        history: list[ModelMessage] | None = None,
        message: str = "hi",
    ) -> tuple[list[str], str]:
        """The tools the chat agent offers the model, and the instructions it sends with the request."""
        tools: list[str] = []
        prompt: list[str] = []

        def look(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            tools.extend(t.name for t in info.function_tools)
            prompt.append(instructions(messages))
            return ModelResponse(parts=[TextPart("ok")])

        asyncio.run(
            chat_agent.run(
                message, model=FunctionModel(look), deps=deps, message_history=history
            )
        )
        return tools, prompt[0]

    def test_the_chat_agent_is_told_to_send_how_to_questions_to_the_docs_agent(
        self,
    ) -> None:
        tools, prompt = self.chat_offers(make_deps(None))

        assert "ask_docs_agent" in tools
        assert "go to ask_docs_agent" in prompt
        assert "reply with it word for word" in prompt
        assert "Your limits on length and code blocks do not apply to it" in prompt
        assert "turned off" not in prompt

    def test_the_chat_agent_keeps_its_instructions_after_the_first_message(
        self,
    ) -> None:
        """pydantic-ai leaves a system prompt out of a run given message history, which is every message after a chat's first one, and the chat agent lost its routing rules there."""
        history: list[ModelMessage] = [
            ModelRequest(parts=[UserPromptPart("how far along is the job?")]),
            ModelResponse(parts=[TextPart("Half done.")]),
        ]

        _tools, prompt = self.chat_offers(make_deps(None), history)

        assert "route every such request" in prompt
        assert "go to ask_docs_agent" in prompt

    @pytest.mark.parametrize("diagrams", [True, False])
    def test_the_agents_hear_of_diagrams_only_when_they_can_be_drawn(
        self, diagrams: bool
    ) -> None:
        deps = make_deps(None)
        deps.diagrams = diagrams
        # the chat agent's request, then the docs agent's, whose answer the chat agent passes on word for word
        seen: list[str] = []

        def look(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            seen.append(instructions(messages))
            if len(seen) == 1:
                return call("ask_docs_agent", request="how?")(messages)
            return say("ok")(messages)

        asyncio.run(chat_agent.run("how?", model=FunctionModel(look), deps=deps))

        assert ["mermaid" in prompt for prompt in seen[:2]] == [diagrams, diagrams]

    @pytest.mark.parametrize(
        ("feature", "tool", "title"),
        [
            ("docs", "ask_docs_agent", "Docs"),
            ("job_status", "ask_job_status_agent", "Job Status"),
            ("signals", "ask_column_manifest_agent", "Signals"),
            ("plot", "ask_plot_config_agent", "Plot"),
            ("lab", "ask_lab_agent", "Signal Lab"),
        ],
    )
    def test_a_feature_turned_off_is_not_offered_and_the_model_is_told(
        self, feature: str, tool: str, title: str
    ) -> None:
        deps = make_deps(None)
        deps.features = SensAIFeatures.model_validate({feature: False})

        tools, prompt = self.chat_offers(deps)

        assert tool not in tools
        assert len(tools) == 4
        assert (
            f"turned off in the user's settings, so you have no tool for them: {title}."
            in prompt
        )
        assert "SensAI > Features" in prompt
        assert ("go to ask_docs_agent" in prompt) == (feature != "docs")

    def test_a_signal_the_trial_lacks_is_refused_because_the_browser_sent_its_columns(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        model = self.router_model(
            [call("ask_plot_config_agent", request="add it"), say("No.")],
            [
                call("edit_plot_config", changes={"yAxes": {"Bodies/box9/xpos:x": {}}}),
                say("There is no such signal."),
            ],
        )

        assert self.chat(client, monkeypatch, model)["plot_config_update"] is None

    def test_undo_makes_no_model_call(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def refuse(_messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
            raise AssertionError("the model must not be called for an undo")

        data = self.chat(
            client, monkeypatch, FunctionModel(refuse), message="undo that"
        )

        assert data["routed_to"] == "undo"
        assert data["plot_config_update"] is None

    @staticmethod
    def events(response_text: str) -> list[tuple[str, dict[str, Any]]]:
        """Every event in an SSE response, in the order it was sent."""
        found: list[tuple[str, dict[str, Any]]] = []
        event = ""
        for line in response_text.splitlines():
            if line.startswith("event:"):
                event = line.split(":", 1)[1].strip()
            elif line.startswith("data:"):
                found.append((event, json.loads(line.split(":", 1)[1].strip())))
        return found

    def post(
        self,
        client: TestClient,
        monkeypatch: pytest.MonkeyPatch,
        model: Model,
        message: str = "do it",
        versus: dict[str, Any] | None = None,
    ) -> str:
        """The body of the response to one chat message."""
        monkeypatch.setattr(sensai_router, "build_fallback_model", lambda: model)
        response = client.post(
            "/sensai/chat",
            json={
                "chat_id": "t1",
                "message": message,
                "all_columns": COLUMNS,
                "current_plot_config_json": make_config().model_dump_json(),
                "versus": versus,
            },
        )
        assert response.status_code == 200
        return response.text

    def test_the_reply_lists_the_tool_calls_the_chat_agent_and_the_specialist_made(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        model = self.router_model(
            [call("ask_plot_config_agent", request="rename"), say("Renamed it.")],
            [call("edit_plot_config", changes={"title": "hello"}), say("Renamed.")],
        )

        calls = self.chat(client, monkeypatch, model)["tool_calls"]

        assert [(c["id"], c["agent"], c["name"], c["status"]) for c in calls] == [
            (1, "chat", "ask_plot_config_agent", "ok"),
            (2, "plot_config", "edit_plot_config", "ok"),
        ]
        assert json.loads(calls[0]["args"]) == {"request": "rename", "asks_how": False}
        assert json.loads(calls[1]["args"]) == {"changes": {"title": "hello"}}
        assert calls[1]["result"]

    @pytest.mark.parametrize(
        ("ask", "tool", "args", "agent", "finish"),
        [
            (
                "ask_plot_config_agent",
                "find_signals",
                {"queries": ["velocity"]},
                "plot_config",
                say("Found it."),
            ),
            (
                "ask_column_manifest_agent",
                "get_available_signals",
                {},
                "column_manifest",
                # this agent ends by returning the manifest, which is an output tool and not a call to list
                call("final_result"),
            ),
            (
                "ask_docs_agent",
                "search_docs",
                {"query": "slurm"},
                "docs",
                say("Found it."),
            ),
            (
                "ask_lab_agent",
                "describe_operations",
                {"operation": "clip"},
                "lab",
                say("It clamps."),
            ),
            (
                "ask_job_status_agent",
                "get_job_summary",
                {},
                "job_status",
                say("Found it."),
            ),
        ],
    )
    def test_each_specialists_own_calls_are_labeled_with_its_route(
        self,
        client: TestClient,
        monkeypatch: pytest.MonkeyPatch,
        ask: str,
        tool: str,
        args: dict[str, Any],
        agent: str,
        finish: Step,
    ) -> None:
        """The route names are written in the chat agent's tools and in the router, so this fails if the two drift apart."""
        model = self.router_model(
            [call(ask, request="x"), say("Done.")],
            [call(tool, **args), finish],
        )

        data = self.chat(client, monkeypatch, model)

        assert [c["agent"] for c in data["tool_calls"]] == ["chat", agent]
        assert data["routed_to"] == agent

    def test_a_question_with_no_tools_has_an_empty_list(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        model = self.router_model([say("Hello.")], [])

        assert self.chat(client, monkeypatch, model)["tool_calls"] == []

    def test_a_refused_edit_is_listed_as_rejected_with_the_reason(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        model = self.router_model(
            [call("ask_plot_config_agent", request="x"), say("Could not.")],
            [call("edit_plot_config", changes={"bogus": 1}), say("I could not.")],
        )

        calls = self.chat(client, monkeypatch, model)["tool_calls"]

        edit = calls[1]
        assert edit["name"] == "edit_plot_config"
        assert edit["status"] == "rejected"
        assert "bogus" in edit["result"]

    def test_the_calls_are_streamed_as_they_start_and_end_before_the_reply(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        model = self.router_model(
            [call("ask_plot_config_agent", request="rename"), say("Renamed it.")],
            [call("edit_plot_config", changes={"title": "hello"}), say("Renamed.")],
        )

        events = self.events(self.post(client, monkeypatch, model))
        names = [name for name, _ in events]

        # the delegation starts first, then the specialist's call begins and ends, then the
        # delegation ends, all before the chat agent's own words
        starts = [data for name, data in events if name == "tool_start"]
        ends = [data for name, data in events if name == "tool_end"]
        assert [s["name"] for s in starts] == [
            "ask_plot_config_agent",
            "edit_plot_config",
        ]
        assert [e["id"] for e in ends] == [2, 1]
        assert all(e["status"] == "ok" for e in ends)
        assert names.index("tool_end") < names.index("text_delta")
        assert names[-1] == "result"
        # the label for the thinking indicator is still sent for the hand-off
        assert ("tool_call", {"label": "Reading the plot configuration..."}) in events

    def test_a_plot_agent_that_gave_up_still_lists_what_it_tried(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The hand-off never returns (it raises, and its reason is the reply), so it is closed as failed, with the refused edits under it."""
        model = self.router_model(
            [call("ask_plot_config_agent", request="add box2")],
            [call("edit_plot_config", changes={"yAxes": None})] * 4,
        )

        calls = self.chat(client, monkeypatch, model)["tool_calls"]

        assert calls[0]["name"] == "ask_plot_config_agent"
        assert calls[0]["status"] == "failed"
        assert calls[0]["result"] is None
        edits = [c["status"] for c in calls[1:]]
        # each refused edit is told to the model, and the one it was about to retry when
        # it ran out of tries was never answered
        assert edits[:-1] == ["rejected"] * (len(edits) - 1)
        assert "rejected" in edits
        assert edits[-1] == "failed"

    def test_a_message_stopped_at_the_request_limit_lists_what_it_tried(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        model = self.router_model(
            itertools.repeat(call("ask_job_status_agent", request="longest")),
            itertools.repeat(call("get_job_summary")),
        )

        text = self.post(client, monkeypatch, model)

        error = self.error(text)
        assert "stopped after" in error["detail"]
        calls = error["tool_calls"]
        assert calls
        assert {c["agent"] for c in calls} == {"chat", "job_status"}
        # the call the limit cut short is not left looking as if it were still running
        assert "running" not in {c["status"] for c in calls}

    def test_an_undo_lists_no_tool_calls(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def refuse(_messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
            raise AssertionError("the model must not be called for an undo")

        data = self.chat(
            client, monkeypatch, FunctionModel(refuse), message="undo that"
        )

        assert "tool_calls" not in data

    def test_a_versus_change_is_sent_to_the_browser(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        model = self.router_model(
            [call("ask_plot_config_agent", request="compare 3"), say("Done.")],
            [call("set_versus", pin=[3]), say("Done.")],
        )

        text = self.post(
            client,
            monkeypatch,
            model,
            versus={"vsEnabled": False, "vsRange": [0, 2], "vsPinned": []},
        )

        assert self.result(text)["versus_update"] == {
            "vsEnabled": True,
            "vsRange": [0, 2],
            "vsPinned": [3],
        }

    def test_versus_is_not_sent_when_the_message_changed_nothing_in_it(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        model = self.router_model(
            [call("ask_plot_config_agent", request="what is plotted"), say("One.")],
            [say("One signal.")],
        )

        text = self.post(
            client,
            monkeypatch,
            model,
            versus={"vsEnabled": False, "vsRange": [0, 2], "vsPinned": []},
        )

        assert self.result(text)["versus_update"] is None

    def test_a_message_from_a_page_with_no_trial_viewer_cannot_change_versus(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        model = self.router_model(
            [call("ask_plot_config_agent", request="compare 3"), say("Cannot.")],
            [call("set_versus", pin=[3]), say("Cannot.")],
        )

        assert (
            self.result(self.post(client, monkeypatch, model))["versus_update"] is None
        )

    def test_what_the_browser_sends_reaches_the_agent(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        seen: list[str] = []

        def look(messages: list[ModelMessage]) -> ModelResponse:
            seen.append(instructions(messages))
            return ModelResponse(parts=[TextPart("ok")])

        model = self.router_model(
            [call("ask_plot_config_agent", request="what is versus"), say("Off.")],
            [look],
        )

        self.post(
            client,
            monkeypatch,
            model,
            versus={"vsEnabled": True, "vsRange": [4, 1], "vsPinned": [9, 7]},
        )

        assert "Versus mode is on: range 1-4, 2 pinned (7, 9)" in seen[0]

    @staticmethod
    def with_settings(
        monkeypatch: pytest.MonkeyPatch,
        *,
        max_requests: int = DEFAULT_MAX_REQUESTS,
        max_versus_trials: int = DEFAULT_MAX_VERSUS_TRIALS,
    ) -> None:
        sensai = SensAISettings(
            enabled=True,
            max_requests=max_requests,
            max_versus_trials=max_versus_trials,
        )
        settings = _Settings(sensai=sensai)
        monkeypatch.setattr(sensai_router, "MujocoMojoSettings", lambda: settings)

    @pytest.mark.parametrize("limit", [3, 20])
    def test_the_request_limit_is_the_one_in_settings(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch, limit: int
    ) -> None:
        """A looping model is stopped at whatever `sensai.max_requests` says, lower or higher than the default."""
        self.with_settings(monkeypatch, max_requests=limit)
        requests: list[int] = []

        def counted(step: Step) -> Step:
            def run(messages: list[ModelMessage]) -> ModelResponse:
                requests.append(1)
                return step(messages)

            return run

        model = self.router_model(
            itertools.repeat(counted(call("ask_plot_config_agent", request="again"))),
            itertools.repeat(counted(say("nothing to do"))),
        )

        error = self.error(self.post(client, monkeypatch, model))

        assert f"stopped after {limit} model requests" in error["detail"]
        assert len(requests) == limit
        assert error["limit"] is True

    def test_an_error_that_is_not_the_limit_is_not_marked_as_it(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Continue is offered only for the limit, since going on from another error would only repeat it."""
        model = self.router_model([say("")], [say("")])

        error = self.error(self.post(client, monkeypatch, model))

        assert error["limit"] is False

    def test_the_versus_limit_is_the_one_in_settings(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self.with_settings(monkeypatch, max_versus_trials=2)
        model = self.router_model(
            [call("ask_plot_config_agent", request="compare"), say("Done.")],
            [call("set_versus", pin=[5, 6, 7, 8], no_range=True), say("Done.")],
        )

        text = self.post(
            client,
            monkeypatch,
            model,
            versus={"vsEnabled": False, "vsRange": [0, 2], "vsPinned": []},
        )

        assert self.result(text)["versus_update"]["vsPinned"] == [5, 6]


class TestTutorialMode:
    """The Show me button: when the chat agent says a message asks how to do something, a tour of the controls the browser sent is planned from the reply, and nothing is changed."""

    CONTROLS: ClassVar = [
        {"name": "Manage Notes", "area": "Plot", "shown": True},
        {"name": "Add", "area": "Notes", "shown": False},
    ]
    STEPS: ClassVar = [
        {
            "name": "Manage Notes",
            "area": "Plot",
            "say": "Open the notes.",
            "page": "",
            "id": "",
        },
        {"name": "Add", "area": "Notes", "say": "Start one.", "page": "", "id": ""},
    ]
    SHOW = staticmethod(
        call(
            "final_result_show_steps",
            controls=["Plot > Manage Notes", "Add"],
            explanations=["Open the notes.", "Start one."],
        )
    )
    ASK = staticmethod(
        call("ask_docs_agent", request="how do I add a note?", asks_how=True)
    )
    client = TestChatRoute.client

    def chat(
        self,
        client: TestClient,
        monkeypatch: pytest.MonkeyPatch,
        chat: Iterable[Step],
        specialist: Iterable[Step],
        message: str = "how do I add a note?",
    ) -> dict[str, Any]:
        model = TestChatRoute.router_model(chat, specialist)
        monkeypatch.setattr(sensai_router, "build_fallback_model", lambda: model)
        response = client.post(
            "/sensai/chat",
            json={
                "chat_id": "t1",
                "message": message,
                "page": "trial_viewer",
                "controls": self.CONTROLS,
            },
        )
        assert response.status_code == 200
        return TestChatRoute.result(response.text)

    def test_a_reply_carries_the_steps_after_a_wrong_control_is_put_right(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        refused: list[Any] = []

        def put_right(messages: list[ModelMessage]) -> ModelResponse:
            refused.extend(tool_results(messages))
            return self.SHOW(messages)

        wrong = call(
            "final_result_show_steps", controls=["Notes"], explanations=["Open."]
        )

        data = self.chat(
            client,
            monkeypatch,
            [self.ASK, say("Use the Notes Editor.")],
            [say("Use the Notes Editor."), wrong, put_right],
        )

        assert data["tour"] == self.STEPS
        assert 'There is no control "Notes"' in refused[0]

    def test_the_tour_is_planned_from_the_reply_which_still_names_the_route(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        told: list[str] = []

        def plan(messages: list[ModelMessage]) -> ModelResponse:
            told.append(instructions(messages))
            return self.SHOW(messages)

        data = self.chat(
            client,
            monkeypatch,
            [self.ASK, say("Use the Notes Editor.")],
            [say("Use the Notes Editor."), plan],
        )

        assert data["routed_to"] == "docs"
        assert data["tour"] == self.STEPS
        assert "Use the Notes Editor." in told[0]
        assert "Plot > Manage Notes\nNotes > Add  (not showing yet)" in told[0]

    def test_the_planner_asks_the_job_agent_which_trial_is_meant(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        told: list[Any] = []

        def show(messages: list[ModelMessage]) -> ModelResponse:
            told.extend(tool_results(messages))
            return call(
                "final_result_show_steps",
                controls=["Failed Trials > Trial [7]"],
                explanations=["Open the trial that failed."],
            )(messages)

        def look_up(_messages: list[ModelMessage]) -> ModelResponse:
            # not `call`, which adds the chat agent's `asks_how` to every hand-off
            args = {"request": "which trial failed most recently?"}
            return ModelResponse(parts=[ToolCallPart("ask_job_status_agent", args)])

        data = self.chat(
            client,
            monkeypatch,
            [self.ASK, say("Open it from the Monitor.")],
            [
                say("Open it from the Monitor."),
                look_up,
                say("Trial 7 failed most recently."),
                show,
            ],
        )

        assert told == ["Trial 7 failed most recently."]
        assert [(s["name"], s["id"]) for s in data["tour"]] == [("Trial", "7")]
        assert ("tutorial", "ask_job_status_agent") in [
            (c["agent"], c["name"]) for c in data["tool_calls"]
        ]

    def test_a_model_that_cannot_write_the_steps_still_answers(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        wrong = call("final_result_show_steps", controls=["Nope"], explanations=["No."])

        data = self.chat(
            client,
            monkeypatch,
            [self.ASK, say("Like so.")],
            [say("Like so."), *[wrong] * 6],
        )

        assert data["message"] == "Like so."
        assert data["tour"] == []

    def test_a_how_to_question_handed_to_the_plot_tool_changes_nothing(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        told: list[Any] = []

        def then_the_docs(messages: list[ModelMessage]) -> ModelResponse:
            told.extend(tool_results(messages))
            return self.ASK(messages)

        data = self.chat(
            client,
            monkeypatch,
            [
                call("ask_plot_config_agent", request="line style", asks_how=True),
                then_the_docs,
                say("Use the Notes Editor."),
            ],
            [say("Use the Notes Editor."), self.SHOW],
        )

        assert "Nothing was done" in told[0]
        assert "Call ask_docs_agent" in told[0]
        assert data["plot_config_update"] is None
        assert data["tour"] == self.STEPS

    def test_a_message_that_does_not_ask_how_gets_no_tour(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        data = self.chat(
            client,
            monkeypatch,
            [call("ask_docs_agent", request="what is a note?"), say("Some text.")],
            [say("Some text.")],
            message="what is a note?",
        )

        assert data["tour"] == []

    def test_a_tour_that_fails_leaves_the_answer(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def fail(_messages: list[ModelMessage]) -> ModelResponse:
            raise ModelAPIError("test-model", "overloaded")

        data = self.chat(
            client,
            monkeypatch,
            [self.ASK, say("Use the Notes Editor.")],
            [say("Use the Notes Editor."), fail],
        )

        assert data["message"] == "Use the Notes Editor."
        assert data["tour"] == []

    def test_the_model_has_to_say_whether_a_message_asks_how(self) -> None:
        required: dict[str, list[str]] = {}

        def look(_messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            for tool in info.function_tools:
                required[tool.name] = tool.parameters_json_schema.get("required", [])
            return ModelResponse(parts=[TextPart("ok")])

        asyncio.run(
            chat_agent.run("hi", model=FunctionModel(look), deps=make_deps(None))
        )

        # a new hand-off without it could answer a how-to with no Show me
        hand_offs = [name for name in required if name.startswith("ask_")]
        assert len(hand_offs) >= 4
        assert all("asks_how" in required[name] for name in hand_offs)

    @pytest.mark.parametrize("on", [True, False])
    def test_the_button_is_mentioned_only_with_the_feature_on_and_controls_to_point_at(
        self, on: bool
    ) -> None:
        deps = make_deps(None)
        deps.features = SensAIFeatures(tutorial=on)

        _, prompt = TestChatRoute.chat_offers(deps)
        deps.controls = [PageControl(name="Undo", shown=True)]
        _, prompt_with = TestChatRoute.chat_offers(deps)

        assert "Show me button" not in prompt
        assert ("Show me button" in prompt_with) == on
        # off, it only takes away a button, so the model is not told to refuse anything
        assert "turned off" not in prompt_with


class TestLogging:
    """A message that goes wrong has to be diagnosable from the log alone: what the model asked for and why it was refused."""

    def test_the_edit_the_model_sent_and_its_refusal_are_logged(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        caplog.set_level(logging.INFO)

        run_plot_agent(
            scripted(call("edit_plot_config", changes={"yAxes": None}), say("gave up")),
            make_deps(make_config()),
        )

        assert '{"yAxes": null}' in caplog.text
        assert "refused: yAxes cannot be null" in caplog.text

    def test_a_removal_and_its_refusal_are_logged(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        caplog.set_level(logging.INFO)

        run_plot_agent(
            scripted(call("remove_signals", names=["nope"]), say("gave up")),
            make_deps(make_config()),
        )

        assert "remove_signals: ['nope']" in caplog.text
        assert "remove_signals refused: Not plotted" in caplog.text

    def test_a_signal_search_and_what_it_found_are_logged(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        caplog.set_level(logging.INFO)

        run_plot_agent(
            scripted(call("find_signals", queries=["box2 xvelr"]), say("ok")),
            make_deps(make_config()),
        )

        assert "find_signals 'box2 xvelr': 1 match(es)" in caplog.text

    def test_an_added_signal_and_its_refusal_are_logged(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        caplog.set_level(logging.INFO)

        run_plot_agent(
            scripted(call("add_signals", names=["nope"]), say("gave up")),
            make_deps(make_config()),
        )

        assert 'SensAI add_signals: {"yAxes": {"nope": {}}}' in caplog.text
        assert "SensAI add_signals refused:" in caplog.text

    def test_the_plot_agent_giving_up_is_logged_with_its_reason(
        self,
        caplog: pytest.LogCaptureFixture,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        caplog.set_level(logging.INFO)
        app = FastAPI()
        monkeypatch.setattr(sensai_router, "MujocoMojoSettings", _Settings)
        app.include_router(sensai_router.router, prefix="/sensai")
        model = TestChatRoute.router_model(
            [call("ask_plot_config_agent", request="x")],
            [call("edit_plot_config", changes={"bogus": 1})] * 4,
        )
        monkeypatch.setattr(sensai_router, "build_fallback_model", lambda: model)

        TestClient(app, client=("127.0.0.1", 50000)).post(
            "/sensai/chat",
            json={
                "chat_id": "t1",
                "message": "x",
                "all_columns": COLUMNS,
                "current_plot_config_json": make_config().model_dump_json(),
            },
        )

        assert 'SensAI plot agent gave up: The plot config has no field "bogus"' in (
            caplog.text
        )

    def test_what_the_job_agent_looked_up_is_logged(
        self, caplog: pytest.LogCaptureFixture, tmp_path: Path
    ) -> None:
        """Only the plot agent's tools used to log, so a message that ran out of requests on a job question left no trace of what it had tried."""
        caplog.set_level(logging.INFO)
        job = make_job(tmp_path, {0: (1.0, Completion.SUCCESS)})

        run_job_agent(
            scripted(
                call("get_job_summary"),
                call("get_running_trials"),
                call("get_trial_breakdown"),
                call("get_trial_details", trial_num=3),
                call("get_trials_by_duration", count=2, longest=False, outcome="error"),
                call("get_duration_statistics"),
                call("get_requirement_results", requirement="speed"),
                call("get_errored_trials"),
                call("get_job_configuration"),
                call("get_recent_trials", count=4, outcome="failure"),
                call("get_completion_timeline"),
                call("get_trial_log", trial_num=2, count=7, level="error"),
                call("compare_trials", trial_nums=[1, 2]),
                say("done"),
            ),
            make_deps(None, job=job),
        )

        assert "SensAI get_job_summary" in caplog.text
        assert "SensAI get_running_trials" in caplog.text
        assert "SensAI get_trial_breakdown" in caplog.text
        assert "SensAI get_trial_details: trial 3" in caplog.text
        assert (
            "SensAI get_trials_by_duration: count=2 longest=False outcome=error"
            in caplog.text
        )
        assert "SensAI get_duration_statistics" in caplog.text
        assert "SensAI get_requirement_results: 'speed'" in caplog.text
        assert "SensAI get_errored_trials" in caplog.text
        assert "SensAI get_job_configuration" in caplog.text
        assert "SensAI get_recent_trials: count=4 outcome=failure" in caplog.text
        assert "SensAI get_completion_timeline" in caplog.text
        assert "SensAI get_trial_log: trial 2 count=7 level=error" in caplog.text
        assert "SensAI compare_trials: [1, 2]" in caplog.text

    def test_what_the_job_agent_looked_up_about_inputs_is_logged(
        self, caplog: pytest.LogCaptureFixture, tmp_path: Path
    ) -> None:
        caplog.set_level(logging.INFO)
        job = make_job(tmp_path, {}, n_trial=len(WIND_DRAWS))
        write_inputs(job, WIND_DRAWS)

        run_job_agent(
            scripted(
                call("get_input_distributions"),
                call("get_trial_inputs", trial_num=1),
                call("get_input_outliers", distribution="wind", min_sigma=3),
                say("ok"),
            ),
            make_deps(None, job=job),
        )

        assert "SensAI get_input_distributions" in caplog.text
        assert "SensAI get_trial_inputs: trial 1" in caplog.text
        assert "SensAI get_input_outliers: 'wind' min_sigma=3.0 count=15" in caplog.text

    def test_what_the_signal_agent_looked_up_is_logged(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        caplog.set_level(logging.INFO)

        asyncio.run(
            column_manifest_agent.run(
                "do it",
                model=scripted(
                    call("get_available_signals"),
                    call("get_rotatable_signals"),
                    call("get_quat_signals"),
                    call("final_result"),
                ),
                deps=make_deps(None),
            )
        )

        assert "SensAI get_available_signals" in caplog.text
        assert "SensAI get_rotatable_signals" in caplog.text
        assert "SensAI get_quat_signals" in caplog.text

    def test_the_request_the_chat_agent_hands_a_specialist_is_logged(
        self,
        caplog: pytest.LogCaptureFixture,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        caplog.set_level(logging.INFO)
        app = FastAPI()
        monkeypatch.setattr(sensai_router, "MujocoMojoSettings", _Settings)
        app.include_router(sensai_router.router, prefix="/sensai")
        model = TestChatRoute.router_model(
            [call("ask_plot_config_agent", request="rename"), say("Renamed.")],
            [call("edit_plot_config", changes={"title": "x"}), say("Renamed.")],
        )
        monkeypatch.setattr(sensai_router, "build_fallback_model", lambda: model)

        TestClient(app, client=("127.0.0.1", 50000)).post(
            "/sensai/chat",
            json={
                "chat_id": "t1",
                "message": "rename",
                "all_columns": COLUMNS,
                "current_plot_config_json": make_config().model_dump_json(),
            },
        )

        assert (
            'SensAI ask_plot_config_agent: {"request": "rename", "asks_how": false}'
            in caplog.text
        )

    def test_the_number_of_model_requests_a_message_made_is_logged(
        self,
        caplog: pytest.LogCaptureFixture,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        caplog.set_level(logging.INFO)
        app = FastAPI()
        monkeypatch.setattr(sensai_router, "MujocoMojoSettings", _Settings)
        app.include_router(sensai_router.router, prefix="/sensai")
        model = TestChatRoute.router_model(
            [call("ask_plot_config_agent", request="rename"), say("Renamed.")],
            [call("edit_plot_config", changes={"title": "x"}), say("Renamed.")],
        )
        monkeypatch.setattr(sensai_router, "build_fallback_model", lambda: model)

        TestClient(app, client=("127.0.0.1", 50000)).post(
            "/sensai/chat",
            json={
                "chat_id": "t1",
                "message": "rename",
                "all_columns": COLUMNS,
                "current_plot_config_json": make_config().model_dump_json(),
            },
        )

        assert "made 4 model request(s)" in caplog.text


class TestStoppedMessage:
    def test_a_message_with_no_specialist_at_work_says_to_rephrase(self) -> None:
        message = sensai_router._stopped_message(None, DEFAULT_MAX_REQUESTS)

        assert message == (
            f"SensAI stopped after {DEFAULT_MAX_REQUESTS} model requests without finishing."
            " Try rephrasing your request."
            " The limit is sensai.max_requests in settings."
        )

    def test_a_tool_that_is_not_a_specialist_is_treated_as_none_at_work(self) -> None:
        assert sensai_router._stopped_message("something_else", 12) == (
            sensai_router._stopped_message(None, 12)
        )

    def test_the_message_names_the_limit_it_stopped_at(self) -> None:
        assert "stopped after 30 model requests" in sensai_router._stopped_message(
            None, 30
        )


class TestContextBlock:
    def test_the_plot_is_summarized_not_dumped(self) -> None:
        block = sensai_router._build_context_block(make_deps(make_config()))

        assert f"1 signal(s) plotted: {SIGNAL}" in block
        assert "x-axis time" in block
        assert "legendPos" not in block
        assert "fromUnit" not in block

    def test_a_long_list_of_signals_is_cut_short(self) -> None:
        signals = {f"s{i}": {"color": "#00bc7d"} for i in range(14)}
        config = PlotConfig.model_validate({"yAxes": signals})

        block = sensai_router._build_context_block(make_deps(config))

        assert "14 signal(s) plotted" in block
        assert "s9" in block
        assert "s10" not in block
        assert "and 4 more" in block

    def test_no_plot_is_said_plainly(self) -> None:
        block = sensai_router._build_context_block(make_deps(None))

        assert "Plot config: none loaded" in block

    def test_the_block_is_short(self) -> None:
        assert len(sensai_router._build_context_block(make_deps(make_config()))) < 400
