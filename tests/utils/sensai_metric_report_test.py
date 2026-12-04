"""Tests for what SensAI says about a job's metrics and correlations, and for a question about them with no trial open."""

import asyncio
from pathlib import Path
from typing import Any

import pytest
from pydantic_ai.messages import (
    ModelMessage,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel

from mujoco_mojo.stochas import (
    DistName,
    DistributionDict,
    NamedValue,
    NamedValueDict,
    NormalDistribution,
    UnitDescriptor,
    ValueName,
)
from mujoco_mojo.utils.defaults import (
    NAMED_VALUES_FNAME,
    STOCHAS_DIR_NAME,
    STOCHAS_DISTS_FNAME,
)
from mujoco_mojo.utils.layers.dojo.correlations import correlation_report
from mujoco_mojo.utils.layers.dojo.routers import sensai as sensai_router
from mujoco_mojo.utils.sensai.agents.chat import NO_SIGNALS, chat_agent
from mujoco_mojo.utils.sensai.deps import SensAIDeps
from mujoco_mojo.utils.sensai.tools import job_report, metric_report
from mujoco_mojo.utils.statusing import (
    TRIAL_STATUS_FNAME,
    Completion,
    ExecutionMode,
    JobStatus,
    JobType,
    MetricResult,
    RequirementResult,
    TrialStatus,
)

TRIALS = 20
LIMIT = 20.0


def make_job(workdir: Path, job_type: JobType = JobType.MONTE_CARLO) -> JobStatus:
    """A job whose `height` rises with `drive` and fails above a limit. `note` is a metric without limits that gives no value in trial 3. Trial 0 is the nominal run."""
    table = DistributionDict()
    table.update(
        NormalDistribution(name=DistName("drive"), nominal=0.0, mu=0.0, sigma=1.0)
    )
    (workdir / STOCHAS_DIR_NAME).mkdir(parents=True)
    (workdir / STOCHAS_DIR_NAME / STOCHAS_DISTS_FNAME).write_text(
        table.model_dump_json()
    )
    job = JobStatus(
        job_type=job_type,
        execution_mode=ExecutionMode.LOCAL,
        workdir=workdir,
        n_proc=1,
        padding_style="02",
        seed=0,
        generator=("generate", None, None),
        runtime=("runtime", None, None),
        objective=("objective", None, None),
        trial_nums=list(range(TRIALS)),
    )
    for number in range(TRIALS):
        drive = 0.0 if number == 0 else (number - 10) / 5
        height = 15.0 + 6.0 * drive
        passed = height <= LIMIT
        status = TrialStatus(
            trial_num=number,
            completion=Completion.SUCCESS if passed else Completion.FAILURE,
            metrics=[
                MetricResult(
                    name="height",
                    value=height,
                    unit=UnitDescriptor(name="m"),
                    upper=LIMIT,
                ),
                MetricResult(
                    name="note",
                    value=None if number == 3 else 1.0 + number % 2,
                    message="metric gave no value" if number == 3 else "",
                ),
            ],
            requirements=[RequirementResult(name="height", passed=passed, message="")],
        )
        folder = job.trial_num_to_path(number)
        folder.mkdir(parents=True)
        named = NamedValueDict[Any]()
        named.update(NamedValue[Any](name=ValueName("drive"), stored_value=[drive]))
        (folder / NAMED_VALUES_FNAME).write_text(named.model_dump_json())
        (folder / TRIAL_STATUS_FNAME).write_text(status.model_dump_json())
        job.update_trial(status, save=False)
    return job


def test_every_metric_is_listed_with_its_limits_and_spread(tmp_path: Path) -> None:
    said = metric_report.describe_metrics(make_job(tmp_path))

    height = next(line for line in said.splitlines() if "height" in line)
    assert "must be <= 20 m" in height
    assert "over 19 trials" in height
    assert "the nominal trial gave 15 m" in height
    assert "failed its limits in 5 of 20 trials, the nominal included" in height
    assert "note: median" in said


def test_one_metric_comes_with_the_trials_behind_it(tmp_path: Path) -> None:
    job = make_job(tmp_path)

    height = metric_report.describe_metrics(job, "heig")
    note = metric_report.describe_metrics(job, "note")

    assert "Highest: trial 19 25.8 m" in height
    assert "Lowest: trial 1 4.2 m" in height
    assert "Failed its limits in trials: 15-19." in height
    assert "No value in trials: 3 (metric gave no value)." in note


def test_a_metric_that_is_not_there_is_answered_with_the_ones_that_are(
    tmp_path: Path,
) -> None:
    said = metric_report.describe_metrics(make_job(tmp_path), "speed")

    assert said == "No metric is named 'speed'. The metrics are: height, note."


def test_the_correlations_are_the_matrixs(tmp_path: Path) -> None:
    job = make_job(tmp_path)

    said = metric_report.describe_correlations(job)
    moved = metric_report.describe_correlations(job, "height")

    pair = next(p for p in correlation_report(job).pairs if p.output == "metric:height")
    assert f"height (m) against drive: r = {pair.r:+.2f} over 19 trials" in said
    assert "What moves height (m):" in moved
    assert "What moves passing height:" in moved
    assert "no stronger than chance" in metric_report.describe_correlations(job, "note")
    assert "What drive moves:" in metric_report.describe_correlations(job, "drive")


@pytest.mark.parametrize("name", ["", "height", "drive"])
def test_an_optimizations_correlations_say_what_they_leave_out(
    tmp_path: Path, name: str
) -> None:
    job = make_job(tmp_path, JobType.OPTIMIZE)

    said = metric_report.describe_correlations(job, name)

    assert "Design variables are left out" in said
    assert "r = " in said


def test_a_trials_details_and_a_comparison_give_its_metrics(tmp_path: Path) -> None:
    job = make_job(tmp_path)

    one = job_report.describe_trial(job, 19, job_report.now())
    two = job_report.describe_comparison(job, [3, 19], job_report.now())

    assert "height: 25.8 m (must be <= 20 m)" in one
    assert "height: trial 3 6.6 m, trial 19 25.8 m" in two
    assert "note: trial 3 no value, trial 19 2" in two


def make_deps(job: JobStatus | None) -> SensAIDeps:
    """What a message from the Mosaic carries: the job, and no signals since no trial is open."""
    return SensAIDeps(
        job_status=job,
        column_manifest={
            "all": [],
            "rotatable_vectors": [],
            "available_quats": [],
            "column_metadata": {},
        },
        current_plot_config=None,
    )


def test_asking_for_signals_with_no_trial_open_says_so_and_not_that_nothing_is_loaded() -> (
    None
):
    told: list[str] = []

    def model(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        returned = [p for p in messages[-1].parts if isinstance(p, ToolReturnPart)]
        if not returned:
            return ModelResponse(
                parts=[
                    ToolCallPart("ask_column_manifest_agent", {"request": "signals?"})
                ]
            )
        told.append(str(returned[0].content))
        return ModelResponse(parts=[TextPart("done")])

    deps = make_deps(None)
    result = asyncio.run(
        chat_agent.run("What can I plot?", model=FunctionModel(model), deps=deps)
    )

    assert told == [NO_SIGNALS]
    # the specialist is not asked, since there is nothing for it to read
    assert result.usage.requests == 2


@pytest.mark.parametrize(("columns", "said"), [([], True), (["time"], False)])
def test_the_dashboard_state_says_when_no_trial_is_open(
    columns: list[str], said: bool
) -> None:
    deps = make_deps(None)
    deps.column_manifest["all"] = columns

    block = sensai_router._build_context_block(deps)

    assert ("Trial: none open" in block) is said
