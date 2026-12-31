# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""An optimization's scores are a column of the job table, which is how the Mosaic sorts by them and the correlations relate them to the inputs."""

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from mujoco_mojo.typing import Direction
from mujoco_mojo.utils.job_table import SCORE_DESCRIPTION, read_job_table
from mujoco_mojo.utils.layers.dojo.correlations import score_history, trial_columns
from mujoco_mojo.utils.statusing import (
    TRIAL_STATUS_FNAME,
    MetricResult,
    RequirementResult,
    TrialStatus,
)


def write_trial(workdir: Path, number: int, **status: object) -> None:
    folder = workdir / "trials" / f"trial_{number:02d}"
    folder.mkdir(parents=True)
    (folder / TRIAL_STATUS_FNAME).write_text(
        TrialStatus.model_validate({"trial_num": number, **status}).model_dump_json()
    )


def test_the_scores_are_a_metric_column_with_a_value_for_each_scored_trial(
    tmp_path: Path,
) -> None:
    write_trial(tmp_path, 0, score=1.5)
    write_trial(tmp_path, 1, score=-0.25)
    write_trial(tmp_path, 2)

    table = read_job_table(tmp_path)

    (column,) = table.of_kind("metric")
    assert (column.key, column.label, column.unit) == ("metric:score", "score", None)
    assert table.data[column.key].to_list() == [1.5, -0.25, None]


def test_a_job_with_no_scores_has_no_score_column(tmp_path: Path) -> None:
    write_trial(tmp_path, 0)

    assert read_job_table(tmp_path).of_kind("metric") == []


def test_a_metric_called_score_is_not_taken_over(tmp_path: Path) -> None:
    metric = MetricResult(name="score", value=7.0).model_dump(mode="json")
    write_trial(tmp_path, 0, score=1.5, metrics=[metric])

    table = read_job_table(tmp_path)

    assert [c.key for c in table.of_kind("metric")] == [
        "metric:score",
        "metric:optimization score",
    ]
    assert table.data["metric:score"].to_list() == [7.0]
    assert table.data["metric:optimization score"].to_list() == [1.5]


def read_status(workdir: Path, number: int) -> TrialStatus | None:
    path = workdir / "trials" / f"trial_{number:02d}" / TRIAL_STATUS_FNAME
    return TrialStatus.model_validate_json(path.read_text()) if path.exists() else None


def a_job(workdir: Path, direction: Direction, size: int | None = None) -> Any:
    """What `score_history` reads of a job."""
    return SimpleNamespace(
        workdir=workdir,
        id=direction.value,
        n_done=3,
        direction=direction,
        trial_num_to_path=lambda number: workdir / "trials" / f"trial_{number:02d}",
        get_trial_status=lambda number: read_status(workdir, number),
        generation_size=size,
    )


def test_the_history_lists_each_scored_trial_in_order(tmp_path: Path) -> None:
    write_trial(tmp_path, 2, score=0.5)
    write_trial(tmp_path, 0, score=1.5)
    write_trial(tmp_path, 1)

    history = score_history(a_job(tmp_path, Direction.MAXIMIZE))

    assert history is not None
    assert history.numbers == [0, 2]
    assert history.trials == ["trial_00", "trial_02"]
    assert history.scores == [1.5, 0.5]
    assert not history.minimize


def test_the_history_says_when_the_lowest_score_is_best(tmp_path: Path) -> None:
    write_trial(tmp_path, 0, score=1.5)

    history = score_history(a_job(tmp_path, Direction.MINIMIZE))

    assert history is not None and history.minimize


def test_a_job_with_no_scores_has_no_history(tmp_path: Path) -> None:
    metric = MetricResult(name="score", value=7.0).model_dump(mode="json")
    write_trial(tmp_path, 0, metrics=[metric])

    # a metric that only happens to be called score is not the optimization's
    assert score_history(a_job(tmp_path, Direction.MAXIMIZE)) is None


def test_the_history_names_its_column_and_says_it_is_the_score(tmp_path: Path) -> None:
    write_trial(tmp_path, 0, score=1.5)

    history = score_history(a_job(tmp_path, Direction.MAXIMIZE))

    assert history is not None
    assert (history.column, history.is_score) == ("metric:score", True)


def test_the_history_can_be_of_another_metric(tmp_path: Path) -> None:
    for number, goals in enumerate((2.0, 5.0)):
        metric = MetricResult(name="goals", value=goals).model_dump(mode="json")
        write_trial(tmp_path, number, score=0.5, metrics=[metric])
    write_trial(tmp_path, 2, score=0.5)

    history = score_history(a_job(tmp_path, Direction.MINIMIZE), "metric:goals")

    assert history is not None
    assert history.numbers == [0, 1]
    assert history.scores == [2.0, 5.0]
    assert (history.column, history.is_score) == ("metric:goals", False)
    # only the score has a best, so the direction of the optimization says nothing of it
    assert not history.minimize


def test_the_history_is_only_of_a_metric_the_job_has(tmp_path: Path) -> None:
    write_trial(tmp_path, 0, score=1.5)

    assert score_history(a_job(tmp_path, Direction.MAXIMIZE), "metric:goals") is None
    assert score_history(a_job(tmp_path, Direction.MAXIMIZE), "trial") is None


def test_the_columns_say_which_one_is_the_score(tmp_path: Path) -> None:
    metric = MetricResult(name="goals", value=2.0).model_dump(mode="json")
    write_trial(tmp_path, 0, score=1.5, metrics=[metric])

    columns = trial_columns(a_job(tmp_path, Direction.MAXIMIZE))

    assert {c.key: c.is_score for c in columns} == {
        "metric:goals": False,
        "metric:score": True,
    }


def test_the_columns_carry_the_direction_each_metric_declared_and_the_scores_the_jobs(
    tmp_path: Path,
) -> None:
    declared = MetricResult(
        name="speed", value=2.0, direction=Direction.MAXIMIZE
    ).model_dump(mode="json")
    silent = MetricResult(name="goals", value=1.0).model_dump(mode="json")
    write_trial(tmp_path, 0, score=1.5, metrics=[declared, silent])

    columns = trial_columns(a_job(tmp_path, Direction.MINIMIZE))

    assert {c.key: c.direction for c in columns} == {
        "metric:speed": Direction.MAXIMIZE,
        "metric:goals": None,
        "metric:score": Direction.MINIMIZE,
    }


def test_a_metrics_column_carries_its_comment_as_the_description(
    tmp_path: Path,
) -> None:
    described = MetricResult(
        name="speed", value=2.0, comment="Fastest the ball moved"
    ).model_dump(mode="json")
    silent = MetricResult(name="goals", value=1.0).model_dump(mode="json")
    write_trial(tmp_path, 0, score=1.5, metrics=[described, silent])

    columns = trial_columns(a_job(tmp_path, Direction.MINIMIZE))

    assert {c.key: c.description for c in columns} == {
        "metric:speed": "Fastest the ball moved",
        "metric:goals": None,
        "metric:score": SCORE_DESCRIPTION,
    }


def test_a_requirements_column_carries_its_comment_as_the_description(
    tmp_path: Path,
) -> None:
    described = RequirementResult(
        name="upright", passed=True, message="", comment="Stays upright"
    ).model_dump(mode="json")
    silent = RequirementResult(name="arrives", passed=True, message="").model_dump(
        mode="json"
    )
    write_trial(tmp_path, 0, score=1.5, requirements=[described, silent])

    columns = trial_columns(a_job(tmp_path, Direction.MINIMIZE))

    assert {c.name: c.description for c in columns if c.kind == "requirement"} == {
        "upright": "Stays upright",
        "arrives": None,
    }


def test_the_columns_say_whether_they_hold_numbers(tmp_path: Path) -> None:
    metric = MetricResult(name="goals", value=2.0).model_dump(mode="json")
    write_trial(tmp_path, 0, score=1.5, metrics=[metric])

    columns = trial_columns(a_job(tmp_path, Direction.MAXIMIZE))

    assert all(column.numeric for column in columns)


def test_a_score_that_is_not_a_number_is_not_kept() -> None:
    status = TrialStatus(trial_num=0)

    status.record_score(float("-inf"))
    assert status.score is None

    status.record_score(2.0)
    assert status.score == pytest.approx(2.0)


def test_the_history_lists_the_generation_of_each_trial(tmp_path: Path) -> None:
    write_trial(tmp_path, 0, score=0.0)
    for number, generation in ((1, 0), (2, 0), (3, 1)):
        write_trial(tmp_path, number, score=1.0, generation=generation)

    history = score_history(a_job(tmp_path, Direction.MAXIMIZE, size=2))

    assert history is not None
    assert history.generations == [None, 0, 0, 1]
    assert history.generation_size == 2


def test_the_history_of_a_sampler_without_generations_lists_none(
    tmp_path: Path,
) -> None:
    write_trial(tmp_path, 0, score=1.0)

    history = score_history(a_job(tmp_path, Direction.MAXIMIZE))

    assert history is not None
    assert (history.generations, history.generation_size) == ([], None)
