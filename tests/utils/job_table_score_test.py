"""An optimization's scores are a column of the job table, which is how the Mosaic sorts by them and the correlations relate them to the inputs."""

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from mujoco_mojo.typing import Direction
from mujoco_mojo.utils.job_table import read_job_table
from mujoco_mojo.utils.layers.dojo.correlations import score_history
from mujoco_mojo.utils.statusing import TRIAL_STATUS_FNAME, MetricResult, TrialStatus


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


def a_job(workdir: Path, direction: Direction) -> Any:
    """What `score_history` reads of a job."""
    return SimpleNamespace(
        workdir=workdir,
        id=direction.value,
        n_done=3,
        direction=direction,
        trial_num_to_path=lambda number: workdir / "trials" / f"trial_{number:02d}",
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


def test_a_score_that_is_not_a_number_is_not_kept() -> None:
    status = TrialStatus(trial_num=0)

    status.record_score(float("-inf"))
    assert status.score is None

    status.record_score(2.0)
    assert status.score == pytest.approx(2.0)
