# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""The page's connection check asks the Dojo a question it can answer at once, and not the one that reads every trial."""

from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from mujoco_mojo.utils.layers.dojo import shared
from mujoco_mojo.utils.layers.dojo.main import dojo_app
from mujoco_mojo.utils.statusing import (
    Completion,
    ExecutionMode,
    JobStatus,
    JobType,
    StepStatus,
    TrialStatus,
)


def a_job(workdir: Path, *, finished: bool) -> JobStatus:
    job = JobStatus(
        job_type=JobType.MONTE_CARLO,
        execution_mode=ExecutionMode.LOCAL,
        workdir=workdir,
        n_proc=1,
        padding_style="02",
        seed=0,
        generator=("g", None, None),
        runtime=("r", None, None),
        objective=("o", None, None),
        trial_nums=[0],
    )
    if finished:
        began = datetime.now(UTC)
        job.update_trial(
            TrialStatus(
                trial_num=0,
                completion=Completion.SUCCESS,
                pending=StepStatus(started=began, elapsed=0.0),
                generating=StepStatus(started=began, elapsed=0.0),
                solving=StepStatus(started=began, elapsed=1.0),
            ),
            save=False,
        )
    return job


@pytest.fixture
def client() -> Iterator[TestClient]:
    before = shared.CURRENT_JOB
    yield TestClient(dojo_app)
    shared.CURRENT_JOB = before


@pytest.mark.parametrize("finished", [False, True])
def test_it_says_whether_the_job_is_complete(
    client: TestClient, tmp_path: Path, finished: bool
) -> None:
    shared.CURRENT_JOB = a_job(tmp_path, finished=finished)

    response = client.get("/monitor/api/status/alive")

    assert response.status_code == 200
    assert response.json() == {"is_complete": finished}


def test_it_does_not_read_the_trials_again(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    job = a_job(tmp_path, finished=False)
    shared.CURRENT_JOB = job

    def refuse(*args: object, **kwargs: object) -> None:
        raise AssertionError("the connection check read the trials")

    monkeypatch.setattr(JobStatus, "refresh_from_disk", refuse)

    assert client.get("/monitor/api/status/alive").status_code == 200


def test_it_answers_when_no_job_is_loaded(client: TestClient) -> None:
    shared.CURRENT_JOB = None

    response = client.get("/monitor/api/status/alive")

    assert response.status_code == 200
    assert response.json() == {"error": "No job loaded"}
