# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for the Dojo's handling of trials that saved no telemetry."""

from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from mujoco_mojo.utils.layers.dojo import shared
from mujoco_mojo.utils.layers.dojo.routers import mosaic
from mujoco_mojo.utils.statusing import (
    JOB_STATUS_FNAME,
    TRIAL_STATUS_FNAME,
    Completion,
    ExecutionMode,
    JobStatus,
    JobType,
    TrialStatus,
)


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    """A job with a finished, a running and an errored trial, none of which saved anything but its status, and one that has not started."""
    completions = (Completion.SUCCESS, Completion.INCOMPLETE, Completion.ERROR)
    for number, completion in enumerate(completions):
        folder = tmp_path / "trials" / f"trial_{number:02d}"
        folder.mkdir(parents=True)
        (folder / TRIAL_STATUS_FNAME).write_text(
            TrialStatus(trial_num=number, completion=completion).model_dump_json()
        )
    job = JobStatus(
        workdir=tmp_path,
        job_type=JobType.MONTE_CARLO,
        execution_mode=ExecutionMode.LOCAL,
        n_proc=1,
        padding_style="02d",
        seed=0,
        generator=("g", None, None),
        runtime=("r", None, None),
        objective=("o", None, None),
        trial_nums=[0, 1, 2, 3],
    )
    job.refresh_from_disk()
    monkeypatch.setattr(shared, "CURRENT_JOB", job)

    app = FastAPI()
    app.include_router(mosaic.router, prefix="/mosaic")
    with TestClient(app) as test_client:
        yield test_client


def test_the_mosaic_lists_finished_trials_without_telemetry(client: TestClient) -> None:
    assert client.get("/mosaic/api/trials").json() == {
        "trials": ["trial_00", "trial_02"]
    }


@pytest.mark.parametrize("trial", ["trial_00", "trial_01", "trial_02"])
def test_every_trial_that_started_has_a_page(client: TestClient, trial: str) -> None:
    assert client.get(f"/mosaic/{trial}").status_code == 200

    found = client.get(f"/mosaic/{trial}/data").json()

    assert found["columns"]["all"] == []
    assert found["data"] == {}


def write_status(workdir: Path, number: int, completion: Completion) -> None:
    folder = workdir / "trials" / f"trial_{number:02d}"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / TRIAL_STATUS_FNAME).write_text(
        TrialStatus(trial_num=number, completion=completion).model_dump_json()
    )


def test_a_trial_that_starts_later_is_found_without_a_refresh(
    client: TestClient, tmp_path: Path
) -> None:
    write_status(tmp_path, 3, Completion.INCOMPLETE)

    assert client.get("/mosaic/trial_03").status_code == 200
    # it is also the trial after the errored one
    assert "/mosaic/trial_03" in client.get("/mosaic/trial_02").text


def test_a_trial_that_finishes_later_is_listed_without_a_refresh(
    client: TestClient, tmp_path: Path
) -> None:
    write_status(tmp_path, 1, Completion.SUCCESS)

    assert "trial_01" in client.get("/mosaic/api/trials").json()["trials"]


def test_a_new_run_in_the_workdir_replaces_the_job(
    client: TestClient, tmp_path: Path
) -> None:
    assert shared.CURRENT_JOB is not None
    # a copy of the job with its own id, as a rerun writes
    new_run = JobStatus.model_validate(
        shared.CURRENT_JOB.model_dump(exclude={"id"}) | {"trial_nums": [0]}
    )
    new_run.dump_to_path(tmp_path / JOB_STATUS_FNAME)

    assert client.get("/mosaic/api/trials").json() == {"trials": ["trial_00"]}
    assert client.get("/mosaic/trial_02").status_code == 404


def test_a_folder_without_a_status_has_no_page(
    client: TestClient, tmp_path: Path
) -> None:
    (tmp_path / "trials" / "trial_03").mkdir()

    assert client.get("/mosaic/trial_03").status_code == 404
    assert client.get("/mosaic/trial_03/data").status_code == 404
