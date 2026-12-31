# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for the job the quick tours are shown on, and for how the Dojo swaps to it for one browser."""

import asyncio
import json
from collections.abc import Iterator
from pathlib import Path
from typing import cast

import pytest
from fastapi import Depends, FastAPI, Request
from fastapi.testclient import TestClient
from filelock import FileLock

from mujoco_mojo import settings as settings_module
from mujoco_mojo.utils.layers import cli
from mujoco_mojo.utils.layers.dojo import demo_job, shared
from mujoco_mojo.utils.layers.dojo.quick_tour import QuickTourPage
from mujoco_mojo.utils.layers.dojo.routers import monitor
from mujoco_mojo.utils.layers.dojo.routers import quick_tour as tour_router
from mujoco_mojo.utils.statusing import (
    JOB_STATUS_FNAME,
    ExecutionMode,
    JobStatus,
    JobType,
)

COOKIE = "mojo_demo_80"


def job_at(workdir: Path) -> JobStatus:
    workdir.mkdir(parents=True, exist_ok=True)
    return JobStatus(
        job_type=JobType.MONTE_CARLO,
        execution_mode=ExecutionMode.LOCAL,
        workdir=workdir,
        n_proc=1,
        padding_style="02d",
        seed=0,
        generator=("g", None, None),
        runtime=("r", None, None),
        objective=("o", None, None),
        trial_nums=[0],
    )


class FakeProcess:
    """A process that has ended with `code`, or is running when it is None."""

    def __init__(self, code: int | None = None) -> None:
        self.code = code

    def poll(self) -> int | None:
        return self.code


@pytest.fixture(autouse=True)
def demo_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Keeps every test off the user's demo, and from running one."""
    folder = tmp_path / "demo"
    monkeypatch.setattr(demo_job, "DEMO_DIR", folder)
    monkeypatch.setattr(demo_job, "_started", [])
    monkeypatch.setattr(shared, "DEMO_JOB", None)
    monkeypatch.setattr(shared, "CURRENT_JOB", None)
    return folder


@pytest.fixture
def launched(monkeypatch: pytest.MonkeyPatch) -> list[list[str]]:
    """Stands in for starting a process, keeping what each was asked to run."""
    runs: list[list[str]] = []

    def start(args: list[str], log_file: Path, *, creationflags: int = 0) -> object:
        runs.append(args)
        return FakeProcess()

    monkeypatch.setattr(demo_job, "start_detached", start)
    return runs


def finish_demo() -> None:
    """Leaves what a finished demo would."""
    job = job_at(demo_job.workdir())
    (job.workdir / JOB_STATUS_FNAME).write_text(job.model_dump_json())
    (job.workdir / "done").touch()


def test_the_demo_is_run_once(launched: list[list[str]]) -> None:
    assert demo_job.start_building() is not None
    assert demo_job.start_building() is None
    assert launched == [[demo_job.__name__]]


def test_nothing_is_run_while_another_process_holds_the_demo(
    demo_dir: Path, launched: list[list[str]]
) -> None:
    demo_dir.mkdir()
    with FileLock(demo_dir / f"v{demo_job.DEMO_VERSION}.lock"):
        assert demo_job.start_building() is None
    assert launched == []


def test_a_finished_demo_is_not_run_again(launched: list[list[str]]) -> None:
    finish_demo()

    assert demo_job.start_building() is None
    assert launched == []


def test_a_failure_is_told_once(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(demo_job, "_started", [FakeProcess(1)])

    assert demo_job.take_failure()
    assert not demo_job.take_failure()


def client_at(host: str) -> Iterator[TestClient]:
    """A client of an app that says which job each request is answered from."""
    app = FastAPI(dependencies=[Depends(shared.follow_demo)])
    app.include_router(tour_router.router, prefix="/quick-tour")

    @app.get("/job")
    def which(request: Request) -> dict[str, object]:
        job = shared.current_job()
        return {
            "workdir": job.workdir.name if job else None,
            "context": shared._demo_context(request)["on_demo"],
        }

    with TestClient(app, client=(host, 5000)) as client:
        yield client


@pytest.fixture
def local() -> Iterator[TestClient]:
    yield from client_at("127.0.0.1")


@pytest.fixture
def remote() -> Iterator[TestClient]:
    yield from client_at("192.168.1.20")


@pytest.fixture
def two_jobs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(shared, "CURRENT_JOB", job_at(tmp_path / "real"))
    monkeypatch.setattr(shared, "DEMO_JOB", job_at(tmp_path / "shown"))


def answered_from(client: TestClient) -> str:
    return str(client.get("/job").json()["workdir"])


@pytest.mark.usefixtures("two_jobs")
class TestTheSwap:
    def test_only_a_browser_with_the_cookie_is_served_the_demo(
        self, local: TestClient
    ) -> None:
        assert local.get("/job").json() == {"workdir": "real", "context": False}

        local.cookies.set(COOKIE, "1")
        assert local.get("/job").json() == {"workdir": "shown", "context": True}

        local.cookies.clear()
        assert answered_from(local) == "real"

    def test_another_machine_is_never_served_the_demo(self, remote: TestClient) -> None:
        remote.cookies.set(COOKIE, "1")

        assert answered_from(remote) == "real"

    def test_the_cookie_is_this_ports_own(self, local: TestClient) -> None:
        local.cookies.set("mojo_demo_5174", "1")

        assert answered_from(local) == "real"

    def test_the_demos_status_is_streamed_once(self) -> None:
        demo = shared.DEMO_JOB
        assert demo is not None

        class Gone:
            async def is_disconnected(self) -> bool:
                return True

        async def events() -> list[str]:
            stream = monitor._finished_job(cast("Request", Gone()), demo)
            return [str(event) async for event in stream]

        sent = asyncio.run(events())

        assert len(sent) == 2
        assert "final" in sent[1]


class TestOpeningTheDemo:
    def test_runs_it_when_it_is_not_there(
        self, local: TestClient, launched: list[list[str]]
    ) -> None:
        answer = local.post("/quick-tour/demo").json()

        assert answer == {"ready": False, "cookie": "", "trial": ""}
        assert len(launched) == 1

    def test_loads_it_once_it_has_run(self, local: TestClient) -> None:
        finish_demo()

        answer = local.post("/quick-tour/demo").json()

        assert answer == {"ready": True, "cookie": COOKIE, "trial": "trial_00"}
        assert shared.DEMO_JOB is not None
        assert shared.CURRENT_JOB is None

    def test_says_when_it_could_not_be_run(
        self, local: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(demo_job, "_started", [FakeProcess(1)])

        answer = local.post("/quick-tour/demo")

        assert answer.status_code == 500
        assert "failed to run" in json.dumps(answer.json())

    def test_is_refused_to_another_machine(
        self, remote: TestClient, launched: list[list[str]]
    ) -> None:
        assert remote.post("/quick-tour/demo").status_code == 403
        assert launched == []


class TestAtLaunch:
    @pytest.fixture(autouse=True)
    def global_file(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        path = tmp_path / "settings.toml"
        monkeypatch.setattr(settings_module, "GLOBAL_SETTINGS_FILE", path)

    def test_runs_the_demo_while_a_tour_is_offered(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        asked: list[bool] = []
        monkeypatch.setattr(demo_job, "start_building", lambda: asked.append(True))

        cli._build_tour_demo()

        assert asked == [True]

    def test_does_not_once_every_tour_is_turned_off(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        for page in QuickTourPage:
            settings_module.MujocoMojoSettings.set_global_value(page.setting, False)
        asked: list[bool] = []
        monkeypatch.setattr(demo_job, "start_building", lambda: asked.append(True))

        cli._build_tour_demo()

        assert asked == []
