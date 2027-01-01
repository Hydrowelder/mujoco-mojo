# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""What keeps the Dojo quick to start and to open a page: pydantic-ai loaded on the first chat, and the slow answers kept between page loads."""

import importlib.util
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image
from pydantic import BaseModel

from mujoco_mojo.settings import SensAISettings
from mujoco_mojo.utils.layers.dojo import correlations
from mujoco_mojo.utils.layers.dojo.routers import mosaic, sensai, sensai_lazy
from mujoco_mojo.utils.statusing import (
    Completion,
    ExecutionMode,
    JobStatus,
    JobType,
    TrialStatus,
)


def test_starting_the_dojo_does_not_load_pydantic_ai() -> None:
    code = """
import sys
import mujoco_mojo.utils.layers.dojo.main
print(sorted(m for m in ("pydantic_ai", "pydantic_ai_harness", "mujoco_mojo.utils.sensai") if m in sys.modules))
"""

    run = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )

    assert run.stdout.strip().splitlines()[-1] == "[]"


class TestWhetherSensAIIsInstalled:
    def test_it_is_found_without_importing_it(self) -> None:
        assert sensai_lazy.sensai_installed()

    @pytest.mark.parametrize("missing", ["pydantic_ai", "pydantic_ai_harness"])
    def test_a_missing_package_means_it_is_not(
        self, monkeypatch: pytest.MonkeyPatch, missing: str
    ) -> None:
        find_spec = importlib.util.find_spec

        def without(name: str, package: str | None = None) -> object:
            return None if name == missing else find_spec(name, package)

        monkeypatch.setattr(importlib.util, "find_spec", without)

        assert not sensai_lazy.sensai_installed()


class _Off(BaseModel):
    sensai: SensAISettings = SensAISettings(enabled=False)


class TestTheRoutesRegisteredAtStart:
    @pytest.fixture
    def client(self, monkeypatch: pytest.MonkeyPatch) -> TestClient:
        monkeypatch.setattr(sensai, "MujocoMojoSettings", _Off)
        monkeypatch.setattr(sensai_lazy, "MujocoMojoSettings", _Off)
        app = FastAPI()
        app.include_router(sensai_lazy.router, prefix="/sensai")
        return TestClient(app, client=("127.0.0.1", 50000))

    def test_the_settings_are_served(self, client: TestClient) -> None:
        assert client.get("/sensai/config").json()["enabled"] is False

    def test_a_chat_body_that_is_not_one_is_refused_as_fastapi_would(
        self, client: TestClient
    ) -> None:
        reply = client.post("/sensai/chat", json={"message_history": "no"})

        assert reply.status_code == 422
        assert "message" in {error["loc"][0] for error in reply.json()["detail"]}

    def test_a_chat_is_handed_to_the_agent_routes(self, client: TestClient) -> None:
        reply = client.post("/sensai/chat", json={"chat_id": "t1", "message": "hello"})

        assert reply.status_code == 403
        assert "not enabled" in reply.json()["detail"]

    def test_a_summary_is_handed_to_the_agent_routes(self, client: TestClient) -> None:
        reply = client.post("/sensai/compact", json={"chat_id": "t1"})

        assert reply.status_code == 403

    def test_the_agent_routes_keep_the_settings_routes_too(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(sensai_lazy, "MujocoMojoSettings", _Off)
        app = FastAPI()
        app.include_router(sensai.router, prefix="/sensai")

        assert TestClient(app).get("/sensai/config").json()["enabled"] is False


class TestTheFpsOfAVideo:
    def make_gif(self, path: Path, frames: int) -> None:
        images = [Image.new("RGB", (4, 4), (i * 10, 0, 0)) for i in range(frames)]
        images[0].save(path, save_all=True, append_images=images[1:], duration=50)

    def test_a_file_is_read_once_until_it_is_written_again(
        self, tmp_path: Path
    ) -> None:
        mosaic._read_file_fps.cache_clear()
        gif = tmp_path / "a.gif"
        self.make_gif(gif, 3)
        stat = gif.stat()

        first = mosaic._read_file_fps(gif, stat.st_mtime_ns, stat.st_size)
        again = mosaic._read_file_fps(gif, stat.st_mtime_ns, stat.st_size)
        self.make_gif(gif, 6)
        written = gif.stat()
        after = mosaic._read_file_fps(gif, written.st_mtime_ns, written.st_size)

        assert first == again == after == pytest.approx(20.0)
        info = mosaic._read_file_fps.cache_info()
        assert (info.hits, info.misses) == (1, 2)


class TestTheCorrelationReport:
    class Table:
        def of_kind(self, kind: str) -> list[object]:
            return []

    @pytest.fixture
    def reads(self, monkeypatch: pytest.MonkeyPatch) -> list[int]:
        """The finished-trial count of each time the report went to the table."""
        found: list[int] = []

        def read(
            workdir: Path, job_id: str, n_done: int
        ) -> TestTheCorrelationReport.Table:
            found.append(n_done)
            return self.Table()

        monkeypatch.setattr(correlations, "_read", read)
        correlations._correlation_report.cache_clear()
        return found

    @staticmethod
    def job_with(tmp_path: Path, n_done: int) -> JobStatus:
        job = JobStatus(
            job_type=JobType.MONTE_CARLO,
            execution_mode=ExecutionMode.LOCAL,
            workdir=tmp_path,
            n_proc=1,
            padding_style="02",
            seed=0,
            start_time=datetime(2026, 1, 1, tzinfo=UTC),
            generator=("g", None, None),
            runtime=("r", None, None),
            objective=("o", None, None),
            trial_nums=list(range(10)),
        )
        for number in range(n_done):
            job.update_trial(
                TrialStatus(trial_num=number, completion=Completion.SUCCESS), save=False
            )
        return job

    def test_it_is_worked_out_once_for_a_count_of_finished_trials(
        self, reads: list[int], tmp_path: Path
    ) -> None:
        job = self.job_with(tmp_path, 5)

        for _ in range(3):
            correlations.correlation_report(job)
        job.update_trial(
            TrialStatus(trial_num=5, completion=Completion.SUCCESS), save=False
        )
        correlations.correlation_report(job)

        assert reads == [5, 6]

    def test_a_caller_that_changes_its_answer_does_not_change_the_next(
        self, reads: list[int], tmp_path: Path
    ) -> None:
        job = self.job_with(tmp_path, 2)

        correlations.correlation_report(job).reason = "changed"

        assert correlations.correlation_report(job).reason != "changed"
