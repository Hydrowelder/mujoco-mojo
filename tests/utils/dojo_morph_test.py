# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for when `mujoco-mojo dojo` offers Morph."""

from pathlib import Path
from typing import Any

import pytest
import uvicorn
from fastapi import FastAPI
from fastapi.testclient import TestClient
from typer.testing import CliRunner

import mujoco_mojo.utils.layers.cli as cli
import mujoco_mojo.utils.layers.dojo.shared as shared
from mujoco_mojo.utils.defaults import STUDY_DB_FNAME
from mujoco_mojo.utils.layers.dojo.routers import morph
from mujoco_mojo.utils.statusing import (
    JOB_STATUS_FNAME,
    ExecutionMode,
    JobStatus,
    JobType,
)


@pytest.mark.parametrize("path", ["/api/studies", "/dashboard/"])
def test_the_optuna_dashboard_asks_for_the_password(
    monkeypatch: pytest.MonkeyPatch, path: str
) -> None:
    dashboard = pytest.importorskip("optuna_dashboard")
    optuna = pytest.importorskip("optuna")

    # in memory, since a database file leaves connections open for a later test to trip on
    storage = optuna.storages.InMemoryStorage()
    optuna.create_study(storage=storage, study_name="kept")
    serve = dashboard.wsgi
    monkeypatch.setattr(dashboard, "wsgi", lambda **kwargs: serve(storage=storage))
    app = FastAPI()
    morph.mount_optuna_engine(app, "sqlite:///unused")
    client = TestClient(app)

    monkeypatch.setattr(shared, "AUTH_PASSWORD", "secret")
    refused = client.get(path)
    assert refused.status_code == 401
    assert refused.headers["WWW-Authenticate"] == "Basic"
    assert client.get(path, auth=("anyone", "wrong")).status_code == 401
    assert client.get(path, auth=("anyone", "secret")).status_code == 200

    study_id = client.get("/api/studies", auth=("anyone", "secret")).json()[
        "study_summaries"
    ][0]["study_id"]
    assert client.delete(f"/api/studies/{study_id}").status_code == 401
    assert optuna.get_all_study_names(storage) == ["kept"]

    monkeypatch.setattr(shared, "AUTH_PASSWORD", None)
    assert client.get(path).status_code == 200


@pytest.mark.parametrize(
    ("study", "offered"),
    [(None, False), (b"", False), (b"a saved study", True)],
    ids=["not saved", "empty file", "saved"],
)
def test_morph_is_offered_only_with_a_saved_study(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    isolated_logging: None,
    study: bytes | None,
    offered: bool,
) -> None:
    job = JobStatus(
        job_type=JobType.OPTIMIZE,
        execution_mode=ExecutionMode.LOCAL,
        workdir=tmp_path,
        n_proc=1,
        padding_style="01d",
        seed=0,
        generator=("g", None, None),
        runtime=("r", None, None),
        objective=("o", None, None),
        trial_nums=[],
    )
    (tmp_path / JOB_STATUS_FNAME).write_text(job.model_dump_json())
    if study is not None:
        (tmp_path / STUDY_DB_FNAME).write_bytes(study)

    mounted: list[str] = []
    page: dict[str, Any] = {}
    monkeypatch.setattr(shared, "CURRENT_JOB", None)
    monkeypatch.setattr(shared, "AUTH_PASSWORD", None)
    monkeypatch.setattr(shared, "set_globals", lambda **kwargs: page.update(kwargs))
    monkeypatch.setattr(
        morph, "mount_optuna_engine", lambda app, url: mounted.append(url)
    )
    monkeypatch.setattr(cli, "_index_for_search", lambda: None)
    monkeypatch.setattr(cli, "_build_tour_demo", lambda: None)
    monkeypatch.setattr(uvicorn, "run", lambda *args, **kwargs: None)

    result = CliRunner().invoke(cli.cli_app, ["dojo", str(tmp_path)])

    assert result.exit_code == 0, result.output
    assert page["has_study"] is offered
    assert bool(mounted) is offered


@pytest.mark.parametrize(("host", "warned"), [("127.0.0.1", 0), ("0.0.0.0", 1)])
def test_opening_the_dojo_to_the_network_is_logged_as_a_warning(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    isolated_logging: None,
    host: str,
    warned: int,
) -> None:
    job = JobStatus(
        job_type=JobType.MONTE_CARLO,
        execution_mode=ExecutionMode.LOCAL,
        workdir=tmp_path,
        n_proc=1,
        padding_style="01d",
        seed=0,
        generator=("g", None, None),
        runtime=("r", None, None),
        objective=("o", None, None),
        trial_nums=[],
    )
    (tmp_path / JOB_STATUS_FNAME).write_text(job.model_dump_json())
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(shared, "CURRENT_JOB", None)
    monkeypatch.setattr(shared, "AUTH_PASSWORD", None)
    monkeypatch.setattr(shared, "set_globals", lambda **kwargs: None)
    monkeypatch.setattr(cli, "_index_for_search", lambda: None)
    monkeypatch.setattr(cli, "_build_tour_demo", lambda: None)
    monkeypatch.setattr(uvicorn, "run", lambda *args, **kwargs: None)

    result = CliRunner().invoke(cli.cli_app, ["dojo", str(tmp_path), "--host", host])

    assert result.exit_code == 0, result.output
    log = (tmp_path / "mojo.log").read_text()
    assert log.count("[WARNING]") == log.count("open to the network") == warned
