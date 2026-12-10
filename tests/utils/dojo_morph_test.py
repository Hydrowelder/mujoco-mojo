"""Tests for when `mujoco-mojo dojo` offers Morph."""

from pathlib import Path
from typing import Any

import pytest
import uvicorn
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
    monkeypatch.setattr(uvicorn, "run", lambda *args, **kwargs: None)

    result = CliRunner().invoke(cli.cli_app, ["dojo", str(tmp_path)])

    assert result.exit_code == 0, result.output
    assert page["has_study"] is offered
    assert bool(mounted) is offered
