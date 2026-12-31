# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""Tests of `scripts/dojo_screenshots_job.py`. The screenshots show the times its jobs record, so a job made again has to record the same ones."""

import importlib.util
import json
from pathlib import Path
from types import ModuleType

import pytest

SCRIPT = Path(__file__).parents[2] / "scripts" / "dojo_screenshots_job.py"


@pytest.fixture(scope="module")
def job_script() -> ModuleType:
    """The script as a module."""
    spec = importlib.util.spec_from_file_location("dojo_screenshots_job", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def finished_job(workdir: Path, started: str, took: float) -> Path:
    """The files of a two trial job that ran at `started`, each step taking `took` seconds."""
    step = {"started": started, "elapsed": took}
    for number, completion in enumerate(("success", "error")):
        folder = workdir / "trials" / f"trial_{number:02d}"
        folder.mkdir(parents=True)
        status = {
            "trial_num": number,
            "completion": completion,
            "pending": step,
            "generating": step,
            "solving": step,
        }
        (folder / "trial_status.json").write_text(json.dumps(status))
        lines = [
            {"timestamp": took * line, "message": f"Saving to {workdir}/trials"}
            for line in (1, 5, 6)
        ]
        (folder / "mojo.log").write_text("".join(json.dumps(e) + "\n" for e in lines))
    job = {"n_proc": 1, "start_time": started, "elapsed": f"PT{took}S"}
    (workdir / "job_status.json").write_text(json.dumps(job))
    return workdir


def recorded(workdir: Path) -> dict[str, str]:
    return {
        str(file.relative_to(workdir)): file.read_text()
        for file in sorted(workdir.rglob("*"))
        if file.is_file()
    }


def test_jobs_run_at_different_times_record_the_same(
    job_script: ModuleType, tmp_path: Path
) -> None:
    first = finished_job(tmp_path / "a" / "job", "2026-03-01T10:00:00+00:00", 0.5)
    second = finished_job(tmp_path / "b" / "job", "2026-09-09T23:59:00+00:00", 7.0)

    job_script.pin_times(first)
    job_script.pin_times(second)

    assert recorded(first) == recorded(second)
    assert str(tmp_path) not in "".join(recorded(first).values())
