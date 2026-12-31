# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for the Variable node: the values a trial has, the run and the units."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import polars as pl
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from mujoco_mojo.runtime.signal_manager import SignalManager
from mujoco_mojo.utils.layers.dojo import (
    lab_problems,
    lab_run,
    lab_units,
    lab_variables,
)
from mujoco_mojo.utils.layers.dojo.lab_executor import LabExecutor
from mujoco_mojo.utils.layers.dojo.lab_graph import LabGraph
from mujoco_mojo.utils.layers.dojo.routers import mosaic
from mujoco_mojo.utils.signal_metadata import ColumnMetadata
from mujoco_mojo.utils.statusing import MetricResult, TrialStatus


def lab(name: str) -> dict[str, Any]:
    """`x` less the variable `name`."""
    return {
        "nodes": [
            {
                "id": 1,
                "type": "Signal/signal_in",
                "inputs": [],
                "properties": {"column": "x"},
            },
            {
                "id": 2,
                "type": "Signal/variable",
                "inputs": [],
                "properties": {"name": name},
            },
            {
                "id": 3,
                "type": "Arithmetic/subtract",
                "inputs": [{"name": "a", "link": 1}, {"name": "b", "link": 2}],
                "properties": {},
            },
            {
                "id": 4,
                "type": "Signal/signal_out",
                "inputs": [{"name": "signal", "link": 3}],
                "properties": {"label": "out"},
            },
        ],
        "links": [
            [1, 1, 0, 3, 0, "series"],
            [2, 2, 0, 3, 1, "series"],
            [3, 3, 0, 4, 0, "series"],
        ],
    }


def named(value: list[Any], unit: str | None = None) -> dict[str, Any]:
    return {"stored_value": value, "unit": {"name": unit} if unit else None}


@pytest.fixture
def trial(tmp_path: Path) -> Path:
    folder = tmp_path / "trial_07"
    folder.mkdir()
    status = TrialStatus(
        trial_num=7,
        metrics=[
            MetricResult(name="speed", value=2.5),
            MetricResult(name="never", value=None),
        ],
    )
    (folder / "trial_status.json").write_text(status.model_dump_json())
    (folder / "named_values.json").write_text(
        json.dumps(
            {
                "mass": named([0.5], "kg"),
                "gains": named([1, 2]),
                "blood": named(["O+"]),
            }
        )
    )
    df = pl.DataFrame({"time": [0.0, 0.1], "x": [10.0, 20.0]})
    df.write_parquet(folder / SignalManager.default_output_name())
    return folder


def run(trial: Path, name: str) -> pl.Series:
    telemetry = trial / SignalManager.default_output_name()
    _, outputs = lab_run.run_on_trial(
        LabExecutor(lab(name)), telemetry, lambda n: trial / f"{n}.json"
    )
    return outputs["out"]


class TestRead:
    def test_the_number_the_named_values_and_the_metrics_are_read(
        self, trial: Path
    ) -> None:
        found = lab_variables.read_variables(trial)

        assert {name: v.value for name, v in found.items()} == {
            "Trial/number": 7,
            "Named/mass": 0.5,
            "Named/gains[0]": 1,
            "Named/gains[1]": 2,
            "Metric/speed": 2.5,
        }
        assert found["Named/mass"].unit == "kg"

    def test_a_folder_with_nothing_saved_has_no_variables(self, tmp_path: Path) -> None:
        assert lab_variables.read_variables(tmp_path) == {}


class TestRun:
    @pytest.mark.parametrize(
        ("name", "expected"),
        [("Trial/number", [3.0, 13.0]), ("Named/gains[1]", [8.0, 18.0])],
    )
    def test_a_variable_holds_its_value_at_every_sample(
        self, trial: Path, name: str, expected: list[float]
    ) -> None:
        assert run(trial, name).to_list() == expected

    def test_a_value_the_trial_lacks_is_missing_and_reported(self, trial: Path) -> None:
        telemetry = trial / SignalManager.default_output_name()

        found = lab_problems.find_problems(
            LabGraph.model_validate(lab("Named/absent")),
            telemetry,
            lambda n: trial / f"{n}.json",
            {},
        )

        assert run(trial, "Named/absent").null_count() == 2
        assert (2, "This trial has no such value.") in [
            (p.node, p.message) for p in found
        ]


class TestUnits:
    def test_a_named_values_unit_follows_it(self, trial: Path) -> None:
        metadata = {
            "x": ColumnMetadata(unit="kg"),
            **lab_variables.variable_metadata(trial),
        }

        measures, warnings = lab_units.derive(
            LabGraph.model_validate(lab("Named/mass")), metadata
        )

        assert not warnings
        assert (out := measures[3, 0]) is not None
        assert out.text == "kg"

    def test_a_value_with_no_unit_takes_the_others(self) -> None:
        measures, _ = lab_units.derive(
            LabGraph.model_validate(lab("Trial/number")),
            {"x": ColumnMetadata(unit="m")},
        )

        assert (out := measures[3, 0]) is not None
        assert out.text == "m"


class TestRoutes:
    @pytest.fixture
    def client(self, trial: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
        monkeypatch.setattr(mosaic, "_resolve_trial_dir", lambda _: trial)
        app = FastAPI()
        app.include_router(mosaic.router, prefix="/mosaic")
        return TestClient(app)

    def test_the_values_are_listed(self, client: TestClient) -> None:
        response = client.get("/mosaic/trial_07/variables")

        assert response.status_code == 200
        assert "Trial/number" in [v["name"] for v in response.json()]

    def test_a_saved_lab_is_plotted_with_the_trials_value(
        self, client: TestClient, trial: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        labs = trial.parent / "labs"
        labs.mkdir()
        (labs / "less.json").write_text(json.dumps(lab("Trial/number")))
        monkeypatch.setattr(mosaic, "LAB_DIR", labs)
        # the data route looks under the job's trials
        workdir = trial.parent / "job"
        workdir.mkdir()
        (workdir / "trials").mkdir()
        (workdir / "trials" / "trial_07").symlink_to(trial)
        monkeypatch.setattr(
            mosaic.shared, "CURRENT_JOB", SimpleNamespace(workdir=workdir)
        )

        response = client.get("/mosaic/trial_07/data", params={"cols": "Lab/less/out"})

        assert response.status_code == 200
        assert response.json()["data"]["Lab/less/out"] == [3.0, 13.0]
