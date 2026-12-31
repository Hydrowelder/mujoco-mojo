# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""Tests that the trial data route loads the other signals a filter reads."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import polars as pl
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from mujoco_mojo.runtime.signal_manager import SignalManager
from mujoco_mojo.utils.filters import (
    DerivativeFilter,
    IntegralFilter,
    RotationFilter,
    ScaleFilter,
    TranslationFilter,
)
from mujoco_mojo.utils.layers.dojo.routers import mosaic


class TestColumnsRead:
    def test_a_filter_of_one_signal_reads_no_other(self) -> None:
        assert ScaleFilter(factor=2.0).columns_read("x") == []

    def test_a_derivative_against_a_signal_reads_it_and_time(self) -> None:
        assert DerivativeFilter(wrt_col="w").columns_read("x") == ["w", "time"]
        assert DerivativeFilter().columns_read("x") == []

    def test_an_integral_against_a_signal_reads_it(self) -> None:
        assert IntegralFilter(wrt_col="w").columns_read("x") == ["w"]

    def test_a_rotation_reads_the_vector_and_its_frame(self) -> None:
        read = RotationFilter(quat_col="q", origin_col="o").columns_read("v:x")

        assert set(read) == {f"v:{a}" for a in "xyz"} | {f"q:{a}" for a in "xyzw"} | {
            f"o:{a}" for a in "xyz"
        }

    def test_a_translation_reads_the_vector_and_the_origin(self) -> None:
        read = TranslationFilter(origin_col="o").columns_read("v:y")

        assert set(read) == {f"{b}:{a}" for b in ("v", "o") for a in "xyz"}


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    trial = tmp_path / "trials" / "trial_00"
    trial.mkdir(parents=True)
    time = [0.0, 1.0, 2.0, 3.0]
    pl.DataFrame(
        {"time": time, "y": [0.0, 4.0, 16.0, 36.0], "w": [0.0, 2.0, 4.0, 6.0]}
    ).write_parquet(trial / SignalManager.default_output_name())
    monkeypatch.setattr(mosaic.shared, "CURRENT_JOB", SimpleNamespace(workdir=tmp_path))
    app = FastAPI()
    app.include_router(mosaic.router, prefix="/mosaic")
    return TestClient(app)


def data(client: TestClient, filters: dict[str, list[dict[str, Any]]]) -> Any:
    response = client.get(
        "/mosaic/trial_00/data",
        params={"cols": ",".join(filters), "filters": json.dumps(filters)},
    )
    assert response.status_code == 200
    return response.json()["data"]


def test_a_derivative_reads_a_signal_that_is_not_plotted(client: TestClient) -> None:
    result = data(client, {"y": [{"type": "derivative", "wrtCol": "w"}]})

    # y = w squared, so dy/dw = 2w inside the ends
    assert result["y"][1:3] == pytest.approx([4.0, 8.0])
    assert "w" not in result


def test_a_trim_reads_time_and_its_condition(client: TestClient) -> None:
    result = data(
        client,
        {"y": [{"type": "trim", "start": 1.0, "whereCol": "w", "equals": 4.0}]},
    )

    assert result == {"y": [None, None, 16.0, None]}


def test_the_schema_says_which_boxes_may_be_blank() -> None:
    schema = {f["type"]: f for f in asyncio.run(mosaic.get_filter_schema())}
    params = {p["name"]: p for p in schema["trim"]["params"]}

    assert params["start"]["nullable"] is True
    assert params["whereCol"]["type"] == "col"
    assert params["equals"]["type"] == "col_value"
