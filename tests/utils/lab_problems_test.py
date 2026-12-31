# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for what the Signal Lab says is wrong with a lab (`dojo/lab_problems.py` and its route)."""

from pathlib import Path
from typing import Any

import polars as pl
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from mujoco_mojo.utils.layers.dojo import lab_problems
from mujoco_mojo.utils.layers.dojo.lab_graph import LabGraph
from mujoco_mojo.utils.layers.dojo.routers import mosaic
from mujoco_mojo.utils.signal_metadata import ColumnMetadata


def build(*nodes: tuple[str, dict[str, Any], list[int]]) -> LabGraph:
    """A graph of `(type, properties, the node wired into each input)`, numbered from 1, where 0 leaves an input loose."""
    links: list[list[Any]] = []
    built = []
    for node_id, (kind, properties, sources) in enumerate(nodes, start=1):
        inputs = []
        for slot, source in enumerate(sources):
            link = None
            if source:
                link = len(links) + 1
                links.append([link, source, 0, node_id, slot, "series"])
            inputs.append({"name": f"in{slot}", "link": link})
        built.append(
            {"id": node_id, "type": kind, "properties": properties, "inputs": inputs}
        )
    return LabGraph.model_validate({"nodes": built, "links": links})


def signal(column: str) -> tuple[str, dict[str, Any], list[int]]:
    return ("Signal/signal_in", {"column": column}, [])


def out(source: int, **properties: str) -> tuple[str, dict[str, Any], list[int]]:
    return ("Signal/signal_out", {"label": "result", **properties}, [source])


@pytest.fixture
def telemetry(tmp_path: Path) -> Path:
    path = tmp_path / "telemetry.parquet"
    pl.DataFrame(
        {
            "time": [0.0, 1.0, 2.0],
            "pos": [1.0, 2.0, 4.0],
            "still": [0.0, 0.0, 0.0],
            "gappy": [1.0, None, 3.0],
        }
    ).write_parquet(path)
    return path


def found(graph: LabGraph, telemetry: Path | None) -> list[tuple[int | None, str]]:
    metadata = {
        "pos": ColumnMetadata(unit="m"),
        "time": ColumnMetadata(unit="s"),
    }
    problems = lab_problems.find_problems(
        graph, telemetry, lambda name: Path("nowhere") / name, metadata
    )
    return [(p.node, p.message) for p in problems]


def test_a_lab_that_works_has_none(telemetry: Path) -> None:
    assert found(build(signal("pos"), out(1, unit="m")), telemetry) == []


@pytest.mark.parametrize(
    "column, message",
    [
        ("still", "All zeros."),
        ("gappy", "1 of 3 samples are missing or infinite."),
    ],
)
def test_a_suspicious_output_is_reported(
    telemetry: Path, column: str, message: str
) -> None:
    assert found(build(signal(column), out(1)), telemetry) == [(2, message)]


def test_a_signal_the_trial_does_not_have_is_reported_where_it_is_read(
    telemetry: Path,
) -> None:
    assert found(build(signal("nope"), out(1)), telemetry) == [
        (1, "This trial has no such signal, so it reads as zeros."),
        (2, "All zeros."),
    ]


def test_an_input_left_loose_is_reported_only_where_it_reaches_an_output() -> None:
    graph = build(
        signal("pos"),
        ("Arithmetic/add", {}, [1, 0]),
        out(2),
        ("Arithmetic/add", {}, [0, 0]),
    )

    assert found(graph, None) == [(2, 'Its "b" input is not wired.')]


def test_an_output_with_nothing_wired_in_says_so_once(telemetry: Path) -> None:
    assert found(build(out(0)), telemetry) == [(1, "Nothing is wired into it.")]


def test_an_output_with_no_name_is_reported(telemetry: Path) -> None:
    graph = build(signal("pos"), out(1, label="", unit="m"))

    assert found(graph, telemetry) == [
        (2, "It has no name, so its output is called out_2.")
    ]


def test_a_node_that_cannot_work_is_reported(telemetry: Path) -> None:
    graph = build(
        signal("pos"), ("Smoothing/rolling_mean", {"window": "wide"}, [1]), out(2)
    )

    ((node, message),) = found(graph, telemetry)

    assert node == 2
    assert message.startswith("It passes its input through unchanged. window: ")


def test_units_that_do_not_agree_are_reported_without_a_trial() -> None:
    graph = build(
        signal("pos"),
        signal("time"),
        ("Arithmetic/add", {}, [1, 2]),
        out(3),
        out(1, unit="N"),
    )

    assert found(graph, None) == [
        (3, "It combines m with s, and no value is converted."),
        (5, "It says N, but its inputs give m."),
    ]


def test_the_route_looks_at_a_graph_without_a_job(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(mosaic, "LAB_DIR", tmp_path / "lab")
    monkeypatch.setattr(mosaic.shared, "CURRENT_JOB", None)
    app = FastAPI()
    app.include_router(mosaic.router, prefix="/mosaic")

    response = TestClient(app).post(
        "/mosaic/api/lab-problems?trial_id=trial_000",
        json=build(out(0)).model_dump(mode="json"),
    )

    assert response.json() == [{"node": 1, "message": "Nothing is wired into it."}]
