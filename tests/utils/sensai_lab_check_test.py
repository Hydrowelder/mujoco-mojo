# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for running labs on a trial's data: `dojo/lab_run.py`, and what SensAI is told of a lab's outputs (`sensai/tools/lab_check.py`)."""

import json
from pathlib import Path

import polars as pl
import pytest

from mujoco_mojo.utils.dataframe import ColumnManifest, MojoDataFrame
from mujoco_mojo.utils.layers.dojo import lab_run
from mujoco_mojo.utils.layers.dojo.routers import mosaic
from mujoco_mojo.utils.sensai.tools import lab_check
from mujoco_mojo.utils.sensai.tools import lab_graph_delta as engine

COLUMNS = ["time", "pos", "still", "zero", "gappy", "Lab/double/out"]


def node(name: str, operation: str, *inputs: str) -> engine.NewNode:
    return engine.NewNode(name=name, operation=operation, inputs=list(inputs))


def lab(*nodes: engine.NewNode) -> engine.LabDraft:
    return engine.add_nodes(engine.LabDraft(), list(nodes), COLUMNS)


@pytest.fixture
def labs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """An empty folder of saved labs."""
    folder = tmp_path / "lab"
    folder.mkdir()
    monkeypatch.setattr(mosaic, "LAB_DIR", folder)
    return folder


def save(folder: Path, name: str, draft: engine.LabDraft) -> None:
    (folder / f"{name}.json").write_text(
        json.dumps(draft.graph.model_dump(mode="json")), encoding="utf-8"
    )


@pytest.fixture
def telemetry(tmp_path: Path) -> Path:
    path = tmp_path / "telemetry.parquet"
    pl.DataFrame(
        {
            "time": [0.0, 1.0, 2.0, 3.0],
            "pos": [1.0, 2.0, 3.0, 4.0],
            "still": [5.0, 5.0, 5.0, 5.0],
            "zero": [0.0, 0.0, 0.0, 0.0],
            "gappy": [1.0, None, 3.0, float("inf")],
        }
    ).write_parquet(path)
    return path


def output_of(*inputs: str, operation: str = "low_pass") -> engine.LabDraft:
    return lab(node("a", operation, *inputs), node("out", "signal_out", "a"))


def test_only_the_saved_labs_with_ports_are_templates(labs: Path) -> None:
    draft = output_of("pos", "pos", operation="add")
    (labs / "filters").mkdir()
    save(labs / "filters", "sum", engine.make_template(draft))
    save(labs, "plain", draft)
    (labs / "broken.json").write_text("not json", encoding="utf-8")

    assert list(lab_check.saved_templates()) == ["filters/sum"]


def manifest_of(*columns: str) -> ColumnManifest:
    return {
        "all": list(columns),
        "rotatable_vectors": [],
        "available_quats": [],
        "column_metadata": {},
    }


def test_the_signals_of_saved_labs_are_added_to_what_a_trial_has(labs: Path) -> None:
    (labs / "arm").mkdir()
    save(labs / "arm", "speed", output_of("pos"))
    # it reads a lab that is not saved, so it cannot run
    save(labs, "needs_more", output_of("Lab/double/out"))
    manifest = manifest_of("time", "pos")

    added = lab_check.with_lab_signals(manifest)

    assert added["all"] == ["time", "pos", "Lab/arm/speed/out"]
    assert manifest["all"] == ["time", "pos"]


def test_no_lab_signals_are_added_where_no_trial_is_open(labs: Path) -> None:
    save(labs, "speed", output_of("time"))
    nothing = manifest_of()

    assert lab_check.with_lab_signals(nothing) == nothing


def test_a_lab_signal_the_browser_still_sends_is_not_listed_twice(labs: Path) -> None:
    save(labs, "speed", output_of("pos"))
    manifest = manifest_of("time", "pos", "Lab/speed/out")

    assert lab_check.with_lab_signals(manifest)["all"] == manifest["all"]


def test_a_lab_that_reads_another_runs_after_it(labs: Path) -> None:
    save(
        labs,
        "double",
        lab(node("a", "add", "pos", "pos"), node("out", "signal_out", "a")),
    )
    save(
        labs,
        "quad",
        lab(
            node("a", "add", "Lab/double/out", "Lab/double/out"),
            node("out", "signal_out", "a"),
        ),
    )

    executors = lab_run.load_executors(["quad"], mosaic._resolve_lab_path)
    frame = lab_run.run_labs(
        MojoDataFrame.from_dict({"time": [0.0, 1.0], "pos": [1.0, 2.0]}), executors
    )

    assert set(executors) == {"quad", "double"}
    assert frame["Lab/quad/out"].to_list() == [4.0, 8.0]
    assert lab_run.lab_inputs(executors.values(), ["time", "pos", "still"]) == {
        "time",
        "pos",
    }


def test_each_output_is_summarized(labs: Path, telemetry: Path) -> None:
    draft = output_of("pos", "pos", operation="add")

    assert lab_check.check_outputs(draft.graph, telemetry) == [
        "On the open trial:",
        '"out": min 2, max 8, mean 5.',
    ]


@pytest.mark.parametrize(
    "column, warning",
    [
        ("zero", "WARNING: all zeros."),
        ("still", "WARNING: flat, the same at every sample."),
        ("gappy", "WARNING: 2 of 4 samples are missing or infinite."),
    ],
)
def test_what_looks_wrong_is_flagged(
    labs: Path, telemetry: Path, column: str, warning: str
) -> None:
    draft = output_of(column, column, operation="add")

    assert warning in lab_check.check_outputs(draft.graph, telemetry)[1]


def test_a_lab_that_reads_a_saved_one_is_run_on_it(labs: Path, telemetry: Path) -> None:
    save(
        labs,
        "double",
        lab(node("a", "add", "pos", "pos"), node("out", "signal_out", "a")),
    )
    draft = output_of("Lab/double/out", "Lab/double/out", operation="add")

    assert lab_check.check_outputs(draft.graph, telemetry)[1].startswith(
        '"out": min 4, max 16'
    )


def test_a_signal_the_trial_does_not_have_is_named(labs: Path, telemetry: Path) -> None:
    draft = output_of("Lab/double/out", "pos", operation="add")

    lines = lab_check.check_outputs(draft.graph, telemetry)

    assert "this trial has no Lab/double/out" in lines[1]


def test_with_no_trial_open_the_lab_is_said_not_to_be_run() -> None:
    draft = output_of("pos")

    assert lab_check.check_outputs(draft.graph, None) == [
        "The lab was not run on data, since no trial is open."
    ]


def test_a_lab_with_no_output_has_nothing_to_check(telemetry: Path) -> None:
    assert (
        lab_check.check_outputs(lab(node("a", "low_pass", "pos")).graph, telemetry)
        == []
    )
