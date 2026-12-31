# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import polars as pl
import pytest

from mujoco_mojo.utils.dataframe import MojoDataFrame
from mujoco_mojo.utils.layers.dojo import lab_index, lab_run
from mujoco_mojo.utils.layers.dojo.lab_executor import LabExecutor


def graph(column: str, output: str = "y") -> dict[str, Any]:
    """A Signal In of `column` wired to a Signal Out named `output`."""
    return {
        "nodes": [
            {
                "id": 1,
                "type": "Signal/signal_in",
                "properties": {"column": column},
                "outputs": [{"links": [1]}],
            },
            {
                "id": 2,
                "type": "Signal/signal_out",
                "properties": {"label": output, "unit": "m"},
                "inputs": [{"link": 1}],
            },
        ],
        "links": [[1, 1, 0, 2, 0, "series"]],
    }


def save(folder: Path, name: str, column: str, output: str = "y") -> Path:
    path = folder / f"{name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(graph(column, output)))
    lab_index.forget(path)
    return path


def names(folder: Path) -> set[str]:
    return {lab.name for lab in lab_index.read_labs(folder)}


class TestReadLabs:
    def test_a_summary_holds_what_the_lab_reads_and_makes(self, tmp_path: Path) -> None:
        save(tmp_path, "folder/a", "time")

        (lab,) = lab_index.read_labs(tmp_path)

        assert lab.name == "folder/a"
        assert lab.signal_in_columns == ["time"]
        assert lab.outputs == ["y"]
        assert lab.output_metadata["y"].unit == "m"
        assert "output_metadata" not in lab.model_dump()

    def test_a_summary_holds_what_the_notes_say_even_inside_a_group(
        self, tmp_path: Path
    ) -> None:
        def note(node_id: int, text: str) -> dict[str, Any]:
            return {"id": node_id, "type": "Display/note", "properties": {"text": text}}

        lab = graph("time")
        lab["nodes"] = [
            *lab["nodes"],
            note(3, "  Smooths the box speed.  "),
            note(4, ""),
            {
                "id": 5,
                "type": "Template/template_ref",
                "properties": {
                    "name": "",
                    "graph": {"nodes": [note(1, "Inside a group")], "links": []},
                },
            },
        ]
        (tmp_path / "noted.json").write_text(json.dumps(lab))

        (summary,) = lab_index.read_labs(tmp_path)

        assert summary.notes == ["Smooths the box speed.", "Inside a group"]
        assert summary.model_dump()["notes"] == summary.notes

    def test_only_a_changed_file_is_read_again(self, tmp_path: Path) -> None:
        save(tmp_path, "a", "time")
        save(tmp_path, "b", "time")
        first = {lab.name: lab for lab in lab_index.read_labs(tmp_path)}

        save(tmp_path, "b", "other")
        second = {lab.name: lab for lab in lab_index.read_labs(tmp_path)}

        assert second["a"] is first["a"]
        assert second["b"].signal_in_columns == ["other"]

    def test_a_lab_that_is_gone_and_one_put_back_are_noticed(
        self, tmp_path: Path
    ) -> None:
        labs = tmp_path / "labs"
        old = save(labs, "old", "time")
        save(labs, "new", "time")
        assert names(labs) == {"old", "new"}

        aside = tmp_path / "aside.json"
        old.rename(aside)
        assert names(labs) == {"new"}

        aside.rename(old)
        assert names(labs) == {"old", "new"}

    def test_a_file_that_is_not_a_lab_is_listed_with_nothing_in_it(
        self, tmp_path: Path
    ) -> None:
        (tmp_path / "broken.json").write_text("not json")

        (lab,) = lab_index.read_labs(tmp_path)

        assert lab.name == "broken"
        assert lab.signal_in_columns == lab.outputs == []


class TestReadGraphs:
    def test_a_lab_is_parsed_once_until_its_file_changes(self, tmp_path: Path) -> None:
        path = save(tmp_path, "a", "time")
        first = lab_index.read_graph(path)

        assert lab_index.read_graph(path) is first

        save(tmp_path, "a", "other")
        again = lab_index.read_graph(path)

        assert again is not first
        assert again.raw["nodes"][0]["properties"]["column"] == "other"

    def test_every_lab_is_read_with_the_ones_that_cannot_be_apart(
        self, tmp_path: Path
    ) -> None:
        save(tmp_path, "folder/a", "time")
        (tmp_path / "broken.json").write_text("not json")

        found, unread = lab_index.read_graphs(tmp_path)

        assert list(found) == ["folder/a"]
        assert [n.id for n in found["folder/a"].graph.nodes] == [1, 2]
        assert list(unread) == ["broken"]

    def test_a_file_that_cannot_be_read_says_why_without_being_parsed_again(
        self, tmp_path: Path
    ) -> None:
        path = tmp_path / "broken.json"
        path.write_text("not json")

        for _ in range(2):
            with pytest.raises(ValueError, match="Expecting value"):
                lab_index.read_graph(path)

    def test_a_lab_we_wrote_is_read_again(self, tmp_path: Path) -> None:
        path = save(tmp_path, "a", "time")
        first = lab_index.read_graph(path)

        lab_index.forget(path)

        assert lab_index.read_graph(path) is not first


class TestColumns:
    def test_a_chain_resolves_whatever_order_it_is_read_in(
        self, tmp_path: Path
    ) -> None:
        # the one that reads is saved last, so it is listed first
        save(tmp_path, "base", "time")
        save(tmp_path, "middle", "Lab/base/y")
        save(tmp_path, "top", "Lab/middle/y")

        columns = lab_index.lab_columns(lab_index.read_labs(tmp_path), ["time"])

        assert columns == ["Lab/base/y", "Lab/middle/y", "Lab/top/y"]

    def test_a_loop_and_what_reads_it_give_no_columns(self, tmp_path: Path) -> None:
        save(tmp_path, "a", "Lab/b/y")
        save(tmp_path, "b", "Lab/a/y")
        save(tmp_path, "reader", "Lab/a/y")
        save(tmp_path, "alone", "time")

        columns = lab_index.lab_columns(lab_index.read_labs(tmp_path), ["time"])

        assert columns == ["Lab/alone/y"]


class TestDependencyOrder:
    def test_each_lab_comes_after_those_it_reads(self) -> None:
        order = lab_run.dependency_order(
            {
                "top": ["Lab/left/y", "Lab/right/y"],
                "left": ["Lab/base/y"],
                "right": ["Lab/base/y", "Lab/gone/y"],
                "base": ["time"],
            }
        )

        assert sorted(order) == ["base", "left", "right", "top"]
        assert order.index("base") < min(order.index("left"), order.index("right"))
        assert order[-1] == "top"

    def test_a_long_chain_and_a_loop_are_walked_once(self) -> None:
        reads = {f"lab{i}": [f"Lab/lab{i - 1}/y"] for i in range(1, 5000)}
        reads["lab0"] = ["Lab/lab4999/y"]

        assert sorted(lab_run.dependency_order(reads)) == sorted(reads)

    def test_a_chain_runs_from_its_far_end(self) -> None:
        executors = {
            "top": LabExecutor(graph("Lab/base/y")),
            "base": LabExecutor(graph("x")),
        }
        df = MojoDataFrame.from_pl(pl.DataFrame({"time": [0.0, 1.0], "x": [2.0, 3.0]}))

        frame = lab_run.run_labs(df, executors)

        assert frame["Lab/top/y"].to_list() == [2.0, 3.0]
