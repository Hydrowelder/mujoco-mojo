from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import polars as pl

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
