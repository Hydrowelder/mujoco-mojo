# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""Tests that a lab written as a script gives what the lab itself gives, for each node."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest
import trendify
from fastapi import FastAPI
from fastapi.testclient import TestClient
from polars.testing import assert_series_equal

import mujoco_mojo as mojo
from mujoco_mojo.utils.layers.dojo import lab_run
from mujoco_mojo.utils.layers.dojo.lab_executor import LabExecutor
from mujoco_mojo.utils.layers.dojo.lab_graph import NODE_TYPES
from mujoco_mojo.utils.layers.dojo.plot_config import PlotConfig
from mujoco_mojo.utils.layers.dojo.plot_script import render_with_saved_labs
from mujoco_mojo.utils.layers.dojo.routers import mosaic
from mujoco_mojo.utils.layers.dojo.lab_script import (
    LabScriptError,
    call_statement,
    function_name,
    render_lab_functions,
)

Source = int | tuple[int, int] | None
Node = tuple[int, str, list[Source], dict[str, Any]]


def graph(*nodes: Node) -> dict[str, Any]:
    """A lab of `(id, type, what is wired into its inputs, properties)` nodes."""
    links: list[list[Any]] = []
    built = []
    for node_id, kind, sources, properties in nodes:
        inputs = []
        for slot, source in enumerate(sources):
            link = None
            if source is not None:
                origin, origin_slot = (
                    source if isinstance(source, tuple) else (source, 0)
                )
                link = len(links) + 1
                links.append([link, origin, origin_slot, node_id, slot, "series"])
            inputs.append({"name": f"x{slot}", "link": link})
        built.append(
            {"id": node_id, "type": kind, "inputs": inputs, "properties": properties}
        )
    return {"nodes": built, "links": links}


def column(node_id: int, name: str) -> Node:
    return (node_id, "Signal/signal_in", [], {"column": name})


def out(node_id: int, source: Source, label: str = "out", **meta: Any) -> Node:
    return (node_id, "Signal/signal_out", [source], {"label": label, **meta})


def frame() -> pl.DataFrame:
    t = np.arange(400) / 200.0
    return pl.DataFrame(
        {
            "time": t,
            "x": 2 + np.sin(2 * math.pi * 3 * t),
            "y": np.cos(2 * math.pi * 1 * t) + 0.3 * t,
            "z": (np.sin(2 * math.pi * 2 * t) > 0).astype(float),
        }
    )


def by_script(
    lab: str, graphs: dict[str, dict[str, Any]], df: pl.DataFrame
) -> tuple[pl.DataFrame, dict[str, Any]]:
    """What the script makes of `df`: its frame and its metadata."""
    source = render_lab_functions([lab], graphs)
    namespace: dict[str, Any] = {"mojo": mojo}
    exec(compile(source, "<lab>", "exec"), namespace)
    made, metadata = namespace[function_name(lab)](
        mojo.utils.MojoDataFrame.from_pl(df), {}
    )
    return made, metadata


def same(graphs: dict[str, dict[str, Any]], lab: str = "box") -> None:
    """Runs the lab and its script on one frame and compares every output."""
    df = frame()
    # a lab that reads another sees the other's outputs as columns
    for name in lab_run.dependency_order(
        {
            n: [str(c) for c in LabExecutor(g).signal_in_columns]
            for n, g in graphs.items()
        }
    ):
        if name == lab:
            break
        for label, series in LabExecutor(graphs[name]).execute(df).items():
            df = df.with_columns(series.alias(lab_run.lab_column(name, label)))
    wanted = LabExecutor(graphs[lab]).execute(df)
    assert wanted
    made, _ = by_script(lab, graphs, frame())
    for label, series in wanted.items():
        got = made[lab_run.lab_column(lab, label)]
        assert_series_equal(
            got.rename("v"), series.cast(pl.Float64).rename("v"), check_dtypes=False
        )


ONE = {"x"}
SPECIAL = {
    "signal_in",
    "signal_out",
    "constant",
    "variable",
    "inspector",
    "note",
    "template_in",
    "template_out",
    "template_ref",
    "fft",
    "rotation",
    "translation",
}
SETTINGS: dict[str, dict[str, Any]] = {
    "expression": {"expression": "a * b + t"},
    "power": {"exponent": 2},
    "trim": {"start": 0.2, "end": 1.5},
    "timing": {"mode": "held", "seconds": 0.1},
    "frequency_filter": {"mode": "band_pass", "cutoff": 2, "upper": 20},
    "across_signals": {"statistic": "max"},
    "over_time": {"statistic": "median"},
    "compare": {"operator": "lte"},
    "logic": {"operator": "xor"},
    "rolling_stat": {"statistic": "std", "window": 5},
    "gaussian": {"width": 0.02},
    "hampel": {"window": 5},
    "detrend": {"order": 2},
}
NODES = [name for name in NODE_TYPES if name.split("/")[-1] not in SPECIAL]


@pytest.mark.parametrize("key", NODES)
def test_each_node_gives_what_it_gives_in_the_lab(key: str) -> None:
    name = key.split("/")[-1]
    inputs = 3 if name == "select" else max(NODE_TYPES[key].min_inputs, 1)
    if name == "expression":
        inputs = 2
    columns = ["x", "y", "z"][:inputs]
    wired: list[Source] = list(range(1, inputs + 1))
    if name in ("derivative", "integral"):
        wired = [1, 2]
        columns = ["x", "y"]
    nodes: list[Node] = [column(i, c) for i, c in enumerate(columns, start=1)]
    nodes.append((10, key, wired, SETTINGS.get(name, {})))
    nodes.append(out(20, 10))
    same({"box": graph(*nodes)})


@pytest.mark.parametrize("name", ["derivative", "integral"])
def test_calculus_against_time_and_a_step_given_by_dt(name: str) -> None:
    nodes: list[Node] = [column(1, "x"), (10, f"Calculus/{name}", [1], {"dt": 0.01})]
    same({"box": graph(*nodes, out(20, 10))})


@pytest.mark.parametrize(
    "key", ["Trig/sin", "Trig/cos", "Comparison/gt", "Statistics/stat_max"]
)
def test_nodes_of_older_labs_still_write(key: str) -> None:
    sources: list[Source] = [1, 2] if "Comparison" in key else [1]
    nodes: list[Node] = [column(1, "x"), column(2, "y"), (10, key, sources, {})]
    same({"box": graph(*nodes, out(20, 10))})


def test_the_fft_writes_both_outputs() -> None:
    lab = graph(
        column(1, "x"),
        (10, "Frequency/fft", [1], {"window": "hamming", "remove_mean": False}),
        out(20, (10, 0), "amplitude"),
        out(21, (10, 1), "frequency"),
    )
    same({"box": lab})


def test_trim_with_a_condition_and_a_value() -> None:
    lab = graph(
        column(1, "x"),
        column(2, "z"),
        (10, "Bounding/trim", [1, 2], {"equals": 1.0}),
        out(20, 10),
    )
    same({"box": lab})


def test_select_logic_and_timing() -> None:
    lab = graph(
        column(1, "x"),
        column(2, "y"),
        column(3, "z"),
        (10, "Logic/timing", [3], {"mode": "edge"}),
        (11, "Logic/not", [10], {}),
        (12, "Logic/select", [11, 1, 2], {}),
        out(20, 12),
    )
    same({"box": lab})


def test_a_match_with_cases_and_an_unwired_signal() -> None:
    lab = graph(
        column(1, "z"),
        column(2, "x"),
        column(3, "y"),
        (10, "Logic/match", [1, 2, None, 3], {"cases": "1, 5, 0", "otherwise": -1}),
        out(20, 10),
    )
    same({"box": lab})
    assert "logic.match" in render_lab_functions(["box"], {"box": lab})


def test_an_expression_reads_a_renamed_input() -> None:
    lab = graph(
        column(1, "x"),
        column(2, "y"),
        (4, "Arithmetic/expression", [1, 2], {"expression": "speed * b"}),
        out(5, 4),
    )
    lab["nodes"][2]["inputs"][0]["label"] = "speed"
    same({"box": lab})


def test_a_bypassed_node_is_its_input() -> None:
    lab = graph(
        column(1, "x"), (10, "Smoothing/scale", [1], {"factor": 5}), out(20, 10)
    )
    lab["nodes"][1]["flags"] = {"bypass": True}
    same({"box": lab})


def test_an_inspector_is_left_out() -> None:
    lab = graph(
        column(1, "x"),
        column(2, "y"),
        (10, "Display/inspector", [None, 2], {}),
        out(20, 1),
    )
    source = render_lab_functions(["box"], {"box": lab})
    assert 'df["y"]' not in source
    same({"box": lab})


def test_a_note_is_left_out() -> None:
    lab = graph(
        column(1, "x"),
        (10, "Display/note", [], {"text": "Why this lab exists"}),
        out(20, 1),
    )
    source = render_lab_functions(["box"], {"box": lab})
    assert "Why this lab exists" not in source
    same({"box": lab})


def test_a_template_is_written_in_place() -> None:
    inner = graph(
        (1, "Signal/template_in", [], {"label": "a"}),
        (2, "Signal/template_in", [], {"label": "b"}),
        (3, "Arithmetic/add", [1, 2], {}),
        (4, "Smoothing/scale", [3], {"factor": 2}),
        (5, "Signal/template_out", [4], {"label": "r"}),
    )
    lab = graph(
        column(1, "x"),
        column(2, "y"),
        (10, "Template/template_ref", [1, 2], {"name": "t", "graph": inner}),
        out(20, 10),
    )
    same({"box": lab})


def test_a_group_with_a_signal_in_inside_is_written_in_place() -> None:
    inner = graph(
        column(1, "x"),
        (2, "Signal/template_in", [], {"label": "a"}),
        (3, "Arithmetic/add", [1, 2], {}),
        (4, "Signal/template_out", [3], {"label": "r"}),
    )
    lab = graph(
        column(1, "y"),
        (10, "Template/template_ref", [1], {"name": "", "graph": inner}),
        out(20, 10),
    )

    assert LabExecutor(lab).signal_in_columns == ["y", "x"]
    same({"box": lab})


def test_a_lab_that_reads_another_calls_it_first() -> None:
    base = graph(column(1, "x"), (2, "Smoothing/scale", [1], {"factor": 3}), out(3, 2))
    top = graph(column(1, "Lab/base/out"), (2, "Arithmetic/add", [1, 1], {}), out(3, 2))
    graphs = {"base": base, "top": top}
    source = render_lab_functions(["top"], graphs)
    assert source.index("def base_signals") < source.index("def top_signals")
    assert "df, column_metadata = base_signals(df, column_metadata)" in source
    same(graphs, "top")


def test_each_lab_is_written_once() -> None:
    base = graph(column(1, "x"), out(3, 1))
    top = graph(column(1, "Lab/base/out"), out(3, 1, "o"))
    other = graph(column(1, "Lab/base/out"), out(3, 1, "o"))
    source = render_lab_functions(
        ["top", "other", "base"], {"base": base, "top": top, "other": other}
    )
    assert source.count("def base_signals") == 1


def test_outputs_carry_their_metadata() -> None:
    lab = graph(
        column(1, "x"), out(20, 1, "speed", unit="meter / second", quantity="speed")
    )
    _, metadata = by_script("box", {"box": lab}, frame())
    assert metadata == {"Lab/box/speed": LabExecutor(lab).output_metadata["speed"]}


def test_the_script_names_its_lab_and_is_one_function_per_lab() -> None:
    source = render_lab_functions(
        ["box1-speed"], {"box1-speed": graph(column(1, "x"), out(2, 1))}
    )
    assert source.startswith("def box1_speed_signals(")
    assert "`box1-speed`" in source
    assert function_name("2fast") == "lab_2fast_signals"
    assert (
        call_statement("a/b c")
        == "df, column_metadata = a_b_c_signals(df, column_metadata)"
    )


def test_a_long_statement_is_wrapped() -> None:
    lab = graph(
        column(1, "x"),
        (
            10,
            "Frequency/frequency_filter",
            [1],
            {
                "mode": "band_stop",
                "cutoff": 2.5,
                "upper": 20.5,
                "order": 7,
                "zero_phase": False,
            },
        ),
        out(20, 10),
    )
    source = render_lab_functions(["box"], {"box": lab})
    assert all(len(line) <= 100 for line in source.splitlines())
    same({"box": lab})


class TestRefusals:
    def refused(self, lab: dict[str, Any]) -> str:
        with pytest.raises(LabScriptError) as caught:
            render_lab_functions(["box"], {"box": lab})
        return str(caught.value)

    def test_a_variable_is_named(self) -> None:
        lab = graph((4, "Signal/variable", [], {"name": "Trial/number"}), out(5, 4))
        assert "n4 (variable)" in self.refused(lab)

    def test_an_input_that_is_not_wired(self) -> None:
        lab = graph((4, "Smoothing/scale", [None], {}), out(5, 4))
        assert "n4 (scale)" in self.refused(lab)

    def test_a_bad_expression(self) -> None:
        lab = graph(
            column(1, "x"),
            (4, "Arithmetic/expression", [1], {"expression": "a +"}),
            out(5, 4),
        )
        assert "n4 (expression)" in self.refused(lab)

    def test_an_expression_that_uses_an_input_that_is_not_there(self) -> None:
        lab = graph(
            column(1, "x"),
            (4, "Arithmetic/expression", [1], {"expression": "a + b"}),
            out(5, 4),
        )
        assert "n4 (expression)" in self.refused(lab)

    def test_a_setting_that_is_not_valid(self) -> None:
        lab = graph(
            column(1, "x"),
            (4, "Smoothing/rolling_mean", [1], {"window": "wide"}),
            out(5, 4),
        )
        assert "n4 (rolling_mean)" in self.refused(lab)

    def test_a_match_with_cases_that_are_not_numbers(self) -> None:
        lab = graph(
            column(1, "z"),
            column(2, "x"),
            (10, "Logic/match", [1, 2], {"cases": "a, b"}),
            out(20, 10),
        )

        with pytest.raises(LabScriptError, match=r"n10 \(match\) The cases"):
            render_lab_functions(["box"], {"box": lab})

    def test_a_node_with_no_script(self) -> None:
        lab = graph(column(1, "x"), (4, "Made/up", [1], {}), out(5, 4))
        assert "n4 (up)" in self.refused(lab)

    def test_a_lab_that_makes_nothing(self) -> None:
        assert "makes nothing" in self.refused(graph(column(1, "x")))

    def test_a_lab_that_is_not_saved(self) -> None:
        with pytest.raises(LabScriptError, match="no saved lab"):
            render_lab_functions(["missing"], {})

    def test_two_labs_that_would_share_a_function(self) -> None:
        one = graph(column(1, "x"), out(2, 1))
        with pytest.raises(LabScriptError, match="both be the function"):
            render_lab_functions(["a/b", "a_b"], {"a/b": one, "a_b": one})


def plot_of(signal_name: str, **overrides: Any) -> PlotConfig:
    return PlotConfig.model_validate(
        {
            "title": "Speed",
            "xAxis": {"col": "time", "filters": []},
            "yAxes": {
                signal_name: {
                    "label": "",
                    "color": "#0ea5e9",
                    "width": 3,
                    "opacity": 1,
                    "filters": [],
                    "dash": "solid",
                    "marker": "none",
                }
            },
            **overrides,
        }
    )


class TestTheTrendifyScript:
    def save(self, lab_dir: Path, name: str, lab: dict[str, Any]) -> None:
        lab_dir.mkdir(exist_ok=True)
        (lab_dir / f"{name}.json").write_text(json.dumps(lab))

    def resolver(self, lab_dir: Path) -> Any:
        return lambda name: lab_dir / f"{name}.json"

    def test_a_plot_of_a_lab_output_runs_the_lab_first(self, tmp_path: Path) -> None:
        lab = graph(
            column(1, "x"), (2, "Smoothing/scale", [1], {"factor": 3}), out(3, 2)
        )
        self.save(tmp_path, "box", lab)
        config = plot_of("Lab/box/out")

        source = render_with_saved_labs(config, self.resolver(tmp_path))

        assert source.index("def box_signals") < source.index("def speed_records")
        assert "df, column_metadata = box_signals(df, column_metadata)" in source
        assert "not in `df`" not in source
        namespace: dict[str, Any] = {"mojo": mojo, "trendify": trendify}
        exec(compile(source, "<script>", "exec"), namespace)
        df = frame()
        trial = mojo.utils.post_processing.TrialData(
            trial_num=0,
            trial_dir=tmp_path,
            is_first=False,
            df=mojo.utils.MojoDataFrame.from_pl(df),
            column_metadata={},
            named_values=mojo.stochas.NamedValueDict[Any](),
            requirements=[],
            metrics=[],
            status=None,
            distributions=mojo.stochas.DistributionDict(),
            job=None,
        )
        records = namespace["speed_records"](trial)
        (trace,) = records
        wanted = LabExecutor(lab).execute(df)["out"].to_numpy()
        assert np.allclose(trace.y, wanted)

    def test_the_lab_comes_before_the_unit_conversion(self, tmp_path: Path) -> None:
        lab = graph(
            column(1, "x"),
            out(2, 1, "out", unit="meter"),
        )
        self.save(tmp_path, "box", lab)
        config = plot_of("Lab/box/out", displayUnitSystem="cgs")

        source = render_with_saved_labs(config, self.resolver(tmp_path))

        assert source.index("box_signals(df") < source.index("with_unit_system")

    def test_two_plots_of_one_lab_write_it_once(self, tmp_path: Path) -> None:
        self.save(tmp_path, "box", graph(column(1, "x"), out(2, 1)))
        sources = [
            render_with_saved_labs(plot_of("Lab/box/out"), self.resolver(tmp_path))
            for _ in range(2)
        ]

        assert all(s.count("def box_signals") == 1 for s in sources)

    def test_a_lab_that_is_not_saved_keeps_its_note_and_says_why(
        self, tmp_path: Path
    ) -> None:
        source = render_with_saved_labs(
            plot_of("Lab/gone/out"), self.resolver(tmp_path)
        )

        assert "# not reproduced: `Lab/gone/out`, a Signal Lab output" in source
        assert 'The lab "gone" is not saved.' in source
        assert "def gone_signals" not in source

    def test_a_lab_a_script_cannot_do_keeps_its_note_and_says_why(
        self, tmp_path: Path
    ) -> None:
        lab = graph((4, "Signal/variable", [], {"name": "Trial/number"}), out(5, 4))
        self.save(tmp_path, "box", lab)

        source = render_with_saved_labs(plot_of("Lab/box/out"), self.resolver(tmp_path))

        assert "n4 (variable)" in source
        assert "box_signals" not in source

    def test_the_labs_that_can_be_written_are_not_held_back_by_one_that_cannot(
        self, tmp_path: Path
    ) -> None:
        self.save(tmp_path, "good", graph(column(1, "x"), out(2, 1)))
        self.save(
            tmp_path,
            "bad",
            graph((4, "Signal/variable", [], {"name": "Trial/number"}), out(5, 4)),
        )
        config = plot_of("Lab/good/out")
        config.y_axes["Lab/bad/out"] = config.y_axes["Lab/good/out"]

        source = render_with_saved_labs(config, self.resolver(tmp_path))

        assert "good_signals(df" in source
        assert "`Lab/bad/out`" in source

    def test_a_plot_with_no_lab_is_the_same_function_as_before(self) -> None:
        config = plot_of("time")

        assert render_with_saved_labs(config, lambda name: Path(name)) == (
            config.to_trendify_script()
        )

    def test_the_route_and_sensai_give_the_script_with_the_labs(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        lab_dir = tmp_path / "lab"
        self.save(lab_dir, "box", graph(column(1, "x"), out(2, 1)))
        config = plot_of("Lab/box/out")

        response = client(monkeypatch, lab_dir).post(
            "/mosaic/api/plot-config/trendify-script",
            json=config.model_dump(mode="json", by_alias=True),
        )

        assert response.status_code == 200
        assert "def box_signals" in response.json()["script"]


def client(monkeypatch: pytest.MonkeyPatch, lab_dir: Path) -> TestClient:
    monkeypatch.setattr(mosaic, "LAB_DIR", lab_dir)
    app = FastAPI()
    app.include_router(mosaic.router, prefix="/mosaic")
    return TestClient(app)


class TestRoute:
    def test_the_canvas_is_written_with_the_saved_labs_it_reads(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        lab_dir = tmp_path / "lab"
        lab_dir.mkdir()
        saved = graph(column(1, "x"), out(2, 1))
        (lab_dir / "base.json").write_text(json.dumps(saved))
        canvas = graph(column(1, "Lab/base/out"), out(2, 1, "again"))

        response = client(monkeypatch, lab_dir).post(
            "/mosaic/api/lab-script", params={"name": "top"}, json=canvas
        )

        assert response.status_code == 200
        script = response.json()["script"]
        assert script.index("def base_signals") < script.index("def top_signals")

    def test_the_canvas_stands_in_for_the_saved_lab_of_its_name(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        lab_dir = tmp_path / "lab"
        lab_dir.mkdir()
        (lab_dir / "box.json").write_text(json.dumps(graph(column(1, "y"), out(2, 1))))

        response = client(monkeypatch, lab_dir).post(
            "/mosaic/api/lab-script",
            params={"name": "box"},
            json=graph(column(1, "x"), out(2, 1)),
        )

        assert 'df["x"]' in response.json()["script"]
        assert 'df["y"]' not in response.json()["script"]

    def test_a_refusal_is_a_422_with_the_reason(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        canvas = graph((4, "Signal/variable", [], {"name": "Trial/number"}), out(5, 4))

        response = client(monkeypatch, tmp_path / "lab").post(
            "/mosaic/api/lab-script", params={"name": "box"}, json=canvas
        )

        assert response.status_code == 422
        assert "n4 (variable)" in response.json()["detail"]

    def test_a_lab_it_reads_that_is_not_saved_is_named(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        canvas = graph(column(1, "Lab/gone/out"), out(2, 1))

        response = client(monkeypatch, tmp_path / "lab").post(
            "/mosaic/api/lab-script", params={"name": "box"}, json=canvas
        )

        assert response.status_code == 422
        assert '"gone"' in response.json()["detail"]
