# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for the FFT and Inspector nodes: the run, the spectrum and what the Inspector is given to draw."""

from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import polars as pl
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from mujoco_mojo.runtime.signal_manager import SignalManager
from mujoco_mojo.utils.layers.dojo import (
    lab_index,
    lab_inspect,
    lab_problems,
    lab_run,
)
from mujoco_mojo.utils.layers.dojo.lab_executor import LabExecutor
from mujoco_mojo.utils.layers.dojo.lab_graph import LabGraph
from mujoco_mojo.utils.filters.frequency import spectrum
from mujoco_mojo.utils.layers.dojo.routers import mosaic
from mujoco_mojo.utils.signal_metadata import ColumnMetadata


Source = int | tuple[int, int] | None
"""A node's first output, `(node, slot)` for another one, or None for a slot left unwired."""
Node = tuple[int, str, list[Source], dict[str, Any]]


def graph(*nodes: Node) -> dict[str, Any]:
    """A lab of `(id, type, what is wired into its inputs, properties)` nodes. An Inspector's first input is `x`."""
    links: list[list[Any]] = []
    built = []
    for node_id, kind, sources, properties in nodes:
        inputs = []
        for slot, source in enumerate(sources):
            name = f"x{slot}" if kind != "Display/inspector" or slot else "x"
            link = None
            if source is not None:
                origin, origin_slot = (
                    source if isinstance(source, tuple) else (source, 0)
                )
                link = len(links) + 1
                links.append([link, origin, origin_slot, node_id, slot, "series"])
            inputs.append({"name": name, "link": link})
        built.append(
            {"id": node_id, "type": kind, "inputs": inputs, "properties": properties}
        )
    return {"nodes": built, "links": links}


def signal_in(node_id: int, column: str) -> Node:
    return (node_id, "Signal/signal_in", [], {"column": column})


def sine(step: float = 0.001, seconds: float = 2.0) -> pl.DataFrame:
    """Time and a sine of amplitude 2 at 5 Hz, offset by 3."""
    t = np.arange(int(seconds / step)) * step
    return pl.DataFrame({"time": t, "x": 3 + 2 * np.sin(2 * math.pi * 5 * t)})


def peak(frequencies: pl.Series, amplitudes: pl.Series) -> tuple[float, float]:
    index = int(amplitudes.arg_max() or 0)
    return float(frequencies[index]), float(amplitudes[index])


class TestTime:
    @pytest.mark.parametrize(
        ("kind", "column", "expected"),
        [("derivative", "time", 1.0), ("integral", "one", 0.05)],
    )
    def test_with_nothing_wired_to_wrt_the_trials_own_time_is_used(
        self, kind: str, column: str, expected: float
    ) -> None:
        df = pl.DataFrame({"time": [i * 0.01 for i in range(6)], "one": [1.0] * 6})
        lab = graph(
            signal_in(1, column),
            (2, f"Calculus/{kind}", [1], {}),
            (3, "Signal/signal_out", [2], {"label": "y"}),
        )

        out = LabExecutor(lab).execute(df)["y"]

        assert out[-1] == pytest.approx(expected)


class TestSpectrum:
    @pytest.mark.parametrize("window", ["hann", "hamming", "blackman", "none"])
    def test_a_sine_shows_its_frequency_and_amplitude(self, window: str) -> None:
        df = sine()

        frequency, amplitude = peak(*spectrum(df["x"], df["time"], window))

        assert frequency == pytest.approx(5.0)
        assert amplitude == pytest.approx(2.0, rel=0.01)

    def test_the_mean_is_the_first_amplitude_when_it_is_kept(self) -> None:
        df = sine()

        _, amplitudes = spectrum(df["x"], df["time"], "none", remove_mean=False)

        assert amplitudes[0] == pytest.approx(3.0)

    def test_uneven_time_and_missing_samples_are_filled_in(self) -> None:
        df = sine().filter(pl.int_range(pl.len()) % 7 != 3)
        x = pl.Series([None if i % 50 == 0 else v for i, v in enumerate(df["x"])])

        frequency, amplitude = peak(*spectrum(x, df["time"]))

        assert frequency == pytest.approx(5.0, abs=0.5)
        assert amplitude == pytest.approx(2.0, rel=0.05)

    def test_missing_ends_are_left_out_of_the_transform(self) -> None:
        df = sine()
        time = df["time"]
        kept = df["x"].to_list()[100:300]
        x = pl.Series([None] * 100 + kept + [None] * (len(df) - 300))

        frequencies, amplitudes = spectrum(x, time)

        alone = spectrum(pl.Series(kept), time[100:300])
        assert frequencies.to_list() == pytest.approx(alone[0].to_list())
        assert amplitudes.to_list() == pytest.approx(alone[1].to_list())

    def test_one_sample_is_refused(self) -> None:
        with pytest.raises(ValueError, match="two samples"):
            spectrum(pl.Series([1.0]), pl.Series([0.0]))


def spectrum_lab() -> dict[str, Any]:
    """A lab whose outputs are the amplitude and frequency of `x`."""
    return graph(
        signal_in(1, "x"),
        (2, "Frequency/fft", [1], {}),
        (3, "Signal/signal_out", [2], {"label": "amp"}),
        (4, "Signal/signal_out", [(2, 1)], {"label": "freq"}),
    )


class TestSpectrumOutputs:
    def test_amplitude_and_frequency_fill_a_row_for_each_sample(self) -> None:
        df = sine()

        executor = LabExecutor(spectrum_lab())
        out = executor.execute(df)

        assert len(out["amp"]) == len(out["freq"]) == len(df)
        assert out["amp"].null_count() == out["freq"].null_count() == len(df) - 1001
        assert peak(out["freq"].head(1001), out["amp"].head(1001))[0] == 5.0
        assert executor.spectral_outputs == {"amp", "freq"}

    def test_the_empty_rows_are_not_a_problem(self, tmp_path: Path) -> None:
        telemetry = tmp_path / "trial.parquet"
        sine().write_parquet(telemetry)

        found = lab_problems.find_problems(
            LabGraph.model_validate(spectrum_lab()),
            telemetry,
            lambda name: tmp_path / f"{name}.json",
            {},
        )

        assert found == []

    def test_they_plot_against_each_other_and_thinning_keeps_the_peak(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        trial = tmp_path / "trials" / "trial_000"
        trial.mkdir(parents=True)
        sine().write_parquet(trial / SignalManager.default_output_name())
        (tmp_path / "lab").mkdir()
        (tmp_path / "lab" / "spec.json").write_text(
            json.dumps(spectrum_lab()), encoding="utf-8"
        )
        monkeypatch.setattr(mosaic, "LAB_DIR", tmp_path / "lab")
        monkeypatch.setattr(
            mosaic.shared, "CURRENT_JOB", SimpleNamespace(workdir=tmp_path)
        )
        app = FastAPI()
        app.include_router(mosaic.router, prefix="/mosaic")

        response = TestClient(app).get(
            "/mosaic/trial_000/data",
            params={"cols": "Lab/spec/freq,Lab/spec/amp", "max_points": 50},
        )

        data = response.json()["data"]
        points = [
            (f, a)
            for f, a in zip(data["Lab/spec/freq"], data["Lab/spec/amp"], strict=True)
            if f is not None
        ]
        frequency, amplitude = max(points, key=lambda point: point[1])
        assert frequency == 5.0
        assert amplitude == pytest.approx(2.0, rel=0.01)


class TestInspect:
    def run(
        self, tmp_path: Path, lab: dict[str, Any], max_points: int = 100_000
    ) -> list[lab_inspect.InspectorData]:
        telemetry = tmp_path / "trial.parquet"
        sine().write_parquet(telemetry)
        metadata = {"x": ColumnMetadata(unit="m"), "time": ColumnMetadata(unit="s")}
        return lab_inspect.inspect(
            LabGraph.model_validate(lab),
            telemetry,
            lambda name: tmp_path / f"{name}.json",
            metadata,
            max_points,
        )

    def test_each_signal_wired_in_is_a_line(self, tmp_path: Path) -> None:
        lab = graph(
            signal_in(1, "x"),
            (2, "Smoothing/low_pass", [1], {"alpha": 0.5}),
            (3, "Display/inspector", [None, 1, 2], {}),
        )

        (data,) = self.run(tmp_path, lab)

        assert (data.node, data.x_label, data.x_unit) == (3, "time", "s")
        assert [(t.label, t.unit) for t in data.traces] == [
            ("x", "m"),
            ("low_pass(x)", "m"),
        ]
        assert len(data.traces[0].x) == 2000

    def test_a_spectrum_is_drawn_by_frequency(self, tmp_path: Path) -> None:
        lab = graph(
            signal_in(1, "x"),
            (2, "Frequency/fft", [1], {}),
            (3, "Display/inspector", [None, 2], {}),
        )

        (data,) = self.run(tmp_path, lab)

        assert (data.x_label, data.x_unit) == ("frequency", "Hz")
        (trace,) = data.traces
        assert len(trace.x) == 1001
        y = [v or 0.0 for v in trace.y]
        assert trace.x[y.index(max(y))] == pytest.approx(5.0)

    def test_a_signal_and_a_spectrum_do_not_share_a_plot(self, tmp_path: Path) -> None:
        lab = graph(
            signal_in(1, "x"),
            (2, "Frequency/fft", [1], {}),
            (3, "Display/inspector", [None, 1, 2], {}),
        )

        (data,) = self.run(tmp_path, lab)

        assert len(data.traces) == 1
        assert "cannot share" in data.message

    def test_a_signal_wired_to_x_is_what_the_others_are_plotted_against(
        self, tmp_path: Path
    ) -> None:
        lab = graph(
            signal_in(1, "x"),
            (2, "Arithmetic/scale", [1], {"factor": 3}),
            (3, "Display/inspector", [1, 2], {}),
        )

        (data,) = self.run(tmp_path, lab)

        assert (data.x_label, data.x_unit) == ("x", "m")
        (trace,) = data.traces
        assert trace.y == pytest.approx([3 * v for v in trace.x])

    def test_a_lab_with_no_inspector_runs_nothing(self, tmp_path: Path) -> None:
        assert self.run(tmp_path, graph(signal_in(1, "x"))) == []

    def test_the_route_says_when_no_trial_is_open(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        monkeypatch.setattr(mosaic, "LAB_DIR", tmp_path / "lab")
        monkeypatch.setattr(mosaic.shared, "CURRENT_JOB", None)
        app = FastAPI()
        app.include_router(mosaic.router, prefix="/mosaic")
        lab = graph(signal_in(1, "x"), (2, "Display/inspector", [None, 1], {}))

        response = TestClient(app).post(
            "/mosaic/api/lab-inspect?trial_id=trial_000", json=lab
        )

        assert [(d["node"], d["message"]) for d in response.json()] == [
            (2, "No trial is open.")
        ]

    def test_thinning_keeps_a_spike(self) -> None:
        y = np.zeros(10_000)
        y[1234] = 9.0
        y[5000:5100] = np.nan

        rows = lab_inspect.extreme_rows(y, 100)

        assert len(rows) <= 100
        assert 1234 in rows
        assert np.all(np.diff(rows) > 0)

    def test_only_the_open_lab_runs_what_an_inspector_shows(
        self, tmp_path: Path
    ) -> None:
        # `shown` is only looked at, `x` is looked at and saved
        lab = graph(
            signal_in(1, "shown"),
            (2, "Smoothing/low_pass", [1], {}),
            signal_in(3, "x"),
            (4, "Display/inspector", [None, 2, 3], {}),
            (5, "Signal/signal_out", [3], {"label": "y"}),
        )

        kept = LabExecutor(lab, inspectors=False)

        assert LabExecutor(lab).signal_in_columns == ["shown", "x"]
        assert kept.signal_in_columns == ["x"]
        assert sorted(kept.nodes) == [3, 5]
        assert list(kept.execute(sine())) == ["y"]
        assert kept.inspected == {}
        path = tmp_path / "watched.json"
        path.write_text(json.dumps(lab), encoding="utf-8")
        loaded = lab_run.load_executors(["watched"], lambda name: path)
        assert loaded["watched"].signal_in_columns == ["x"]
        (listed,) = lab_index.read_labs(tmp_path)
        assert listed.signal_in_columns == ["x"]

    def test_an_unwired_node_ahead_of_an_inspector_is_a_problem(self) -> None:
        lab = graph(
            (1, "Frequency/fft", [None], {}),
            (2, "Display/inspector", [None, 1], {}),
        )

        found = lab_problems.find_problems(
            LabGraph.model_validate(lab), None, lambda name: Path(name), {}
        )

        assert [p.node for p in found] == [1]
