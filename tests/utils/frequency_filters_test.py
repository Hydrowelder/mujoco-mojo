# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for the filters set in Hz and the ones that clean a signal, and for their Signal Lab nodes."""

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
from mujoco_mojo.utils.filters import (
    DetrendFilter,
    FrequencyFilter,
    GaussianFilter,
    HampelFilter,
    RollingStatFilter,
)
from mujoco_mojo.utils.filters.filters import BaseFilter
from mujoco_mojo.utils.filters.frequency import frequency_filter
from mujoco_mojo.utils.layers.dojo import lab_run
from mujoco_mojo.utils.layers.dojo.lab_executor import LabExecutor
from mujoco_mojo.utils.layers.dojo.lab_graph import LabGraph
from mujoco_mojo.utils.layers.dojo.lab_units import derive
from mujoco_mojo.utils.layers.dojo.routers import mosaic
from mujoco_mojo.utils.signal_metadata import ColumnMetadata

RATE = 200.0
TIME = pl.Series("time", np.arange(800) / RATE)
LOW = np.sin(2 * math.pi * 2 * TIME.to_numpy())
HIGH = np.sin(2 * math.pi * 40 * TIME.to_numpy())
# the ends of a filtered signal are where a filter is least right
MIDDLE = slice(100, 700)


def frame(values: np.ndarray, time: pl.Series = TIME) -> pl.DataFrame:
    return pl.DataFrame({"time": time, "x": pl.Series(values)})


def error(result: pl.Series, wanted: np.ndarray) -> float:
    return float(np.max(np.abs(result.to_numpy()[MIDDLE] - wanted[MIDDLE])))


def run(filt: BaseFilter, values: np.ndarray, time: pl.Series = TIME) -> pl.Series:
    df = frame(values, time)
    return filt.filtered(df["x"], df)


class TestFrequencyFilter:
    def test_low_pass_keeps_the_slow_wave(self) -> None:
        result = run(FrequencyFilter(mode="low_pass", cutoff=10), LOW + HIGH)

        assert error(result, LOW) < 0.02

    def test_high_pass_keeps_the_fast_wave_and_drops_the_offset(self) -> None:
        result = run(FrequencyFilter(mode="high_pass", cutoff=10), 3 + LOW + HIGH)

        assert error(result, HIGH) < 0.02

    def test_band_pass_keeps_the_band(self) -> None:
        both = LOW + HIGH + 3
        result = run(FrequencyFilter(mode="band_pass", cutoff=30, upper=50), both)

        assert error(result, HIGH) < 0.05

    def test_band_stop_removes_the_band(self) -> None:
        result = run(
            FrequencyFilter(mode="band_stop", cutoff=30, upper=50), LOW + HIGH + 3
        )

        assert error(result, LOW + 3) < 0.05

    def test_zero_phase_adds_no_lag_and_causal_does(self) -> None:
        zero = run(FrequencyFilter(cutoff=10, zero_phase=True), LOW)
        causal = run(FrequencyFilter(cutoff=10, zero_phase=False), LOW)

        assert error(zero, LOW) < 0.02
        assert error(causal, LOW) > 0.1

    def test_a_gap_stays_and_each_side_is_filtered_alone(self) -> None:
        values = LOW + HIGH
        values[390:410] = np.nan
        result = run(FrequencyFilter(cutoff=10), values).to_list()

        assert all(v is None for v in result[390:410])
        assert all(v is not None for v in result[:390] + result[410:])
        assert abs(result[200] - LOW[200]) < 0.05

    def test_an_uneven_time_step_is_resampled(self) -> None:
        rng = np.random.default_rng(0)
        times = np.sort(TIME.to_numpy() + rng.uniform(-0.001, 0.001, len(TIME)))
        uneven = pl.Series("time", times)
        values = np.sin(2 * math.pi * 2 * times) + np.sin(2 * math.pi * 40 * times)

        result = run(FrequencyFilter(cutoff=10), values, uneven)

        assert error(result, np.sin(2 * math.pi * 2 * times)) < 0.05

    @pytest.mark.parametrize(
        ("kwargs", "message"),
        [
            ({"cutoff": 100.0}, "half the sample rate, 100 Hz"),
            ({"mode": "band_pass", "cutoff": 30.0, "upper": 20.0}, "upper edge"),
            ({"mode": "band_pass", "cutoff": 30.0, "upper": 150.0}, "100 Hz"),
        ],
    )
    def test_refuses_what_the_sampling_cannot_hold(
        self, kwargs: dict[str, Any], message: str
    ) -> None:
        with pytest.raises(ValueError, match=message):
            run(FrequencyFilter(**kwargs), LOW)

    def test_refuses_time_that_does_not_move_forward(self) -> None:
        backwards = pl.Series("time", TIME.to_numpy()[::-1])

        with pytest.raises(ValueError, match="forward"):
            run(FrequencyFilter(cutoff=10), LOW, backwards)

    def test_needs_the_time_signal(self) -> None:
        df = pl.DataFrame({"x": LOW})

        with pytest.raises(ValueError, match="time"):
            FrequencyFilter(cutoff=10).filtered(df["x"], df)

    def test_a_signal_too_short_to_filter_is_left_alone(self) -> None:
        short = pl.Series("time", [0.0, 0.005, 0.01, 0.015])

        result = frequency_filter(pl.Series([1.0, 2.0, 3.0, 4.0]), short, "low_pass", 5)

        assert result.to_list() == [1.0, 2.0, 3.0, 4.0]

    def test_it_reads_the_time_column(self) -> None:
        assert FrequencyFilter().columns_read("x") == ["time"]


class TestGaussian:
    def test_smooths_without_moving_a_peak(self) -> None:
        impulse = np.zeros(800)
        impulse[400] = 1.0

        result = run(GaussianFilter(width=0.025), impulse).to_numpy()

        assert int(np.argmax(result)) == 400
        assert result[400] < 0.2
        assert result.sum() == pytest.approx(1.0, rel=1e-6)
        assert result[399] == pytest.approx(result[401])

    def test_the_width_is_in_seconds(self) -> None:
        impulse = np.zeros(800)
        impulse[400] = 1.0

        result = run(GaussianFilter(width=0.05), impulse).to_numpy()

        # a Gaussian of 0.05 s at 200 Hz is 10 samples wide, and holds 1 / (10 * sqrt(2 pi)) at its peak
        assert result[400] == pytest.approx(1 / (10 * math.sqrt(2 * math.pi)), rel=0.02)

    def test_a_gap_is_not_crossed(self) -> None:
        values = np.ones(800)
        values[:400] = 10.0
        values[400:405] = np.nan

        result = run(GaussianFilter(width=0.05), values).to_list()

        assert result[395] == pytest.approx(10.0)
        assert result[410] == pytest.approx(1.0)
        assert result[402] is None


class TestHampel:
    def test_replaces_a_spike_and_leaves_the_rest(self) -> None:
        values = np.linspace(0, 1, 50)
        spiked = values.copy()
        spiked[20] = 40.0

        result = run(HampelFilter(window=7), spiked, pl.Series(np.arange(50) / 100))

        assert result[20] == pytest.approx(values[20], abs=0.05)
        untouched = [i for i in range(50) if i != 20]
        assert np.allclose(result.to_numpy()[untouched], values[untouched])

    def test_a_gap_stays_missing(self) -> None:
        values = np.ones(30)
        values[10] = np.nan
        values[15] = 50.0

        result = run(HampelFilter(), values, pl.Series(np.arange(30) / 100)).to_list()

        assert result[10] is None
        assert result[15] == pytest.approx(1.0)


class TestDetrend:
    def test_removes_a_line_against_time(self) -> None:
        values = 5 + 3 * TIME.to_numpy() + LOW

        result = run(DetrendFilter(order=1), values)

        assert error(result, LOW) < 0.1

    def test_order_zero_removes_the_mean(self) -> None:
        result = run(DetrendFilter(order=0), np.array([1.0, 2.0, 3.0]), TIME[:3])

        assert result.to_list() == pytest.approx([-1.0, 0.0, 1.0])

    def test_without_time_it_goes_by_sample_number(self) -> None:
        df = pl.DataFrame({"x": [1.0, 3.0, 5.0, 7.0]})

        result = DetrendFilter().filtered(df["x"], df)

        assert result.to_list() == pytest.approx([0.0, 0.0, 0.0, 0.0], abs=1e-9)

    def test_a_missing_sample_stays_missing(self) -> None:
        values = np.array([1.0, np.nan, 3.0, 4.0, 5.0])

        result = run(DetrendFilter(), values, TIME[:5]).to_list()

        assert result[1] is None

    def test_needs_more_samples_than_the_degree(self) -> None:
        with pytest.raises(ValueError, match="more than"):
            run(DetrendFilter(order=3), np.array([1.0, 2.0, 3.0]), TIME[:3])


class TestRollingStat:
    def test_rms_of_a_constant_is_its_size(self) -> None:
        result = run(
            RollingStatFilter(statistic="rms", window=5), np.full(20, -3.0), TIME[:20]
        )

        assert result.drop_nulls().to_list() == pytest.approx([3.0] * 16)

    def test_std_of_a_constant_is_zero(self) -> None:
        result = run(
            RollingStatFilter(statistic="std", window=5), np.full(20, 2.0), TIME[:20]
        )

        assert result.drop_nulls().to_list() == pytest.approx([0.0] * 16)

    def test_rms_of_a_sine_is_its_amplitude_over_root_two(self) -> None:
        result = run(RollingStatFilter(statistic="rms", window=200), 2 * LOW)

        assert result.to_numpy()[400] == pytest.approx(2 / math.sqrt(2), rel=0.02)


def lab(kind: str, properties: dict[str, Any]) -> dict[str, Any]:
    return {
        "nodes": [
            {"id": 1, "type": "Signal/signal_in", "properties": {"column": "x"}},
            {
                "id": 2,
                "type": kind,
                "inputs": [{"link": 1}],
                "properties": properties,
            },
            {
                "id": 3,
                "type": "Signal/signal_out",
                "inputs": [{"link": 2}],
                "properties": {"label": "out"},
            },
        ],
        "links": [[1, 1, 0, 2, 0, "series"], [2, 2, 0, 3, 0, "series"]],
    }


class TestNodes:
    def test_a_frequency_filter_runs_in_the_lab(self) -> None:
        graph = lab(
            "Frequency/frequency_filter",
            {"mode": "low_pass", "cutoff": 10, "upper": "", "order": 4},
        )
        executor = LabExecutor(graph)

        out = executor.execute(frame(LOW + HIGH))["out"]

        assert executor.passed_through == {}
        assert error(out, LOW) < 0.02

    def test_a_cutoff_the_sampling_cannot_hold_passes_the_signal_through(self) -> None:
        executor = LabExecutor(lab("Frequency/frequency_filter", {"cutoff": 500}))

        out = executor.execute(frame(LOW))["out"]

        assert out.to_list() == pytest.approx(LOW.tolist())
        assert "half the sample rate" in str(executor.passed_through)

    @pytest.mark.parametrize(
        ("kind", "properties"),
        [
            ("Smoothing/gaussian", {"width": 0.05}),
            ("Smoothing/hampel", {"window": 7, "sigmas": 3}),
            ("Smoothing/detrend", {"order": 1}),
            ("Statistics/rolling_stat", {"statistic": "std", "window": 10}),
        ],
    )
    def test_the_other_nodes_run(self, kind: str, properties: dict[str, Any]) -> None:
        executor = LabExecutor(lab(kind, properties))

        out = executor.execute(frame(LOW + HIGH))["out"]

        assert executor.passed_through == {}
        assert len(out) == len(TIME)

    def test_a_unit_goes_through(self) -> None:
        graph = lab("Frequency/frequency_filter", {"cutoff": 10})
        measures, _ = derive(
            LabGraph.model_validate(graph), {"x": ColumnMetadata(unit="m")}
        )

        measure = measures[3, 0]

        assert measure is not None
        assert measure.text == "m"


def test_the_data_route_reports_a_cutoff_it_cannot_use(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    trial = tmp_path / "trials" / "trial_000"
    trial.mkdir(parents=True)
    frame(LOW).write_parquet(trial / SignalManager.default_output_name())
    monkeypatch.setattr(mosaic, "LAB_DIR", tmp_path / "lab")
    monkeypatch.setattr(mosaic.shared, "CURRENT_JOB", SimpleNamespace(workdir=tmp_path))
    app = FastAPI()
    app.include_router(mosaic.router, prefix="/mosaic")
    stack = {"x": [{"type": "frequency_filter", "cutoff": 500}]}

    response = TestClient(app).get(
        "/mosaic/trial_000/data",
        params={"cols": "x", "filters": json.dumps(stack)},
    )

    body = response.json()
    assert response.status_code == 200
    assert any("half the sample rate" in e for e in body["filter_errors"])
    assert body["data"]["x"][100] == pytest.approx(LOW[100])


def test_the_unused_helpers_stay_importable() -> None:
    assert lab_run.lab_column("a", "b") == "Lab/a/b"
