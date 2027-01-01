# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for metrics, numbers measured at the end of a trial with an optional unit and limits."""

import json
import math
from collections.abc import Callable
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import polars as pl
import pytest

import mujoco_mojo as mojo
from mujoco_mojo.runtime import load_metrics
from mujoco_mojo.runtime.requirements_manager import (
    RequirementSatisfied,
    RequirementTerminated,
    SimulationStopped,
)
from mujoco_mojo.runtime.runtime_manager import RuntimeManager
from mujoco_mojo.runtime.signal_manager import SignalManager
from mujoco_mojo.stochas import UnitDescriptor, UnitSystem
from mujoco_mojo.typing import Direction
from mujoco_mojo.utils.dataframe import MojoDataFrame
from mujoco_mojo.utils.statusing import METRICS_FNAME, REQUIREMENTS_FNAME, TrialStatus

PEAK = 0.25
"""The greatest `height` in the telemetry, in model units."""


@pytest.fixture
def manager(tmp_path: Path) -> RuntimeManager:
    """A runtime manager of an SI model that has finished a run, with telemetry to measure."""
    telemetry = tmp_path / "telemetry.parquet"
    pl.DataFrame({"time": [0.0, 1.0], "height": [0.1, PEAK]}).write_parquet(telemetry)
    signal_manager = MagicMock(spec=SignalManager)
    signal_manager.export_path = telemetry

    manager = RuntimeManager(signal_manager=signal_manager)
    mojo_model = mojo.MojoModel()
    mojo_model.us = UnitSystem.si()
    manager._mojo_model = mojo_model
    state = MagicMock()
    state.data.time = 1.0
    manager._last_state = state
    return manager


def peak_height(
    mojo_model: mojo.MojoModel, state: mojo.MjState, df: MojoDataFrame | None
) -> float | None:
    assert df is not None
    peak = df["height"].max()
    assert isinstance(peak, float)
    return peak


def test_a_metric_without_limits_records_a_number_and_checks_nothing(
    manager: RuntimeManager, tmp_path: Path
) -> None:
    manager.add_metric(peak_height)

    manager._evaluate_requirements()

    [result] = manager.metric_results
    assert (result.name, result.value, result.unit) == ("peak_height", PEAK, None)
    assert result.passed is None
    assert manager.requirement_results == []
    [saved] = json.loads((tmp_path / METRICS_FNAME).read_text())
    assert saved["value"] == PEAK
    assert not (tmp_path / REQUIREMENTS_FNAME).exists()


def test_a_metrics_direction_is_recorded_and_changes_no_verdict(
    manager: RuntimeManager,
) -> None:
    manager.add_metric(peak_height, direction=Direction.MAXIMIZE, upper=0.1)

    manager._evaluate_requirements()

    [result] = manager.metric_results
    assert result.direction is Direction.MAXIMIZE
    # the peak is over the limit whichever way is better
    assert result.passed is False


def test_a_metrics_comment_is_its_functions_docstring_unless_given_or_turned_off(
    manager: RuntimeManager,
) -> None:
    def described(
        mojo_model: mojo.MojoModel, state: mojo.MjState, df: MojoDataFrame | None
    ) -> float:
        """The `highest` the body got, in **metres**."""
        return PEAK

    manager.add_metric(described)
    manager.add_metric(described, name="given", comment="Given")
    manager.add_metric(described, name="off", use_docstring=False)
    manager.add_metric(lambda m, s, df: PEAK, name="lambda")

    manager._evaluate_requirements()

    assert {r.name: r.comment for r in manager.metric_results} == {
        "described": "The `highest` the body got, in **metres**.",
        "given": "Given",
        "off": "",
        "lambda": "",
    }


def test_a_metric_has_no_direction_unless_it_declares_one(
    manager: RuntimeManager,
) -> None:
    manager.add_metric(peak_height)

    manager._evaluate_requirements()

    assert manager.metric_results[0].direction is None


def test_a_metrics_comment_is_recorded_with_its_result(
    manager: RuntimeManager,
) -> None:
    manager.add_metric(peak_height, comment="Highest the body got")

    manager._evaluate_requirements()

    assert manager.metric_results[0].comment == "Highest the body got"


def test_a_metric_has_no_comment_unless_it_gives_one(manager: RuntimeManager) -> None:
    manager.add_metric(peak_height)

    manager._evaluate_requirements()

    assert manager.metric_results[0].comment == ""


def test_the_value_and_limits_are_recorded_in_the_metrics_unit(
    manager: RuntimeManager,
) -> None:
    us = UnitSystem.si()
    manager.metric("peak", unit=us.inch, lower=1 * us.inch, upper=12 * us.inch)(
        peak_height
    )

    manager._evaluate_requirements()

    [result] = manager.metric_results
    assert result.value == pytest.approx(PEAK / 0.0254)
    assert (result.lower, result.upper) == (pytest.approx(1), pytest.approx(12))
    assert str(result.unit) == "inch"
    [check] = manager.requirement_results
    assert (check.name, check.passed, check.decided_at) == ("peak", True, 1.0)
    assert check.message == "9.84252 inch (must be >= 1 inch and <= 12 inch)"


@pytest.mark.parametrize(
    ("lower", "upper", "passed"),
    [
        (None, PEAK, True),
        (PEAK, None, True),
        (None, 0.2, False),
        (0.3, None, False),
    ],
)
def test_limits_decide_the_requirement_and_include_their_ends(
    manager: RuntimeManager, lower: float | None, upper: float | None, passed: bool
) -> None:
    manager.add_metric(peak_height, lower=lower, upper=upper)

    manager._evaluate_requirements()

    assert [r.passed for r in manager.requirement_results] == [passed]
    assert manager.metric_results[0].passed is passed


def test_a_unit_from_another_system_converts_from_the_models_units(
    manager: RuntimeManager,
) -> None:
    assert manager._mojo_model is not None
    manager._mojo_model.us = UnitSystem.ips()

    # this descriptor's own scale is for a model in meters, and this one is in inches
    manager.add_metric(peak_height, unit=UnitSystem.si().inch)
    manager._evaluate_requirements()

    assert manager.metric_results[0].value == pytest.approx(PEAK)


def test_a_unit_with_an_offset_is_undone(manager: RuntimeManager) -> None:
    manager.add_metric(lambda m, s, df: 300.0, name="temp", unit=UnitSystem.si().degF)

    manager._evaluate_requirements()

    assert manager.metric_results[0].value == pytest.approx(80.33)


def _raises(
    mojo_model: mojo.MojoModel, state: mojo.MjState, df: MojoDataFrame | None
) -> float:
    raise ValueError("boom")


@pytest.mark.parametrize(
    ("fn", "message"),
    [
        (lambda m, s, df: None, "metric gave no value"),
        (lambda m, s, df: math.nan, "metric gave nan"),
        (lambda m, s, df: math.inf, "metric gave inf"),
        (_raises, "metric raised ValueError: boom"),
    ],
)
def test_a_metric_with_no_number_fails_its_limit(
    manager: RuntimeManager, fn: Callable[..., float | None], message: str
) -> None:
    manager.add_metric(fn, name="broken", upper=1.0)

    manager._evaluate_requirements()

    [result] = manager.metric_results
    assert (result.value, result.upper, result.message) == (None, 1.0, message)
    [check] = manager.requirement_results
    assert check.passed is False
    assert check.message == f"{message} (must be <= 1)"


@pytest.mark.parametrize(
    ("given", "value"),
    [(0.5, 0.5), (None, None), (math.inf, None)],
)
def test_a_metrics_message_is_saved_and_is_its_requirements_message(
    manager: RuntimeManager, given: float | None, value: float | None
) -> None:
    manager.add_metric(
        lambda m, s, df: (given, "touched down twice"), name="said", upper=1.0
    )

    manager._evaluate_requirements()

    [result] = manager.metric_results
    assert (result.value, result.message) == (value, "touched down twice")
    [check] = manager.requirement_results
    assert (check.passed, check.message) == (value is not None, "touched down twice")


def test_a_metric_without_limits_keeps_its_message(manager: RuntimeManager) -> None:
    manager.add_metric(
        lambda m, s, df: (2.0, "second bounce"), name="said", unit=UnitSystem.si().cm
    )

    manager._evaluate_requirements()

    [result] = manager.metric_results
    assert (result.value, result.message) == (pytest.approx(200.0), "second bounce")
    assert manager.requirement_results == []


def test_a_requirement_and_a_metric_cannot_share_a_name(
    manager: RuntimeManager,
) -> None:
    manager.add_requirement(lambda m, s, df: (True, "ok"), name="first")
    manager.add_metric(peak_height, name="second")

    with pytest.raises(ValueError, match="already been registered"):
        manager.add_metric(peak_height, name="first")
    with pytest.raises(ValueError, match="already been registered"):
        manager.add_metric(peak_height, name="second")
    with pytest.raises(ValueError, match="already been registered"):
        manager.add_requirement(lambda m, s, df: (True, "ok"), name="second")


@pytest.mark.parametrize(
    "kwargs",
    [
        {"unit": "inch"},
        {"unit": UnitDescriptor(name="bananas", scale=1.0)},
        {"lower": 2.0, "upper": 1.0},
        {"upper": math.nan},
    ],
)
def test_a_metric_that_cannot_be_recorded_is_refused_when_registered(
    manager: RuntimeManager, kwargs: dict[str, Any]
) -> None:
    with pytest.raises(ValueError):
        manager.add_metric(peak_height, **kwargs)


@pytest.mark.parametrize(
    "unit",
    [UnitDescriptor(name="bananas", scale=1.0), UnitDescriptor(name="inch")],
)
def test_without_a_unit_system_the_descriptor_has_to_convert_on_its_own(
    manager: RuntimeManager, unit: UnitDescriptor
) -> None:
    assert manager._mojo_model is not None
    manager._mojo_model.us = None

    with pytest.raises((ValueError, RuntimeError)):
        manager.add_metric(peak_height, unit=unit)


def test_only_metrics_with_limits_are_listed_among_the_requirements(
    manager: RuntimeManager,
) -> None:
    manager.add_requirement(lambda m, s, df: (True, "ok"), name="check")
    manager.add_metric(peak_height, name="limited", upper=1.0)
    manager.add_metric(peak_height, name="unlimited")

    assert [s.name for s in manager.requirements.states()] == ["check", "limited"]


def test_a_metric_alone_keeps_telemetry_captured_while_not_recording() -> None:
    manager = RuntimeManager(_skip_recording=True)
    assert not manager._capturing_telemetry

    manager.add_metric(peak_height)

    assert manager._capturing_telemetry


def test_the_unit_survives_a_round_trip_through_the_trial_status(
    manager: RuntimeManager,
) -> None:
    manager.add_metric(peak_height, unit=UnitSystem.si().inch)
    manager._evaluate_requirements()

    status = TrialStatus(trial_num=0, metrics=manager.metric_results)
    loaded = TrialStatus.model_validate_json(status.model_dump_json())

    [result] = loaded.metrics
    assert result.unit is not None
    assert result.unit.name == "inch"
    assert result.value == pytest.approx(PEAK / 0.0254)


def run_live(
    manager: RuntimeManager, values: list[float | None], **options: Any
) -> list[float | None]:
    """Registers a metric that gives `values` one per call, then steps once for each but the last, which the end of the trial takes. Returns the values left over."""
    left = list(values)
    manager.add_metric(lambda m, s, df: left.pop(0), name="load", every=1, **options)
    for time in range(len(values) - 1):
        state = MagicMock()
        state.data.time = float(time)
        manager.requirements.step(
            state,
            signal_manager=manager.signal_manager,
            mojo_model=manager._mojo_model,
        )
    return left


def posted(manager: RuntimeManager, attr: str) -> list[float]:
    """What was posted to the metric's `attr` signal, step by step."""
    signal_manager: Any = manager.signal_manager
    return [
        call.kwargs["value"]
        for call in signal_manager.post.call_args_list
        if str(call.kwargs["column"]) == f"Requirements/load:{attr}"
    ]


def test_a_live_metric_posts_its_number_and_verdict(manager: RuntimeManager) -> None:
    run_live(manager, [1.0, None, 3.0, 2.0], upper=5.0)

    assert posted(manager, "value") == [1.0, 1.0, 3.0]
    assert posted(manager, "result") == [1.0, 1.0, 1.0]
    manager._evaluate_requirements()
    [verdict] = manager.requirement_results
    assert verdict.passed
    assert verdict.every == 1


def test_a_live_breach_fails_a_metric_that_ends_within_its_limits(
    manager: RuntimeManager,
) -> None:
    run_live(manager, [1.0, 9.0, 1.0], upper=5.0, latch_on_fail=False)

    manager._evaluate_requirements()

    [verdict] = manager.requirement_results
    assert not verdict.passed
    assert "failed 1/2 live checks, first at t=1.000000" in verdict.message
    [result] = manager.metric_results
    assert (result.value, result.within_limits, result.passed) == (1.0, True, False)


def test_a_latched_metric_keeps_posting_and_measuring_its_number(
    manager: RuntimeManager,
) -> None:
    run_live(manager, [9.0, 7.0, 2.0], upper=5.0)

    assert posted(manager, "value") == [9.0, 7.0]
    assert posted(manager, "result") == [0.0, 0.0]
    manager._evaluate_requirements()
    [verdict] = manager.requirement_results
    assert verdict.message.startswith("latched failed at t=0.000000")
    [result] = manager.metric_results
    assert (result.value, result.passed) == (2.0, False)


def test_a_latched_metric_that_posts_nothing_is_still_measured(
    manager: RuntimeManager,
) -> None:
    run_live(manager, [9.0, 7.0, 2.0], upper=5.0, post_result=False)

    assert manager.last_value("load") == 7.0
    signal_manager: Any = manager.signal_manager
    signal_manager.post.assert_not_called()


def test_last_value_is_the_latest_number_in_the_metrics_unit(
    manager: RuntimeManager,
) -> None:
    def load(
        m: mojo.MojoModel, s: mojo.MjState, df: MojoDataFrame | None
    ) -> float | None:
        return numbers.pop(0)

    numbers = [None, 0.0254, None]
    manager.add_metric(load, every=1, unit=UnitSystem.si().inch)
    seen = [manager.last_value(load)]
    for time in range(3):
        state = MagicMock()
        state.data.time = float(time)
        manager.requirements.step(
            state, signal_manager=None, mojo_model=manager._mojo_model
        )
        seen.append(manager.last_value("load"))

    assert seen == [None, None, pytest.approx(1.0), pytest.approx(1.0)]


def test_saved_metrics_are_read_back_by_name(
    manager: RuntimeManager, tmp_path: Path
) -> None:
    assert load_metrics(tmp_path / "telemetry.parquet") == {}
    manager.add_metric(peak_height, unit=UnitSystem.si().inch, upper=1.0)
    manager._evaluate_requirements()

    # an objective is given the telemetry file, and anything else may hold the folder
    for path in (tmp_path / "telemetry.parquet", tmp_path):
        result = load_metrics(path)["peak_height"]
        assert result.value == pytest.approx(PEAK / 0.0254)
        assert result.passed


@pytest.mark.parametrize("name", ["inch", "newton * meter", "degF"])
def test_a_loaded_unit_converts_back_to_model_units(
    manager: RuntimeManager, tmp_path: Path, name: str
) -> None:
    us = UnitSystem.si()
    manager.add_metric(peak_height, unit=us[name])
    manager._evaluate_requirements()

    result = load_metrics(tmp_path, us)["peak_height"]

    assert result.value is not None and result.unit is not None
    assert result.value * result.unit == pytest.approx(PEAK)
    # only the name is saved, so there is nothing to convert with without a unit system
    unresolved = load_metrics(tmp_path)["peak_height"].unit
    assert unresolved is not None
    with pytest.raises(RuntimeError):
        float(unresolved)


def test_a_requirement_that_posts_nothing_still_has_its_verdict(
    manager: RuntimeManager,
) -> None:
    manager.add_requirement(
        lambda m, s, df: (False, "no"), name="check", every=1, post_result=False
    )

    state = MagicMock()
    state.data.time = 0.0
    manager.requirements.step(
        state, signal_manager=manager.signal_manager, mojo_model=manager._mojo_model
    )
    manager._evaluate_requirements()

    signal_manager: Any = manager.signal_manager
    signal_manager.post.assert_not_called()
    [verdict] = manager.requirement_results
    assert not verdict.passed


def test_a_live_metric_without_limits_posts_only_its_number(
    manager: RuntimeManager,
) -> None:
    run_live(manager, [1.0, 2.0, 3.0])

    assert posted(manager, "value") == [1.0, 2.0]
    assert posted(manager, "result") == []
    manager._evaluate_requirements()
    assert manager.requirement_results == []
    [result] = manager.metric_results
    assert (result.value, result.passed) == (3.0, None)


@pytest.mark.parametrize(
    ("option", "value", "raised"),
    [
        ("terminate_on_fail", 9.0, RequirementTerminated),
        ("terminate_on_pass", 1.0, RequirementSatisfied),
    ],
)
def test_a_metric_can_end_the_trial(
    manager: RuntimeManager,
    option: str,
    value: float,
    raised: type[SimulationStopped],
) -> None:
    with pytest.raises(raised, match="metric 'load'"):
        run_live(manager, [value, value], upper=5.0, **{option: True})


def test_last_passed_reads_a_metrics_live_verdict(manager: RuntimeManager) -> None:
    def load(m: mojo.MojoModel, s: mojo.MjState, df: MojoDataFrame | None) -> float:
        return 9.0

    manager.add_metric(load, every=1, upper=5.0)
    state = MagicMock()
    state.data.time = 0.0
    manager.requirements.step(
        state, signal_manager=None, mojo_model=manager._mojo_model
    )

    assert manager.last_passed(load, state) is False
    assert manager.last_passed("load", state) is False
