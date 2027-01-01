# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

import json
import threading
from pathlib import Path
from unittest.mock import MagicMock, patch

import mujoco
import numpy as np
import polars as pl
import pytest

from mujoco_mojo.mj_state import MjState
from mujoco_mojo.mjcf.mujoco_attr.body_attr.geom import GeomMesh
from mujoco_mojo.mjcf.mujoco_attr.body_attr.joint import Joint
from mujoco_mojo.mojo_model import MojoModel
from mujoco_mojo.runtime.load import JointFriction, Load
from mujoco_mojo.runtime.runtime_manager import RuntimeManager
from mujoco_mojo.runtime.signal_manager import SignalManager
from mujoco_mojo.typing import GeomName, JointName, MeshName
from mujoco_mojo.utils.dataframe import MojoDataFrame
from mujoco_mojo.utils.proximity import Proximity
from mujoco_mojo.utils.signal_metadata import TransformType
from mujoco_mojo.utils.statusing import (
    METRICS_FNAME,
    REQUIREMENTS_FNAME,
    RequirementResult,
    TrialStatus,
)
from typing import Any, Never

type MjSetup = tuple[mujoco.MjModel, mujoco.MjData]


class MockLoad(Load):
    """Minimal concrete Load for testing the abstract base."""

    def resolve_ids(self, state: MjState) -> None:
        pass

    def apply_load(self, state: MjState) -> None:
        pass


def test_runtime_manager_lifecycle(rm: SignalManager) -> None:
    """Verify that __enter__ and __exit__ handle cleanup correctly."""
    # Patch close to ensure it's called
    with patch.object(rm, "close") as mock_close:
        with RuntimeManager(signal_manager=rm) as mgr:
            assert mgr._resolved is False

        # Verify close was called on exit
        mock_close.assert_called_once()


def test_a_step_that_takes_no_sample_skips_the_forward_pass_a_sample_needs(
    mj_setup: MjSetup, rm: SignalManager
) -> None:
    """Every step runs one forward pass at its start, and one more only where signals are sampled, so decimating the signals saves the passes between."""
    model, data = mj_setup
    state = MjState(model, data)
    rm.record_decimation = 3
    mgr = RuntimeManager(signal_manager=rm)

    with patch(
        "mujoco_mojo.runtime.runtime_manager.mujoco.mj_forward", wraps=mujoco.mj_forward
    ) as forward:
        for _ in range(6):
            mgr.step(state)

    # six at the start of a step, and one more for each of the two sampled steps
    assert forward.call_count == 8


def test_resolution_on_first_step(mj_setup: MjSetup, rm: SignalManager) -> None:
    """Verify that resolve() is automatically called during the first step."""
    model, data = mj_setup
    state = MjState(model, data)
    mgr = RuntimeManager(signal_manager=rm)

    # Add a mock load
    load: Load = MagicMock(spec=Load)
    mgr.add_load(load)

    # First step
    mgr.step(state)

    assert mgr._resolved is True
    load.resolve_ids.assert_called_once_with(state)


def test_buffer_clearing_hygiene(mj_setup: MjSetup) -> None:
    """CRITICAL: Verify that step() clears the applied force buffers."""
    model, data = mj_setup
    state = MjState(model, data)
    mgr = RuntimeManager(signal_manager=None)

    # Manually dirty the buffers
    data.qfrc_applied[0] = 50.0
    data.xfrc_applied[1, 0] = 50.0  # Index 1 is 'body1' (Index 0 is world)
    data.ctrl[0] = 1.0

    mgr.step(state)

    # Assertions
    assert np.all(data.qfrc_applied == 0), "qfrc_applied was not cleared"
    assert np.all(data.xfrc_applied == 0), "xfrc_applied was not cleared"
    assert np.all(data.ctrl == 0), "ctrl was not cleared"


def test_buffer_clearing_is_individually_disableable(mj_setup: MjSetup) -> None:
    """Each buffer's clearing can be disabled independently via step() arguments."""
    model, data = mj_setup
    state = MjState(model, data)
    mgr = RuntimeManager(signal_manager=None)

    data.qfrc_applied[0] = 50.0
    data.xfrc_applied[1, 0] = 50.0
    data.ctrl[0] = 1.0

    mgr.step(
        state,
        clear_xfrc_applied=False,
        clear_qfrc_applied=False,
        clear_ctrl=False,
    )

    assert data.qfrc_applied[0] == pytest.approx(50.0), "qfrc_applied was cleared"
    assert data.xfrc_applied[1, 0] == pytest.approx(50.0), "xfrc_applied was cleared"
    assert data.ctrl[0] == pytest.approx(1.0), "ctrl was cleared"


def test_video_capture_with_arrows(mj_setup: MjSetup) -> None:
    """Verify that recorder captures frames and requests visuals from loads."""
    model, data = mj_setup
    state = MjState(model, data)

    # Mock a recorder and a load
    mock_recorder = MagicMock()
    mock_load: Load = MagicMock(spec=Load)
    mock_load.get_visuals.return_value = [{"pos": [0, 0, 0], "vec": [1, 1, 1]}]

    mgr = RuntimeManager()
    mgr.add_load(mock_load)
    mgr.add_video_recorder(mock_recorder)

    mgr.step(state)

    # Ensure capture_frame was called with the arrows from the load
    mock_recorder.capture_frame.assert_called_once()
    _args, kwargs = mock_recorder.capture_frame.call_args
    assert "custom_arrows" in kwargs
    assert len(kwargs["custom_arrows"]) == 1


def test_remove_video_recorder_removes_that_recorder_by_identity() -> None:
    """Two recorders that compare equal are still two recorders, so removing one must leave the other."""
    first, second = MagicMock(), MagicMock()
    first.__eq__.return_value = True
    second.__eq__.return_value = True
    mgr = RuntimeManager(video_recorders=[first, second])

    mgr.remove_video_recorder(second)

    assert len(mgr.video_recorders) == 1
    assert mgr.video_recorders[0] is first


def test_remove_video_recorder_raises_when_not_registered() -> None:
    with pytest.raises(ValueError, match="not registered"):
        RuntimeManager().remove_video_recorder(MagicMock())


def test_video_capture_skipped_when_recording_disabled(mj_setup: MjSetup) -> None:
    """`_skip_recording` must gate video frame capture the same way it gates telemetry."""
    model, data = mj_setup
    state = MjState(model, data)

    mock_recorder = MagicMock()
    mgr = RuntimeManager(video_recorders=[mock_recorder], _skip_recording=True)

    mgr.step(state)

    mock_recorder.capture_frame.assert_not_called()
    assert mgr.recording is False


def test_save_recordings_skips_log_when_no_frames_captured(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """save_recordings still saves/closes every recorder (releasing its GL context) but shouldn't claim video was saved when nothing was captured."""
    mock_recorder = MagicMock(frame_count=0)
    mgr = RuntimeManager(video_recorders=[mock_recorder])

    with caplog.at_level("INFO"):
        mgr.save_recordings()

    mock_recorder.save.assert_called_once()
    mock_recorder.close.assert_called_once()
    assert not any("Saving" in r.message for r in caplog.records)


def test_save_recordings_frees_renderers_on_the_calling_thread() -> None:
    """A renderer's GL context is current on the thread that ran the simulation, and freeing it from the save pool's threads fails, so it is freed before the pool starts."""
    freed_on: list[int] = []
    mock_recorder = MagicMock(frame_count=1)
    mock_recorder.close_renderer.side_effect = lambda: freed_on.append(
        threading.get_ident()
    )
    mgr = RuntimeManager(video_recorders=[mock_recorder])

    mgr.save_recordings()

    assert freed_on == [threading.get_ident()]
    mock_recorder.save.assert_called_once()


@patch("mujoco_mojo.runtime.runtime_manager.ThreadPoolExecutor")
def test_parallel_video_save(mock_executor_cls: MagicMock, rm: SignalManager) -> None:
    """Verify that save_recordings uses parallel execution."""
    mock_recorder = MagicMock(frame_count=1)
    mgr = RuntimeManager(video_recorders=[mock_recorder])

    mgr.save_recordings()

    # Verify ThreadPoolExecutor was used
    mock_executor = mock_executor_cls.return_value.__enter__.return_value
    assert mock_executor.submit.called


def test_add_load_warns_on_duplicate_name(caplog: pytest.LogCaptureFixture) -> None:
    """add_load logs a warning when the same load name is registered twice."""
    mgr = RuntimeManager()
    load_a: Load = MagicMock(spec=Load)
    load_a.name = "my_force"
    load_b: Load = MagicMock(spec=Load)
    load_b.name = "my_force"

    mgr.add_load(load_a)
    with caplog.at_level("WARNING"):
        mgr.add_load(load_b)

    assert any("my_force" in r.message for r in caplog.records)
    assert len(mgr.loads) == 2


def test_add_proximity_warns_on_duplicate_pair(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """add_proximity logs a warning when the same geom pair is registered twice."""
    mgr = RuntimeManager()
    g1 = GeomMesh(name=GeomName("geom_a"), mesh=MeshName("mesh_a"))
    g2 = GeomMesh(name=GeomName("geom_b"), mesh=MeshName("mesh_b"))

    p1 = Proximity(volume_1=g1, volume_2=g2, dist_max=1.0)
    p2 = Proximity(volume_1=g1, volume_2=g2, dist_max=1.0)

    mgr.add_proximity(p1)
    with caplog.at_level("WARNING"):
        mgr.add_proximity(p2)

    assert any("geom_a" in r.message or "geom_b" in r.message for r in caplog.records)
    assert len(mgr.proximities) == 2


def test_exit_closes_signal_manager(rm: SignalManager) -> None:
    """__exit__ calls close() on the signal_manager."""
    with patch.object(rm, "close") as mock_close:
        with RuntimeManager(signal_manager=rm):
            pass
        mock_close.assert_called_once()


def test_step_records_via_signal_manager(mj_setup: MjSetup, rm: SignalManager) -> None:
    """step() calls signal_manager.record() when a signal_manager is attached."""
    model, data = mj_setup
    state = MjState(model, data)

    with patch.object(rm, "record") as mock_record:
        mgr = RuntimeManager(signal_manager=rm)
        mgr.step(state)
        mock_record.assert_called_once_with(state)


def test_step_calls_sync_hook(mj_setup: tuple[mujoco.MjModel, mujoco.MjData]) -> None:
    """step() invokes _sync_hook with (state, arrows, lines) after physics integration."""
    model, data = mj_setup
    state = MjState(model, data)

    hook = MagicMock()
    mgr = RuntimeManager(_sync_hook=hook, playback_speed=0)
    mgr.step(state)

    hook.assert_called_once()
    call_args = hook.call_args[0]
    assert call_args[0] is state
    assert isinstance(call_args[1], list)  # arrows
    assert isinstance(call_args[2], list)  # lines


@patch("mujoco_mojo.runtime.runtime_manager.ThreadPoolExecutor")
def test_exit_saves_recordings_when_present(
    mock_executor_cls: MagicMock, rm: SignalManager
) -> None:
    """__exit__ calls save_recordings() when video_recorders is non-empty."""
    mock_recorder = MagicMock(frame_count=1)
    with RuntimeManager(signal_manager=rm, video_recorders=[mock_recorder]):
        pass

    mock_executor = mock_executor_cls.return_value.__enter__.return_value
    assert mock_executor.submit.called


def test_step_calls_proximity_get_visuals(
    mj_setup: tuple[mujoco.MjModel, mujoco.MjData],
) -> None:
    """step() calls get_visuals on registered proximities when a sync_hook is set."""
    model, data = mj_setup
    state = MjState(model, data)

    mock_proximity = MagicMock()
    mock_proximity.get_visuals.return_value = None  # no line returned

    hook = MagicMock()
    mgr = RuntimeManager(_sync_hook=hook, playback_speed=0)
    mgr.proximities.append(mock_proximity)
    mgr.step(state)

    mock_proximity.get_visuals.assert_called_once_with(state, mgr.signal_manager)


@pytest.mark.parametrize(
    ("due", "shown", "asked"),
    [(True, True, True), (True, False, False), (False, True, False)],
)
def test_step_only_asks_for_lines_a_video_will_draw(
    mj_setup: tuple[mujoco.MjModel, mujoco.MjData],
    due: bool,
    shown: bool,
    asked: bool,
) -> None:
    model, data = mj_setup
    state = MjState(model, data)

    proximity, recorder, tracer = MagicMock(), MagicMock(), MagicMock()
    proximity.get_visuals.return_value = None
    tracer.get_visuals.return_value = []
    recorder.is_due.return_value = due
    recorder.show_proximities = recorder.show_traces = shown
    mgr = RuntimeManager(playback_speed=0)
    mgr.proximities.append(proximity)
    mgr.tracers.append(tracer)
    mgr.video_recorders.append(recorder)
    mgr.step(state)

    assert proximity.get_visuals.called is asked
    assert tracer.get_visuals.called is asked
    # the trail keeps its history between frames, and the recorder its schedule
    assert tracer.update.called is shown
    recorder.capture_frame.assert_called_once()


def _karnopp_load() -> JointFriction:
    return JointFriction.karnopp(
        name="k",
        joint=Joint(name=JointName("joint1")),
        mu_kinetic=0.3,
        mu_static=0.5,
        velocity_threshold=0.01,
    )


def test_rne_post_constraint_not_called_when_nothing_reads_it(
    mj_setup: tuple[mujoco.MjModel, mujoco.MjData],
) -> None:
    """step() never calls mj_rnePostConstraint on its own; it's only triggered lazily by an accessor that reads cfrc_int/cacc."""
    model, data = mj_setup
    state = MjState(model, data)
    mgr = RuntimeManager()

    with patch(
        "mujoco_mojo.runtime.runtime_manager.mujoco.mj_rnePostConstraint"
    ) as mock_rne:
        mgr.step(state)
    mock_rne.assert_not_called()


def test_rne_post_constraint_called_once_when_karnopp_applies_load(
    mj_setup: tuple[mujoco.MjModel, mujoco.MjData],
) -> None:
    """A karnopp friction load reads Joint.rt_bearing_load during apply_load, which lazily triggers mj_rnePostConstraint exactly once per step."""
    model, data = mj_setup
    state = MjState(model, data)
    mgr = RuntimeManager()
    mgr.add_load(_karnopp_load())

    with patch(
        "mujoco_mojo.runtime.runtime_manager.mujoco.mj_rnePostConstraint",
        wraps=mujoco.mj_rnePostConstraint,
    ) as mock_rne:
        mgr.step(state)
    mock_rne.assert_called_once_with(state.model, state.data)


def test_rne_post_constraint_invalidated_for_next_step(
    mj_setup: tuple[mujoco.MjModel, mujoco.MjData],
) -> None:
    """The freshness flag is invalidated by step()'s mj_forward/mj_step calls, so a second step() re-triggers mj_rnePostConstraint rather than reusing stale data."""
    model, data = mj_setup
    state = MjState(model, data)
    mgr = RuntimeManager()
    mgr.add_load(_karnopp_load())

    with patch(
        "mujoco_mojo.runtime.runtime_manager.mujoco.mj_rnePostConstraint",
        wraps=mujoco.mj_rnePostConstraint,
    ) as mock_rne:
        mgr.step(state)
        mgr.step(state)
    assert mock_rne.call_count == 2


# --- Requirements checker ---


def test_requirements_passed_none_when_empty() -> None:
    """requirements_passed is None when no requirements were registered."""
    status = TrialStatus(trial_num=0)
    assert status.requirements_passed is None


def test_requirements_passed_true_when_all_pass() -> None:
    """requirements_passed is True when every result has passed=True."""
    status = TrialStatus(
        trial_num=0,
        requirements=[
            RequirementResult(name="a", passed=True, message="ok"),
            RequirementResult(name="b", passed=True, message="also ok"),
        ],
    )
    assert status.requirements_passed is True


def test_requirements_passed_false_when_any_fail() -> None:
    """requirements_passed is False when at least one result has passed=False."""
    status = TrialStatus(
        trial_num=0,
        requirements=[
            RequirementResult(name="a", passed=True, message="ok"),
            RequirementResult(name="b", passed=False, message="nope"),
        ],
    )
    assert status.requirements_passed is False


def test_requirements_round_trip_through_json(tmp_path: Path) -> None:
    """Requirements survive a model_dump_json/model_validate_json round-trip."""
    status = TrialStatus(
        trial_num=0,
        requirements=[RequirementResult(name="q", passed=True, message="good")],
    )
    restored = TrialStatus.model_validate_json(status.model_dump_json())
    assert len(restored.requirements) == 1
    assert restored.requirements[0].name == "q"
    assert restored.requirements_passed is True


def test_add_requirement_registers_fn() -> None:
    """add_requirement registers fn under its name in _requirements."""
    mgr = RuntimeManager()

    def fn(m: MojoModel, s: MjState, df: MojoDataFrame | None) -> tuple[bool, str]:
        return True, "ok"

    mgr.add_requirement(fn, name="my_check")

    assert len(mgr._requirements) == 1
    assert mgr._requirements["my_check"].name == "my_check"
    assert mgr._requirements["my_check"].fn is fn


def test_add_requirement_rejects_duplicate_name() -> None:
    """Registering two requirements under the same name raises ValueError instead of silently overwriting or duplicating."""
    mgr = RuntimeManager()

    mgr.add_requirement(lambda m, s, df: (True, "ok"), name="dup")
    with pytest.raises(ValueError, match="dup"):
        mgr.add_requirement(lambda m, s, df: (True, "ok again"), name="dup")

    assert len(mgr._requirements) == 1


@pytest.mark.parametrize("every", [0, -5])
def test_add_requirement_rejects_every_below_one(every: int) -> None:
    mgr = RuntimeManager()

    with pytest.raises(ValueError, match="at least 1"):
        mgr.add_requirement(lambda m, s, df: (True, "ok"), name="live", every=every)

    assert len(mgr._requirements) == 0


def test_requirement_decorator_registers_and_returns_fn() -> None:
    """@rm.requirement() registers the function and returns it unchanged."""
    mgr = RuntimeManager()

    @mgr.requirement("decorated")
    def check(
        model: MojoModel, state: MjState, df: MojoDataFrame | None
    ) -> tuple[bool, str]:
        return True, "decorated ok"

    assert len(mgr._requirements) == 1
    assert mgr._requirements["decorated"].name == "decorated"
    # the decorator must return the original function unchanged (not a wrapper)
    assert mgr._requirements["decorated"].fn is check


def test_evaluate_requirements_stores_results_and_writes_json(tmp_path: Path) -> None:
    """_evaluate_requirements reads the parquet, calls each fn, stores results, and writes requirements.json."""
    parquet_path = tmp_path / "telemetry.parquet"
    pl.DataFrame({"time": [0.0, 1.0], "Signal/A": [1.0, 2.0]}).write_parquet(
        parquet_path
    )

    sm = MagicMock(spec=SignalManager)
    sm.export_path = parquet_path
    mgr = RuntimeManager(signal_manager=sm)
    mgr._mojo_model = MagicMock()
    mgr._last_state = MagicMock()
    mgr.add_requirement(lambda m, s, df: (True, "height ok"), name="height_check")
    mgr.add_requirement(lambda m, s, df: (False, "speed too low"), name="speed_check")

    mgr._evaluate_requirements()

    assert len(mgr.requirement_results) == 2
    r0, r1 = mgr.requirement_results
    assert r0.name == "height_check" and r0.passed is True and r0.message == "height ok"
    assert (
        r1.name == "speed_check"
        and r1.passed is False
        and r1.message == "speed too low"
    )

    saved = json.loads((tmp_path / "requirements.json").read_text())
    assert [
        {"name": r["name"], "passed": r["passed"], "message": r["message"]}
        for r in saved
    ] == [
        {"name": "height_check", "passed": True, "message": "height ok"},
        {"name": "speed_check", "passed": False, "message": "speed too low"},
    ]
    # config metadata (every/terminate/latch) and decided_at are also persisted
    assert all(
        {
            "decided_at",
            "every",
            "terminate_on_fail",
            "terminate_on_pass",
            "latch_on_fail",
            "latch_on_pass",
        }
        <= r.keys()
        for r in saved
    )


def test_requirement_fn_receives_model_and_dataframe(tmp_path: Path) -> None:
    """_evaluate_requirements passes _mojo_model and a MojoDataFrame to each fn."""
    parquet_path = tmp_path / "telemetry.parquet"
    pl.DataFrame({"time": [0.0], "Signal/A": [42.0]}).write_parquet(parquet_path)

    sm = MagicMock(spec=SignalManager)
    sm.export_path = parquet_path
    fake_model = MagicMock()
    captured: list[tuple[Any, ...]] = []

    mgr = RuntimeManager(signal_manager=sm)
    mgr._mojo_model = fake_model
    mgr._last_state = MagicMock()
    mgr.add_requirement(
        lambda m, s, df: captured.append((m, df)) or (True, "ok"), name="capture"
    )

    mgr._evaluate_requirements()

    assert len(captured) == 1
    assert captured[0][0] is fake_model
    # df should contain the column we wrote
    received_df = captured[0][1]
    assert "Signal/A" in received_df.columns
    assert received_df["Signal/A"][0] == pytest.approx(42.0)


def test_requirement_exception_recorded_as_failure(tmp_path: Path) -> None:
    """When a requirement fn raises, the exception is caught and recorded as passed=False."""
    parquet_path = tmp_path / "telemetry.parquet"
    pl.DataFrame({"time": [0.0]}).write_parquet(parquet_path)

    sm = MagicMock(spec=SignalManager)
    sm.export_path = parquet_path
    mgr = RuntimeManager(signal_manager=sm)
    mgr._mojo_model = MagicMock()
    mgr._last_state = MagicMock()

    def bad_check(model: MojoModel, state: MjState, df: MojoDataFrame | None) -> Never:
        raise ValueError("boom")

    mgr.add_requirement(bad_check, name="bad")
    mgr._evaluate_requirements()

    assert len(mgr.requirement_results) == 1
    result = mgr.requirement_results[0]
    assert result.passed is False
    assert "ValueError" in result.message
    assert "boom" in result.message


def test_exit_evaluates_requirements_on_success(tmp_path: Path) -> None:
    """__exit__ evaluates requirements when the simulation completes without an exception."""
    parquet_path = tmp_path / "telemetry.parquet"
    pl.DataFrame({"time": [0.0]}).write_parquet(parquet_path)

    sm = MagicMock(spec=SignalManager)
    sm.export_path = parquet_path
    check_called: list[bool] = []

    with RuntimeManager(signal_manager=sm) as mgr:
        mgr._mojo_model = MagicMock()
        mgr._last_state = MagicMock()
        mgr.add_requirement(
            lambda m, s, df: check_called.append(True) or (True, "ok"), name="check"
        )

    assert check_called
    assert len(mgr.requirement_results) == 1


def test_exit_skips_requirements_on_simulation_exception(rm: SignalManager) -> None:
    """__exit__ does not evaluate requirements when the simulation raised an exception."""
    check_called: list[bool] = []

    mgr = RuntimeManager(signal_manager=rm)
    mgr.__enter__()
    mgr._mojo_model = MagicMock()
    mgr.add_requirement(
        lambda m, s, df: check_called.append(True) or (True, "ok"), name="check"
    )
    mgr.__exit__(RuntimeError, RuntimeError("sim failed"), None)

    assert not check_called
    assert len(mgr.requirement_results) == 0


def test_exit_skips_requirements_without_mojo_model(rm: SignalManager) -> None:
    """__exit__ does not evaluate requirements when _mojo_model was never set."""
    check_called: list[bool] = []

    with RuntimeManager(signal_manager=rm) as mgr:
        mgr.add_requirement(
            lambda m, s, df: check_called.append(True) or (True, "ok"), name="check"
        )
        # _mojo_model intentionally left as None

    assert not check_called
    assert len(mgr.requirement_results) == 0


def test_live_failure_marks_requirement_failed_at_end_of_trial(tmp_path: Path) -> None:
    """A live requirement that fails at any point during the run is failed for the trial, even if its end-of-trial evaluation passes."""
    parquet_path = tmp_path / "telemetry.parquet"
    pl.DataFrame({"time": [0.0]}).write_parquet(parquet_path)

    sm = MagicMock(spec=SignalManager)
    sm.export_path = parquet_path
    mgr = RuntimeManager(signal_manager=sm)
    mgr._mojo_model = MagicMock()

    live_results = iter([True, False, True])

    def flaky(
        model: MojoModel, state: MjState, df: MojoDataFrame | None
    ) -> tuple[bool, str]:
        if df is None:
            return next(live_results), "live check"
        return True, "recovered by end of trial"

    # latch_on_fail=False: this test exercises the sticky-failure-without-latching
    # message format specifically, so keep it from latching after the first False
    mgr.add_requirement(flaky, name="flaky", every=1, latch_on_fail=False)

    for sim_time in (0.1, 0.2, 0.3):
        state = MagicMock()
        state.data.time = sim_time
        mgr.requirements.step(state, signal_manager=None, mojo_model=mgr._mojo_model)

    mgr._last_state = state
    mgr._evaluate_requirements()

    result = mgr.requirement_results[0]
    assert result.passed is False
    assert "1/3 live checks" in result.message
    assert "t=0.200000" in result.message
    assert "end-of-trial evaluation passed" in result.message


def test_live_passes_keep_end_of_trial_result(tmp_path: Path) -> None:
    """A live requirement that never fails during the run keeps its end-of-trial result."""
    parquet_path = tmp_path / "telemetry.parquet"
    pl.DataFrame({"time": [0.0]}).write_parquet(parquet_path)

    sm = MagicMock(spec=SignalManager)
    sm.export_path = parquet_path
    mgr = RuntimeManager(signal_manager=sm)
    mgr._mojo_model = MagicMock()

    mgr.add_requirement(lambda m, s, df: (True, "always ok"), name="steady", every=1)

    state = MagicMock()
    state.data.time = 0.1
    mgr.requirements.step(state, signal_manager=None, mojo_model=mgr._mojo_model)

    mgr._last_state = state
    mgr._evaluate_requirements()

    result = mgr.requirement_results[0]
    assert result.passed is True
    assert result.message == "always ok"


def test_undetermined_live_results_excluded_from_failure_count(tmp_path: Path) -> None:
    """None verdicts are cached but excluded from the failed-live-checks count and denominator in the end-of-trial message, even though they sit in _live_cache alongside True/False entries."""
    parquet_path = tmp_path / "telemetry.parquet"
    pl.DataFrame({"time": [0.0]}).write_parquet(parquet_path)

    sm = MagicMock(spec=SignalManager)
    sm.export_path = parquet_path
    mgr = RuntimeManager(signal_manager=sm)
    mgr._mojo_model = MagicMock()

    # 5 live evaluations: None, True, False, None, True. Only the 3
    # determinate ones (True, False, True) should count as "live checks"
    live_results = iter([None, True, False, None, True])

    def flaky(
        model: MojoModel, state: MjState, df: MojoDataFrame | None
    ) -> tuple[bool | None, str]:
        if df is None:
            return next(live_results), "live check"
        return True, "recovered by end of trial"

    # latch_on_fail=False: keep observing all 5 evaluations rather than
    # latching after the False, since the test is specifically about counting them
    mgr.add_requirement(flaky, name="flaky", every=1, latch_on_fail=False)

    for sim_time in (0.1, 0.2, 0.3, 0.4, 0.5):
        state = MagicMock()
        state.data.time = sim_time
        mgr.requirements.step(state, signal_manager=None, mojo_model=mgr._mojo_model)

    # all 5 evaluations are cached, including the undetermined ones
    assert len(mgr.requirements._live_cache) == 5
    assert mgr.requirements._live_cache["flaky", 0.1] is None
    assert mgr.requirements._live_cache["flaky", 0.4] is None

    mgr._last_state = state
    mgr._evaluate_requirements()

    result = mgr.requirement_results[0]
    assert result.passed is False
    # 1 failure out of 3 determinate checks, not 1/5
    assert "1/3 live checks" in result.message


def test_last_passed_accepts_function_handle() -> None:
    """last_passed resolves a registered function object to its name, matching what passing the name directly would return."""
    mgr = RuntimeManager()
    mgr._mojo_model = MagicMock()

    @mgr.requirement(every=1)
    def upright(
        model: MojoModel, state: MjState, df: MojoDataFrame | None
    ) -> tuple[bool, str]:
        return bool(state.data.time > 0.05), "ok"

    state = MagicMock()
    state.data.time = 0.1
    mgr.requirements.step(state, signal_manager=None, mojo_model=mgr._mojo_model)

    assert mgr.last_passed(upright, state) is True
    assert mgr.last_passed(upright, state) == mgr.last_passed("upright", state)


def test_last_passed_rejects_unregistered_function() -> None:
    """last_passed raises ValueError for a function that was never registered, rather than silently returning None."""
    mgr = RuntimeManager()

    def never_registered(
        model: MojoModel, state: MjState, df: MojoDataFrame | None
    ) -> tuple[bool, str]:
        return True, "ok"

    with pytest.raises(ValueError, match="never_registered"):
        mgr.last_passed(never_registered, MagicMock())


def test_undetermined_live_result_is_cached_but_otherwise_a_no_op() -> None:
    """A live check returning None is recorded in _live_cache (so a lookup at this sim time is a hit), but never latches a failure or posts telemetry."""
    mgr = RuntimeManager()
    mgr._mojo_model = MagicMock()

    mgr.add_requirement(
        lambda m, s, df: (None, "no verdict yet"), name="pending_goal", every=1
    )

    state = MagicMock()
    state.data.time = 0.1
    sm = MagicMock(spec=SignalManager)
    mgr.requirements.step(state, signal_manager=sm, mojo_model=mgr._mojo_model)

    assert mgr.last_passed("pending_goal", state) is None
    assert mgr.requirements._live_cache["pending_goal", 0.1] is None
    assert mgr.requirements._first_live_failure == {}
    sm.post.assert_not_called()


def test_undetermined_at_end_of_trial_is_a_failure(tmp_path: Path) -> None:
    """A requirement still returning None at end of trial is recorded as failed."""
    parquet_path = tmp_path / "telemetry.parquet"
    pl.DataFrame({"time": [0.0]}).write_parquet(parquet_path)

    sm = MagicMock(spec=SignalManager)
    sm.export_path = parquet_path
    mgr = RuntimeManager(signal_manager=sm)
    mgr._mojo_model = MagicMock()
    mgr._last_state = MagicMock()
    mgr.add_requirement(lambda m, s, df: (None, "never happened"), name="never_decided")

    mgr._evaluate_requirements()

    result = mgr.requirement_results[0]
    assert result.passed is False
    assert "undetermined at end of trial" in result.message


def test_terminate_on_pass_raises_requirement_satisfied() -> None:
    """A live check with terminate_on_pass=True raises RequirementSatisfied when it passes, but not while undetermined."""
    from mujoco_mojo.runtime.requirements_manager import RequirementSatisfied

    mgr = RuntimeManager()
    mgr._mojo_model = MagicMock()

    verdicts = iter([None, True])
    mgr.add_requirement(
        lambda m, s, df: (next(verdicts), "goal check"),
        name="reached_goal",
        every=1,
        terminate_on_pass=True,
    )

    state = MagicMock()
    state.data.time = 0.1
    mgr.requirements.step(
        state, signal_manager=None, mojo_model=mgr._mojo_model
    )  # None: no raise

    state.data.time = 0.2
    with pytest.raises(RequirementSatisfied, match="reached_goal"):
        mgr.requirements.step(state, signal_manager=None, mojo_model=mgr._mojo_model)


def test_terminate_failure_wins_over_pass_on_same_step() -> None:
    """When a failing terminator and a passing one fire on the same step, RequirementTerminated wins."""
    from mujoco_mojo.runtime.requirements_manager import RequirementTerminated

    mgr = RuntimeManager()
    mgr._mojo_model = MagicMock()

    mgr.add_requirement(
        lambda m, s, df: (True, "done"), name="goal", every=1, terminate_on_pass=True
    )
    mgr.add_requirement(
        lambda m, s, df: (False, "fell"),
        name="upright",
        every=1,
        terminate_on_fail=True,
    )

    state = MagicMock()
    state.data.time = 0.1
    with pytest.raises(RequirementTerminated, match="upright"):
        mgr.requirements.step(state, signal_manager=None, mojo_model=mgr._mojo_model)


def test_latch_on_fail_stops_calling_fn_after_first_failure() -> None:
    """latch_on_fail=True stops calling the check function once it fails, at both live and end-of-trial evaluation."""
    calls: list[float] = []

    def flaky(
        model: MojoModel, state: MjState, df: MojoDataFrame | None
    ) -> tuple[bool, str]:
        calls.append(state.data.time)
        return bool(state.data.time < 0.25), "check"

    mgr = RuntimeManager()
    mgr._mojo_model = MagicMock()
    mgr.add_requirement(flaky, name="flaky", every=1, latch_on_fail=True)

    for sim_time in (0.1, 0.2, 0.3, 0.4):
        state = MagicMock()
        state.data.time = sim_time
        mgr.requirements.step(state, signal_manager=None, mojo_model=mgr._mojo_model)

    # fn is called for the pass at 0.1, the pass at 0.2, and the fail at 0.3;
    # it must NOT be called again for 0.4 once latched
    assert calls == [0.1, 0.2, 0.3]
    assert mgr.requirements._latched["flaky"][0] is False
    assert mgr.requirements._latched["flaky"][2] == 0.3


def test_latch_on_fail_defaults_to_true() -> None:
    """latch_on_fail is True by default: a live requirement stops being re-evaluated after its first failure even without passing latch_on_fail explicitly, since this changes nothing about the trial's outcome (a live failure is already sticky) and only saves compute."""
    calls: list[float] = []

    def flaky(
        model: MojoModel, state: MjState, df: MojoDataFrame | None
    ) -> tuple[bool, str]:
        calls.append(state.data.time)
        return bool(state.data.time < 0.25), "check"

    mgr = RuntimeManager()
    mgr._mojo_model = MagicMock()
    mgr.add_requirement(flaky, name="flaky", every=1)  # latch_on_fail not passed

    for sim_time in (0.1, 0.2, 0.3, 0.4):
        state = MagicMock()
        state.data.time = sim_time
        mgr.requirements.step(state, signal_manager=None, mojo_model=mgr._mojo_model)

    assert calls == [0.1, 0.2, 0.3]
    assert mgr.requirements._latched["flaky"][0] is False


def test_latch_on_fail_can_be_disabled_to_keep_observing() -> None:
    """Passing latch_on_fail=False opts back out of the default, so fn keeps being called after a failure."""
    calls: list[float] = []

    def flaky(
        model: MojoModel, state: MjState, df: MojoDataFrame | None
    ) -> tuple[bool, str]:
        calls.append(state.data.time)
        return bool(state.data.time < 0.25), "check"

    mgr = RuntimeManager()
    mgr._mojo_model = MagicMock()
    mgr.add_requirement(flaky, name="flaky", every=1, latch_on_fail=False)

    for sim_time in (0.1, 0.2, 0.3, 0.4):
        state = MagicMock()
        state.data.time = sim_time
        mgr.requirements.step(state, signal_manager=None, mojo_model=mgr._mojo_model)

    assert calls == [0.1, 0.2, 0.3, 0.4]
    assert mgr.requirements._latched == {}


def test_latched_requirement_stops_growing_live_cache() -> None:
    """Once a requirement latches, _live_cache stops gaining new entries on subsequent replay ticks. Nothing reads those entries for a latched requirement, so caching them forever would just leak memory."""
    mgr = RuntimeManager()
    mgr._mojo_model = MagicMock()
    mgr.add_requirement(lambda m, s, df: (False, "fell"), name="flaky", every=1)

    for sim_time in (0.1, 0.2, 0.3, 0.4, 0.5):
        state = MagicMock()
        state.data.time = sim_time
        mgr.requirements.step(state, signal_manager=None, mojo_model=mgr._mojo_model)

    # latches on the very first evaluation (t=0.1); no cache entries for the
    # 4 replay ticks that follow
    assert len(mgr.requirements._live_cache) == 1
    assert mgr.requirements._live_cache["flaky", 0.1] is False


def test_last_passed_reflects_latched_verdict_at_any_later_time() -> None:
    """last_passed() returns the latched verdict for any sim time after the latch point, not just the exact tick it happened at (since _live_cache is no longer written to after latching)."""
    mgr = RuntimeManager()
    mgr._mojo_model = MagicMock()
    mgr.add_requirement(lambda m, s, df: (False, "fell"), name="flaky", every=1)

    state = MagicMock()
    state.data.time = 0.1
    mgr.requirements.step(state, signal_manager=None, mojo_model=mgr._mojo_model)
    assert mgr.last_passed("flaky", state) is False

    # query at a time that was never an eval tick and never cached
    later_state = MagicMock()
    later_state.data.time = 12.345
    assert mgr.last_passed("flaky", later_state) is False


def test_telemetry_keeps_posting_on_replay_ticks_after_latch() -> None:
    """The telemetry signal stays continuous after latching: signal_manager.post() keeps firing with the frozen value on every step, not just the step the latch happened on."""
    mgr = RuntimeManager()
    mgr._mojo_model = MagicMock()
    mgr.add_requirement(lambda m, s, df: (False, "fell"), name="flaky", every=1)

    sm = MagicMock(spec=SignalManager)
    for sim_time in (0.1, 0.2, 0.3):
        state = MagicMock()
        state.data.time = sim_time
        mgr.requirements.step(state, signal_manager=sm, mojo_model=mgr._mojo_model)

    assert sm.post.call_count == 3
    for call in sm.post.call_args_list:
        assert call.kwargs["value"] == 0.0


def test_requirement_name_that_cannot_be_a_column_fails_when_added() -> None:
    """The requirement's telemetry `Column` is built at `add_requirement`, so a name containing '/' or ':' raises there instead of partway through a run."""
    mgr = RuntimeManager()
    with pytest.raises(ValueError, match="subgroup"):
        mgr.add_requirement(lambda m, s, df: (True, "ok"), name="a/b", every=1)
    assert not mgr.requirements._requirements.root


def test_requirement_posts_to_its_result_column() -> None:
    """The live result is posted to `Requirements/<name>:result`."""
    mgr = RuntimeManager()
    mgr._mojo_model = MagicMock()
    mgr.add_requirement(lambda m, s, df: (True, "ok"), name="ok_req", every=1)

    state = MagicMock()
    state.data.time = 0.1
    sm = MagicMock(spec=SignalManager)
    mgr.requirements.step(state, signal_manager=sm, mojo_model=mgr._mojo_model)

    (call,) = sm.post.call_args_list
    assert call.kwargs["value"] == 1.0
    assert str(call.kwargs["column"]) == "Requirements/ok_req:result"
    assert call.kwargs["column"].metadata.transform_type == TransformType.SCALAR
    # the posted 1.0 / 0.0 are labeled so the Dojo shows PASS / FAIL
    assert call.kwargs["column"].metadata.enumeration_map == {"FAIL": 0, "PASS": 1}


def test_latch_logs_once_not_on_every_replay(caplog: pytest.LogCaptureFixture) -> None:
    """The 'latched' debug log fires exactly once, when the latch is first set, not again on every subsequent replayed evaluation tick."""
    import logging

    mgr = RuntimeManager()
    mgr._mojo_model = MagicMock()
    mgr.add_requirement(lambda m, s, df: (False, "fell"), name="flaky", every=1)

    with caplog.at_level(
        logging.DEBUG, logger="mujoco_mojo.runtime.requirements_manager"
    ):
        for sim_time in (0.1, 0.2, 0.3, 0.4, 0.5):
            state = MagicMock()
            state.data.time = sim_time
            mgr.requirements.step(
                state, signal_manager=None, mojo_model=mgr._mojo_model
            )

    latch_logs = [r.message for r in caplog.records if "latched" in r.message]
    assert len(latch_logs) == 1
    assert "t=0.100000" in latch_logs[0]


def test_latch_on_pass_locks_in_success_despite_later_failure() -> None:
    """latch_on_pass=True freezes the verdict at True: later evaluations that would have failed never run at all, so the requirement stays passed for the trial (unlike the default sticky-failure behavior, where any later False would still doom it)."""
    calls: list[float] = []

    def would_fail_after_first_pass(
        model: MojoModel, state: MjState, df: MojoDataFrame | None
    ) -> tuple[bool, str]:
        calls.append(state.data.time)
        # passes on the very first evaluation; would fail every time after
        # that if it were ever called again
        return bool(state.data.time == 0.1), "check"

    mgr = RuntimeManager()
    mgr._mojo_model = MagicMock()
    mgr.add_requirement(
        would_fail_after_first_pass, name="latching_goal", every=1, latch_on_pass=True
    )

    for sim_time in (0.1, 0.2, 0.3, 0.4):
        state = MagicMock()
        state.data.time = sim_time
        mgr.requirements.step(state, signal_manager=None, mojo_model=mgr._mojo_model)

    # fn stops being called the moment it passes at t=0.1; the false verdicts
    # it would have returned afterward are never observed
    assert calls == [0.1]
    assert mgr.requirements._first_live_failure == {}
    assert mgr.last_passed("latching_goal", state) is True


def test_latched_verdict_reported_at_end_of_trial_without_calling_fn(
    tmp_path: Path,
) -> None:
    """A latched requirement's end-of-trial result reuses the locked-in verdict and message; fn is never called for the final evaluation."""
    parquet_path = tmp_path / "telemetry.parquet"
    pl.DataFrame({"time": [0.0]}).write_parquet(parquet_path)

    sm = MagicMock(spec=SignalManager)
    sm.export_path = parquet_path
    mgr = RuntimeManager(signal_manager=sm)
    mgr._mojo_model = MagicMock()

    call_count = 0

    def once_only(
        model: MojoModel, state: MjState, df: MojoDataFrame | None
    ) -> tuple[bool, str]:
        nonlocal call_count
        call_count += 1
        if df is not None:
            raise AssertionError("fn must not be called again once latched")
        return True, "reached at this step"

    # latch_on_fail=False: this test isolates latch_on_pass specifically, and
    # asserts latch_on_fail stays independently False below
    mgr.add_requirement(
        once_only, name="latched_goal", every=1, latch_on_pass=True, latch_on_fail=False
    )

    state = MagicMock()
    state.data.time = 0.1
    mgr.requirements.step(state, signal_manager=None, mojo_model=mgr._mojo_model)
    assert call_count == 1

    mgr._last_state = state
    mgr._evaluate_requirements()

    assert call_count == 1  # not called again for the end-of-trial evaluation
    result = mgr.requirement_results[0]
    assert result.passed is True
    assert "latched passed at t=0.100000" in result.message
    assert "evaluation skipped" in result.message
    assert result.decided_at == 0.1
    assert result.every == 1
    assert result.latch_on_pass is True
    assert result.latch_on_fail is False


def test_requirement_result_decided_at_reflects_when_the_verdict_was_set(
    tmp_path: Path,
) -> None:
    """decided_at is the first live-failure time for a sticky-failed requirement, and the trial's final sim time for a plain end-of-trial verdict."""
    parquet_path = tmp_path / "telemetry.parquet"
    pl.DataFrame({"time": [0.0]}).write_parquet(parquet_path)

    sm = MagicMock(spec=SignalManager)
    sm.export_path = parquet_path
    mgr = RuntimeManager(signal_manager=sm)
    mgr._mojo_model = MagicMock()

    mgr.add_requirement(
        lambda m, s, df: (False, "fell"),
        name="live_fail",
        every=1,
        terminate_on_fail=False,
        latch_on_fail=False,
    )
    mgr.add_requirement(lambda m, s, df: (True, "always ok"), name="plain_check")

    state = MagicMock()
    state.data.time = 0.3
    mgr.requirements.step(state, signal_manager=None, mojo_model=mgr._mojo_model)

    final_state = MagicMock()
    final_state.data.time = 2.5
    mgr._last_state = final_state
    mgr._evaluate_requirements()

    by_name = {r.name: r for r in mgr.requirement_results}
    assert by_name["live_fail"].decided_at == 0.3
    assert by_name["plain_check"].decided_at == 2.5


def test_registering_latch_without_every_warns(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """latch_on_fail/latch_on_pass without `every` set is a no-op (only one evaluation ever happens) and logs a warning."""
    mgr = RuntimeManager()

    with caplog.at_level("WARNING"):
        mgr.add_requirement(
            lambda m, s, df: (True, "ok"), name="check", latch_on_pass=True
        )

    assert any("latch" in r.message for r in caplog.records)


def test_missing_parquet_does_not_crash(tmp_path: Path) -> None:
    """_evaluate_requirements returns silently if the parquet file does not exist."""
    sm = MagicMock(spec=SignalManager)
    sm.export_path = tmp_path / "nonexistent.parquet"
    mgr = RuntimeManager(signal_manager=sm)
    mgr._mojo_model = MagicMock()
    mgr._last_state = MagicMock()
    mgr.add_requirement(lambda m, s, df: (True, "ok"), name="check")

    mgr._evaluate_requirements()  # must not raise

    assert len(mgr.requirement_results) == 1
    assert mgr.requirement_results[0].passed is True


def test_a_requirements_comment_is_given_or_its_functions_docstring(
    tmp_path: Path,
) -> None:
    """A comment that is given wins over the docstring, and `use_docstring` turns the docstring off."""

    def documented(
        mojo_model: MojoModel, state: MjState, df: MojoDataFrame | None
    ) -> tuple[bool, str]:
        """Stays **upright** the whole run."""
        return True, "ok"

    mgr = RuntimeManager(results_dir=tmp_path)
    mgr._mojo_model = MagicMock()
    mgr._last_state = MagicMock()
    mgr.add_requirement(documented)
    mgr.add_requirement(documented, name="given", comment="Given")
    mgr.add_requirement(documented, name="off", use_docstring=False)
    mgr.add_requirement(lambda m, s, df: (True, "ok"), name="lambda")

    mgr._evaluate_requirements()

    assert {r.name: r.comment for r in mgr.requirement_results} == {
        "documented": "Stays **upright** the whole run.",
        "given": "Given",
        "off": "",
        "lambda": "",
    }


def test_a_run_with_no_signals_still_evaluates_and_saves_its_results(
    tmp_path: Path,
) -> None:
    """With no signal manager the functions get no telemetry, and the files go to `results_dir`."""
    seen: list[object] = []
    mgr = RuntimeManager(results_dir=tmp_path)
    mgr._mojo_model = MagicMock()
    mgr._last_state = MagicMock()
    mgr.add_requirement(lambda m, s, df: (seen.append(df) is None, "ok"), name="check")
    mgr.add_metric(lambda m, s, df: 2.0, name="goals", upper=3.0)

    mgr._evaluate_requirements()

    assert seen == [None]
    assert {r.name: r.passed for r in mgr.requirement_results} == {
        "check": True,
        "goals": True,
    }
    assert mgr.metric_results[0].value == pytest.approx(2.0)
    assert (tmp_path / REQUIREMENTS_FNAME).exists()
    assert (tmp_path / METRICS_FNAME).exists()


def test_a_run_with_no_signals_and_no_folder_keeps_its_results_in_memory(
    tmp_path: Path,
) -> None:
    mgr = RuntimeManager()
    mgr._mojo_model = MagicMock()
    mgr._last_state = MagicMock()
    mgr.add_metric(lambda m, s, df: 2.0, name="goals")

    mgr._evaluate_requirements()

    assert mgr.metric_results[0].value == pytest.approx(2.0)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    ("needs_telemetry", "with_requirement", "captured"),
    [(False, False, False), (True, False, True), (False, True, True)],
)
def test_telemetry_is_captured_while_not_recording_only_when_something_reads_it(
    mj_setup: MjSetup,
    tmp_path: Path,
    needs_telemetry: bool,
    with_requirement: bool,
    captured: bool,
) -> None:
    """End-of-trial requirements and an objective read the run's telemetry, so Reloaded with `record` off still captures it for them."""
    model, data = mj_setup
    sm = SignalManager(export_path=tmp_path / "telemetry.parquet")
    mgr = RuntimeManager(
        signal_manager=sm, _skip_recording=True, _needs_telemetry=needs_telemetry
    )
    if with_requirement:
        mgr.add_requirement(lambda m, s, df: (True, ""), name="check")

    with mgr:
        for _ in range(3):
            mgr.step(MjState(model, data))

    assert sm.export_path.exists() is captured
    assert mgr.recording is False


def test_states_say_where_each_requirement_stands_partway_through_a_run() -> None:
    mgr = RuntimeManager()
    mgr._mojo_model = MagicMock()
    verdicts = iter([None, True, False])
    mgr.add_requirement(
        lambda m, s, df: (next(verdicts), "checked"),
        name="flaky",
        every=1,
        latch_on_fail=False,
    )
    mgr.add_requirement(
        lambda m, s, df: (True, "locked"), name="locks", every=1, latch_on_pass=True
    )
    mgr.add_requirement(lambda m, s, df: (True, "late"), name="at_end")
    mgr.add_requirement(lambda m, s, df: (True, "rare"), name="rare", every=10)

    state = MagicMock()
    for sim_time in (0.1, 0.2, 0.3):
        state.data.time = sim_time
        mgr.requirements.step(state, signal_manager=None, mojo_model=mgr._mojo_model)

    states = {s.name: s for s in mgr.requirements.states()}
    assert list(states) == ["flaky", "locks", "at_end", "rare"]
    flaky = states["flaky"]
    assert (flaky.verdict, flaky.message, flaky.checked_at) == (False, "checked", 0.3)
    assert (flaky.failed_at, flaky.latched) == (0.3, False)
    locks = states["locks"]
    assert (locks.verdict, locks.latched, locks.checked_at) == (True, True, 0.1)
    assert (states["at_end"].every, states["at_end"].checked_at) == (None, None)
    assert (states["rare"].every, states["rare"].checked_at) == (10, None)
