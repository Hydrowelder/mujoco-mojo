# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

import threading
import time
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest
from numpydantic import NDArray
from reloaded_fakes import (
    EventLog,
    FakeBackend,
    FakeSession,
    SteppingRuntime,
    wait_idle,
)
from rich.text import Text

import mujoco_mojo.runtime as rt
from mujoco_mojo.stochas import NamedValue, NamedValueDict, ValueName
from mujoco_mojo.utils.log import TerminalFilter
from mujoco_mojo.utils.statusing import MetricResult, RequirementResult
import mujoco_mojo.utils.layers.reloaded.watcher as watcher_module
from mujoco_mojo.utils.layers.reloaded.backends.base import ConnectionInfo
from mujoco_mojo.utils.layers.reloaded.controller import (
    COMMAND_SUGGESTIONS,
    LogEvent,
    ArgumentView,
    FunctionView,
    RequirementView,
    ExitEvent,
    HelpEvent,
    Outcome,
    Pane,
    ReloadedController,
    RunState,
    ShowPaneEvent,
    StatusEvent,
    connection_lines,
    control_states,
    function_role,
    key_options,
    speed_label,
)


@pytest.fixture
def session() -> FakeSession:
    return FakeSession(seed=1)


@pytest.fixture
def backend() -> FakeBackend:
    return FakeBackend()


@pytest.fixture
def log() -> EventLog:
    return EventLog()


@pytest.fixture
def controller(
    session: FakeSession, backend: FakeBackend, log: EventLog, tmp_path: Path
) -> Iterator[ReloadedController]:
    controller = ReloadedController(session, backend, watch_path=tmp_path, sink=log)
    controller.start()
    yield controller
    controller.shutdown()


def test_nothing_about_a_browser_is_said_for_a_native_viewer(
    controller: ReloadedController, log: EventLog
) -> None:
    assert len(log.messages()) == 1
    assert "is live" in log.messages()[0]


def test_how_to_connect_is_said_right_after_the_start_message_and_the_help_hint(
    session: FakeSession, tmp_path: Path
) -> None:
    info = ConnectionInfo(
        url="http://localhost:8082/",
        tunnel_command="ssh -L 8082:localhost:8082 me@box",
        warning="Nobody checks who connects.",
    )
    log = EventLog()
    controller = ReloadedController(
        session, FakeBackend(info), watch_path=tmp_path, sink=log
    )

    controller.start()
    controller.shutdown()

    first, *rest = log.messages()
    assert "is live" in first and "help" in first
    assert len(rest) == 3
    assert "http://localhost:8082/" in rest[0]
    assert "ssh -L 8082:localhost:8082 me@box" in rest[1]
    assert "Nobody checks who connects." in rest[2]


def test_a_viewers_warning_is_logged_for_the_file_alone(
    session: FakeSession, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    info = ConnectionInfo(url="http://localhost:1/", warning="Anyone can connect.")
    controller = ReloadedController(
        session, FakeBackend(info), watch_path=tmp_path, sink=EventLog()
    )

    controller.start()
    controller.shutdown()

    (record,) = [r for r in caplog.records if r.levelname == "WARNING"]
    assert record.getMessage() == "Anyone can connect."
    # the log pane shows the line the controller sends it, and must not get this as well
    assert not TerminalFilter().filter(record)


def test_each_part_of_the_connection_is_left_out_when_there_is_none() -> None:
    assert len(connection_lines(ConnectionInfo(url="http://localhost:1/"))) == 1
    lines = connection_lines(
        ConnectionInfo(url="http://localhost:1/", warning="[not markup]")
    )
    assert len(lines) == 2
    assert "\\[not markup]" in lines[1]


def test_the_controller_tells_a_viewer_whether_a_run_is_held_and_how_fast(
    controller: ReloadedController, stepping: SteppingRuntime
) -> None:
    assert not controller.paused
    assert controller.speed == 1.0

    controller.pause()
    assert controller.paused

    controller.set_speed("0.5")
    assert controller.speed == 0.5

    controller.resume()
    assert not controller.paused


def test_rerun_starts_the_last_command_when_nothing_is_running(
    controller: ReloadedController, session: FakeSession
) -> None:
    controller.submit("gen")
    wait_idle(controller)
    started = len(session.calls)

    controller.rerun()
    wait_idle(controller)

    assert len(session.calls) == started + 1
    assert session.calls[-1] == session.calls[started - 1]


def test_key_command_sets_the_key_every_run_starts_from(
    controller: ReloadedController, session: FakeSession
) -> None:
    """The key keeps its case, though commands are matched in lower case, and stays set from one run to the next."""
    session.key_names = ("rest", "Tossed")
    controller.submit("key Tossed")
    assert session.start_key == "Tossed"
    assert controller.status().key == "Tossed"

    controller.submit("gen")
    wait_idle(controller)
    controller.rerun()
    wait_idle(controller)
    assert session.started_from[-2:] == ["Tossed", "Tossed"]

    controller.submit("key none")
    assert session.start_key is None


def test_key_by_index_becomes_the_name_of_that_key(
    controller: ReloadedController, session: FakeSession
) -> None:
    session.key_names = ("rest", "", "tossed")
    controller.set_key("2")
    assert session.start_key == "tossed"

    controller.set_key("1")
    assert session.start_key == "1"


def test_key_the_last_model_lacks_is_kept_with_a_warning(
    controller: ReloadedController, session: FakeSession, log: EventLog
) -> None:
    """The generator may be about to add it, so it is set anyway, and the warning lists the keys there are."""
    session.key_names = ("rest", "tossed")
    controller.set_key("flipped")

    assert session.start_key == "flipped"
    assert any("no key flipped" in m and "rest, tossed" in m for m in log.messages())


def test_key_is_refused_during_a_run(
    controller: ReloadedController,
    session: FakeSession,
    stepping: SteppingRuntime,
    log: EventLog,
) -> None:
    controller.set_key("tossed")

    assert session.start_key is None


def _overrides_file(path: Path) -> Path:
    named = NamedValueDict[NDArray]()
    named.update(
        NamedValue[NDArray](name=ValueName("gain"), stored_value=np.array([2.0]))
    )
    path.write_text(named.model_dump_json())
    return path


def test_overrides_command_swaps_the_file_the_next_run_reads(
    controller: ReloadedController,
    session: FakeSession,
    tmp_path: Path,
    log: EventLog,
) -> None:
    first = _overrides_file(tmp_path / "first.json")
    controller.submit(f"overrides {first}")
    assert session.overrides_path == first.resolve()
    assert any("holds 1 values" in m for m in log.messages())

    second = _overrides_file(tmp_path / "second.json")
    controller.set_overrides(str(second))
    assert session.overrides_path == second.resolve()

    controller.submit("overrides none")
    assert session.overrides_path is None


def test_overrides_that_cannot_be_read_leave_the_file_as_it_was(
    controller: ReloadedController,
    session: FakeSession,
    tmp_path: Path,
    log: EventLog,
) -> None:
    good = _overrides_file(tmp_path / "good.json")
    controller.set_overrides(str(good))
    bad = tmp_path / "bad.json"
    bad.write_text("[1, 2]")

    controller.set_overrides(str(bad))
    controller.set_overrides(str(tmp_path / "missing.json"))

    assert session.overrides_path == good.resolve()
    assert sum("could not be read as named values" in m for m in log.messages()) == 2


def test_overrides_are_refused_during_a_run(
    controller: ReloadedController,
    session: FakeSession,
    stepping: SteppingRuntime,
    tmp_path: Path,
) -> None:
    controller.set_overrides(str(_overrides_file(tmp_path / "late.json")))

    assert session.overrides_path is None


def test_explain_overrides_says_what_it_would_do(
    controller: ReloadedController,
) -> None:
    assert "none" in controller.describe("overrides")
    assert controller.describe("overrides none") == "Uses no overrides file."
    assert "a.json" in controller.describe("overrides a.json")


def test_key_options_offer_the_initial_key_then_every_key(
    controller: ReloadedController, session: FakeSession
) -> None:
    session.key_names = ("rest", "", "tossed")
    session.initial_key = "tossed"
    assert key_options(controller.status()) == [
        ("initial (2: tossed)", "none"),
        ("0: rest", "rest"),
        ("1: (no name)", "1"),
        ("2: tossed", "tossed"),
    ]

    session.initial_key = None
    session.start_key = "flipped"
    assert key_options(controller.status())[0] == ("default", "none")
    assert key_options(controller.status())[-1] == (
        "flipped (not in the model)",
        "flipped",
    )


def test_explain_key_names_the_key_it_would_set(
    controller: ReloadedController, session: FakeSession
) -> None:
    session.key_names = ("rest", "tossed")
    assert controller.describe("key 1") == "Starts runs from key tossed."
    assert controller.describe("key none") == "Starts runs from the initial key."


def test_rerun_leaves_a_run_in_progress_alone_and_says_how_to_end_it(
    controller: ReloadedController,
    session: FakeSession,
    stepping: SteppingRuntime,
    log: EventLog,
) -> None:
    started = len(session.calls)

    controller.rerun()

    assert len(session.calls) == started
    assert any("stop" in message for message in log.messages())


def test_a_watcher_that_fails_is_switched_off_and_the_log_says_why(
    controller: ReloadedController,
    session: FakeSession,
    log: EventLog,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def failing_watch(
        *args: object, **kwargs: object
    ) -> Iterator[set[tuple[int, str]]]:
        raise OSError("OS file watch limit reached (kind: MaxFilesWatch)")

    monkeypatch.setattr(watcher_module, "watch", failing_watch)

    controller.submit("watch")

    assert log.wait_for(
        lambda _: any("File watching stopped" in m for m in log.messages())
    )
    assert not session.watch
    assert not controller.status().watch
    assert any("limit on watched files" in m for m in log.messages())
    assert any("watch" in m and "try again" in m for m in log.messages())


def test_help_lists_run_only_with_a_runtime_and_no_bare_number_ever(
    controller: ReloadedController, session: FakeSession
) -> None:
    """Running makes no sense without a runtime function, so help leaves it out."""
    names = [name for name, _ in controller.help_entries()]
    assert "run / r / runtime [X]" in names
    assert "<float>" not in names

    session.runtime = None
    names = [name for name, _ in controller.help_entries()]
    assert "run / r / runtime [X]" not in names
    assert "<float>" not in names


def test_seed_command_sets_and_clears_the_seed(
    controller: ReloadedController, session: FakeSession
) -> None:
    controller.submit("seed 7")
    assert session.seed == 7
    assert controller.status().seed == 7

    controller.submit("seed none")
    assert session.seed is None


def test_blank_seed_clears_it_so_a_field_can_submit_nothing(
    controller: ReloadedController, session: FakeSession
) -> None:
    controller.set_seed("")

    assert session.seed is None


def test_set_speed_changes_the_speed_without_running(
    controller: ReloadedController, session: FakeSession
) -> None:
    controller.set_speed("0.25")

    assert session.playback_speed == 0.25
    assert controller.status().playback_speed == 0.25
    assert session.calls == []


@pytest.mark.parametrize("text", ["fast", "-1", "nan", "-inf", ""])
def test_set_speed_rejects_what_is_not_a_speed(
    controller: ReloadedController,
    session: FakeSession,
    log: EventLog,
    text: str,
) -> None:
    controller.set_speed(text)

    assert session.playback_speed == 1.0
    assert any("Invalid speed" in m for m in log.messages())


def test_zero_speed_is_allowed_and_means_unpaced(
    controller: ReloadedController, session: FakeSession
) -> None:
    controller.set_speed("0")

    assert session.playback_speed == 0.0


@pytest.mark.parametrize("text", ["speed -2", "run -2", "speed fast", "run fast"])
def test_a_bad_speed_is_reported_as_invalid_and_runs_nothing(
    controller: ReloadedController, session: FakeSession, log: EventLog, text: str
) -> None:
    controller.submit(text)

    assert session.calls == []
    assert session.playback_speed == 1.0
    assert any("Invalid speed" in m for m in log.messages())


@pytest.mark.parametrize("text", ["0.5", "2", "1.0", "-2"])
def test_a_bare_number_is_not_a_command(
    controller: ReloadedController, session: FakeSession, log: EventLog, text: str
) -> None:
    controller.submit(text)

    assert session.calls == []
    assert session.playback_speed == 1.0
    assert any("Unknown command" in m for m in log.messages())


def test_settings_cannot_change_while_a_run_is_in_progress(
    controller: ReloadedController, session: FakeSession, log: EventLog
) -> None:
    release = threading.Event()
    session.generation_behavior = lambda s: release.wait(5)
    controller.submit("gen")
    assert session.started.wait(5)

    controller.set_seed("99")
    controller.set_trial("5")
    controller.toggle_record()
    controller.toggle_watch()

    assert (session.seed, session.trial_num) == (1, 0)
    assert not session.record
    assert not session.watch
    assert sum("run is in progress" in m for m in log.messages()) == 4

    release.set()
    wait_idle(controller)


def test_invalid_seed_and_trial_leave_values_alone(
    controller: ReloadedController, session: FakeSession, log: EventLog
) -> None:
    controller.submit("seed abc")
    controller.submit("trial abc")

    assert session.seed == 1
    assert session.trial_num == 0
    assert any("Invalid seed" in m for m in log.messages())
    assert any("Invalid trial" in m for m in log.messages())


def test_trial_command_sets_the_trial_number(
    controller: ReloadedController, session: FakeSession
) -> None:
    controller.submit("trial 12")
    assert session.trial_num == 12


def test_record_command_toggles_recording(
    controller: ReloadedController, session: FakeSession
) -> None:
    controller.submit("record")
    assert session.record is True
    assert controller.status().record is True

    controller.submit("record")
    assert session.record is False


def test_watch_command_toggles_watching(
    controller: ReloadedController, session: FakeSession
) -> None:
    controller.submit("watch")
    assert session.watch is True
    assert controller.status().watch is True

    controller.submit("w")
    assert session.watch is False


def test_unknown_command_is_reported_and_does_not_run(
    controller: ReloadedController, session: FakeSession, log: EventLog
) -> None:
    controller.submit("frobnicate")

    assert session.calls == []
    assert any("Unknown command" in m for m in log.messages())


def test_unknown_command_text_is_not_read_as_markup(
    controller: ReloadedController, log: EventLog
) -> None:
    """Whatever the user typed is echoed back literally, even if it looks like rich markup."""
    controller.submit("[/bold]")

    assert any("Unknown command" in m and r"\[/bold]" in m for m in log.messages())


@pytest.mark.parametrize("word", ["run", "r", "runtime", "RUN"])
def test_run_with_a_speed_sets_it_and_runs_the_runtime(
    controller: ReloadedController,
    session: FakeSession,
    backend: FakeBackend,
    word: str,
) -> None:
    controller.submit(f"{word} 0.5")
    wait_idle(controller)

    assert session.playback_speed == 0.5
    assert session.calls == [True]
    assert controller.status().last_command == "run"
    # shown once when generated and once more after the run
    assert len(backend.reloads) == 2


def test_enter_runs_again_at_the_speed_the_last_run_was_given(
    controller: ReloadedController, session: FakeSession
) -> None:
    seen: list[float] = []
    session.behavior = lambda s: seen.append(s.playback_speed)

    controller.submit("run 0.25")
    wait_idle(controller)
    controller.submit("")
    wait_idle(controller)

    assert seen == [0.25, 0.25]


def test_run_without_a_runtime_still_sets_the_speed_and_only_generates(
    controller: ReloadedController, session: FakeSession, log: EventLog
) -> None:
    session.runtime = None

    controller.submit("run 3")
    wait_idle(controller)

    assert session.playback_speed == 3.0
    assert any("No runtime was given" in m for m in log.messages())


def test_gen_generates_without_the_runtime(
    controller: ReloadedController, session: FakeSession
) -> None:
    controller.submit("gen")
    wait_idle(controller)

    assert session.calls == [False]
    assert controller.status().last_command == "gen"


@pytest.mark.parametrize("word", ["gen", "g", "generate", "G", " Generate "])
def test_every_word_for_generate_generates_without_the_runtime(
    controller: ReloadedController, session: FakeSession, word: str
) -> None:
    controller.submit(word)
    wait_idle(controller)

    assert session.calls == [False]
    assert controller.status().last_command == "gen"


@pytest.mark.parametrize("word", ["run", "r", "R"])
def test_every_word_for_run_runs_the_runtime(
    controller: ReloadedController, session: FakeSession, word: str
) -> None:
    controller.submit(word)
    wait_idle(controller)

    assert session.calls == [True]
    assert controller.status().last_command == "run"


@pytest.mark.parametrize(
    ("word", "command"),
    [
        ("w", "watch"),
        ("rec", "record"),
        ("h", "help"),
        ("?", "help"),
    ],
)
def test_the_short_words_do_what_the_long_ones_do(
    controller: ReloadedController, log: EventLog, word: str, command: str
) -> None:
    assert controller.describe(word) == controller.describe(command)

    controller.submit(word)

    if command == "watch":
        assert controller.status().watch
    elif command == "record":
        assert controller.status().record
    else:
        assert any(isinstance(event, HelpEvent) for event in log.events)


@pytest.mark.parametrize("word", ["stop", "halt", "abort", "ABORT"])
def test_every_word_for_stop_interrupts_a_run_in_progress(
    controller: ReloadedController, session: FakeSession, word: str
) -> None:
    def wait_for_stop(s: FakeSession) -> None:
        assert s.stop_event.wait(5)
        raise rt.SimulationStopped

    session.behavior = wait_for_stop
    controller.submit("run")
    assert session.started.wait(5)
    assert controller.describe(word) == "Aborts the current run."

    controller.submit(word)
    wait_idle(controller)

    assert controller.status().last_outcome is Outcome.STOPPED


def test_an_alias_can_be_explained_like_the_command(
    controller: ReloadedController,
) -> None:
    assert controller.describe("g") == "Generates the model only."
    assert controller.describe("explain g") == "Prints what that would do."
    assert controller.describe("explain generate") == "Prints what that would do."


def test_long_forms_are_offered_as_completions_after_the_short_ones() -> None:
    assert COMMAND_SUGGESTIONS.index("gen") < COMMAND_SUGGESTIONS.index("generate")
    assert "quit" in COMMAND_SUGGESTIONS


def test_run_generates_and_runs_the_runtime_at_the_current_speed(
    controller: ReloadedController, session: FakeSession
) -> None:
    seen: list[float] = []
    session.behavior = lambda s: seen.append(s.playback_speed)
    controller.set_speed("0.5")

    controller.submit("run")
    wait_idle(controller)

    assert session.calls == [True]
    assert seen == [0.5]
    assert controller.status().last_command == "run"


def test_run_without_a_runtime_says_so_and_only_generates(
    session: FakeSession, backend: FakeBackend, log: EventLog, tmp_path: Path
) -> None:
    session.runtime = None
    controller = ReloadedController(session, backend, watch_path=tmp_path, sink=log)
    controller.start()

    assert not controller.has_runtime
    assert controller.status().last_command == "gen"

    controller.submit("run")
    wait_idle(controller)

    assert any("nothing to run" in m for m in log.messages())
    controller.shutdown()


def test_the_first_enter_runs_the_runtime_when_there_is_one(
    controller: ReloadedController, session: FakeSession
) -> None:
    assert controller.has_runtime
    assert controller.status().last_command == "run"

    controller.submit("")
    wait_idle(controller)

    assert session.calls == [True]


def test_gen_does_not_run_the_runtime(
    controller: ReloadedController, session: FakeSession
) -> None:
    ran: list[str] = []
    session.behavior = lambda s: ran.append("runtime")

    controller.submit("gen")
    wait_idle(controller)
    assert ran == []

    controller.submit("run 1.0")
    wait_idle(controller)
    assert ran == ["runtime"]


def test_repeating_gen_never_runs_the_runtime(
    controller: ReloadedController, session: FakeSession
) -> None:
    """ENTER, a file change, and the reload key all repeat the last command, so none of them may start the runtime once the last command was gen."""
    ran: list[str] = []
    session.behavior = lambda s: ran.append("runtime")
    controller.submit("gen")
    wait_idle(controller)

    controller.submit("")
    wait_idle(controller)
    controller.on_file_change(1)
    wait_idle(controller)

    assert session.calls == [False, False, False]
    assert ran == []


def test_run_after_gen_runs_the_runtime_and_gen_goes_back_to_skipping_it(
    controller: ReloadedController, session: FakeSession
) -> None:
    ran: list[str] = []
    session.behavior = lambda s: ran.append("runtime")

    controller.submit("gen")
    wait_idle(controller)
    controller.submit("run 2")
    wait_idle(controller)
    controller.submit("")
    wait_idle(controller)
    assert ran == ["runtime", "runtime"]

    controller.submit("gen")
    wait_idle(controller)
    controller.submit("")
    wait_idle(controller)
    assert ran == ["runtime", "runtime"]


def test_empty_input_repeats_the_last_command(
    controller: ReloadedController, session: FakeSession
) -> None:
    controller.submit("gen")
    wait_idle(controller)
    controller.submit("")
    wait_idle(controller)

    assert session.calls == [False, False]


def test_finished_run_reports_outcome_and_duration(
    controller: ReloadedController,
) -> None:
    controller.submit("gen")
    wait_idle(controller)

    status = controller.status()
    assert status.state is RunState.IDLE
    assert status.last_outcome is Outcome.SUCCESS
    assert status.last_duration is not None


def test_stop_interrupts_a_run_in_progress(
    controller: ReloadedController, session: FakeSession, log: EventLog
) -> None:
    def wait_for_stop(s: FakeSession) -> None:
        assert s.stop_event.wait(5)
        raise rt.SimulationStopped

    session.behavior = wait_for_stop
    controller.submit("run")
    assert session.started.wait(5)
    assert controller.status().state is RunState.RUNNING

    controller.submit("stop")
    assert controller.status().state is RunState.STOPPING
    wait_idle(controller)

    assert controller.status().last_outcome is Outcome.STOPPED
    assert not session.stop_event.is_set()
    assert any("stopped by user" in m for m in log.messages())


def test_other_commands_are_refused_while_a_run_is_in_progress(
    controller: ReloadedController, session: FakeSession, log: EventLog
) -> None:
    release = threading.Event()
    session.generation_behavior = lambda s: release.wait(5)

    controller.submit("gen")
    assert session.started.wait(5)

    controller.submit("seed 99")
    assert session.seed == 1
    assert any("run is in progress" in m for m in log.messages())

    release.set()
    wait_idle(controller)


def test_stop_when_idle_says_nothing_is_running(
    controller: ReloadedController, log: EventLog
) -> None:
    controller.submit("stop")

    assert any("No run is currently in progress" in m for m in log.messages())
    assert controller.status().state is RunState.IDLE


def test_failed_run_is_reported_and_the_controller_stays_usable(
    controller: ReloadedController, session: FakeSession, log: EventLog
) -> None:
    def explode(s: FakeSession) -> None:
        raise ValueError("boom [bold]")

    session.generation_behavior = explode
    controller.submit("gen")
    wait_idle(controller)

    assert controller.status().last_outcome is Outcome.FAILED
    assert controller.status().last_detail == "boom [bold]"
    assert any("Reload Failed" in m and "boom" in m for m in log.messages())

    session.generation_behavior = None
    controller.submit("gen")
    wait_idle(controller)
    assert controller.status().last_outcome is Outcome.SUCCESS
    assert controller.status().last_detail is None


@pytest.mark.parametrize(
    ("exception", "outcome"),
    [
        (rt.RequirementSatisfied("done"), Outcome.SATISFIED),
        (rt.RequirementTerminated("failed"), Outcome.TERMINATED),
    ],
)
def test_requirement_endings_have_their_own_outcome(
    controller: ReloadedController,
    session: FakeSession,
    exception: rt.SimulationStopped,
    outcome: Outcome,
) -> None:
    def end_early(s: FakeSession) -> None:
        raise exception

    session.behavior = end_early
    controller.submit("run")
    wait_idle(controller)

    assert controller.status().last_outcome is outcome
    assert controller.status().last_detail == str(exception)


def test_the_position_is_where_the_last_run_ended_until_a_new_one_starts(
    controller: ReloadedController, session: FakeSession
) -> None:
    def advance(s: FakeSession) -> None:
        s.run_control.wait_while_paused(sim_time=2.5, steps=1250)

    assert controller.position == (0.0, 0)

    session.behavior = advance
    controller.submit("run")
    wait_idle(controller)
    assert controller.position == (2.5, 1250)

    # a generation starts the model over, so nothing has been stepped
    controller.submit("gen")
    wait_idle(controller)
    assert controller.position == (0.0, 0)


def test_the_position_follows_a_run_in_progress(
    controller: ReloadedController, session: FakeSession
) -> None:
    reached = threading.Event()
    release = threading.Event()

    def advance(s: FakeSession) -> None:
        s.run_control.wait_while_paused(sim_time=0.75, steps=300)
        reached.set()
        release.wait(5)

    session.behavior = advance
    controller.submit("run")
    assert reached.wait(5)
    try:
        assert controller.position == (0.75, 300)
    finally:
        release.set()
        wait_idle(controller)


def test_file_change_reloads_with_the_last_command(
    controller: ReloadedController, session: FakeSession
) -> None:
    controller.submit("gen")
    wait_idle(controller)

    controller.on_file_change(2)
    wait_idle(controller)

    assert session.calls == [False, False]


def test_file_change_during_a_run_is_ignored(
    controller: ReloadedController, session: FakeSession, log: EventLog
) -> None:
    release = threading.Event()
    session.generation_behavior = lambda s: release.wait(5)
    controller.submit("gen")
    assert session.started.wait(5)

    controller.on_file_change(1)
    release.set()
    wait_idle(controller)

    assert session.calls == [False]
    assert any("a run is in progress - ignoring" in m for m in log.messages())


def test_session_messages_reach_the_sink_only_while_started(
    session: FakeSession, backend: FakeBackend, log: EventLog, tmp_path: Path
) -> None:
    controller = ReloadedController(session, backend, watch_path=tmp_path, sink=log)
    assert session.output_sink is None

    controller.start()
    assert session.output_sink is not None
    session.output_sink("hello from the session")
    assert "hello from the session" in log.messages()

    controller.shutdown()
    assert session.output_sink is None


def test_exit_and_help_are_events_for_the_ui_to_act_on(
    controller: ReloadedController, log: EventLog
) -> None:
    controller.submit("help")
    controller.submit("quit")

    assert any(isinstance(e, HelpEvent) for e in log.events)
    assert any(isinstance(e, ExitEvent) for e in log.events)


def test_state_changes_are_reported_in_order(
    controller: ReloadedController, log: EventLog
) -> None:
    controller.submit("gen")
    wait_idle(controller)
    assert log.wait_for(
        lambda events: (
            [e.status.state for e in events if isinstance(e, StatusEvent)][-2:]
            == [RunState.RUNNING, RunState.IDLE]
        )
    )


def test_shutdown_stops_a_run_in_progress(
    session: FakeSession, backend: FakeBackend, log: EventLog, tmp_path: Path
) -> None:
    def wait_for_stop(s: FakeSession) -> None:
        assert s.stop_event.wait(5)
        raise rt.SimulationStopped

    session.behavior = wait_for_stop
    controller = ReloadedController(session, backend, watch_path=tmp_path, sink=log)
    controller.start()
    controller.submit("run")
    assert session.started.wait(5)

    controller.shutdown()

    assert controller.status().state is RunState.IDLE


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("gen", "Generates the model only."),
        ("run", "Generates, then runs at 1x."),
        ("run 0.5", "Generates, then runs at 0.5x."),
        ("r 2", "Generates, then runs at 2x."),
        ("runtime 0", "Generates, then steps on Enter."),
        ("run -3", "Speed must be 0 or more."),
        ("run fast", "Speed must be a number."),
        ("0.5", "Not a command. Try help."),
        ("-3", "Not a command. Try help."),
        ("seed 42", "Sets the seed to 42."),
        ("seed none", "Clears the seed."),
        ("seed abc", "Seed must be an integer or none."),
        ("seed", "Sets the seed, e.g. seed 42 or seed none."),
        ("trial 3", "Sets the trial to 3."),
        ("trial x", "Trial must be an integer."),
        ("trial", "Sets the trial number, e.g. trial 3."),
        ("watch", "Turns auto reload on."),
        ("record", "Turns recording on."),
        ("dojo", "Prints the Dojo command."),
        ("stop", "Nothing is running to stop."),
        ("help", "Opens help."),
        ("quit", "Closes Reloaded."),
        ("se", "Press Tab to complete seed."),
        ("bogus", "Not a command. Try help."),
        ("[/bold]", "Not a command. Try help."),
        ("", "Repeats run at 1x."),
    ],
)
def test_describe_says_what_a_command_would_do(
    controller: ReloadedController, text: str, expected: str
) -> None:
    assert controller.describe(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "",
        "gen",
        "run",
        "0.5",
        "seed 12345",
        "seed abc",
        "trial 99",
        "watch",
        "se",
        "x",
        "explain",
        "explain gen",
        "gen?",
    ],
)
def test_describe_is_always_very_short(
    controller: ReloadedController, text: str
) -> None:
    sentence = controller.describe(text)

    assert len(sentence) <= 45
    assert "\n" not in sentence


def test_describe_uses_the_current_settings(
    controller: ReloadedController, session: FakeSession
) -> None:
    controller.set_speed("0.5")
    controller.toggle_record()
    controller.toggle_watch()

    assert controller.describe("run") == "Generates, then runs at 0.5x."
    assert controller.describe("") == "Repeats run at 0.5x."
    assert controller.describe("record") == "Turns recording off."
    assert controller.describe("watch") == "Turns auto reload off."


def test_describe_a_repeat_follows_the_last_command(
    controller: ReloadedController,
) -> None:
    controller.submit("gen")
    wait_idle(controller)

    assert controller.describe("") == "Repeats gen: generates only."


def test_describe_without_a_runtime_says_it_only_generates(
    controller: ReloadedController, session: FakeSession
) -> None:
    session.runtime = None

    assert controller.describe("run") == "No runtime given, so generates only."
    assert controller.describe("") == "Repeats run: generates only."
    assert controller.describe("run 2") == "No runtime given, so generates only."


def test_describe_while_a_run_is_in_progress(
    controller: ReloadedController, session: FakeSession
) -> None:
    release = threading.Event()
    session.generation_behavior = lambda s: release.wait(5)
    controller.submit("gen")
    assert session.started.wait(5)

    assert controller.describe("gen") == "A run is in progress. Try pause or stop."
    assert controller.describe("stop") == "Aborts the current run."

    release.set()
    wait_idle(controller)


def test_describe_has_no_side_effects(
    controller: ReloadedController, session: FakeSession, log: EventLog
) -> None:
    before = (
        session.seed,
        session.trial_num,
        session.playback_speed,
        session.record,
        session.watch,
    )
    events_before = len(log.events)

    for text in ("gen", "run", "seed 9", "trial 2", "5", "watch", "record", "quit", ""):
        controller.describe(text)

    assert (
        session.seed,
        session.trial_num,
        session.playback_speed,
        session.record,
        session.watch,
    ) == before
    assert session.calls == []
    assert len(log.events) == events_before


@pytest.mark.parametrize(
    "typed",
    ["explain seed 42", "EXPLAIN seed 42", "explain seed 42?"],
)
def test_explain_prints_the_sentence_and_changes_nothing(
    controller: ReloadedController,
    session: FakeSession,
    log: EventLog,
    typed: str,
) -> None:
    controller.submit(typed)

    assert any("seed 42" in m and "Sets the seed to 42." in m for m in log.messages())
    assert "sensai <question>" in log.messages()[-1]
    assert session.seed == 1
    assert session.calls == []
    assert controller.status().state is RunState.IDLE


def test_a_question_mark_after_a_command_does_not_explain_it(
    controller: ReloadedController, session: FakeSession, log: EventLog
) -> None:
    """A question for SensAI ends in `?`, so a trailing `?` is not a way to ask for an explanation."""
    controller.submit("gen?")

    assert session.calls == []
    assert controller.describe("seed 42?") == "Seed must be an integer or none."
    assert any("Unknown command" in m for m in log.messages())
    assert not any("Generates the model only." in m for m in log.messages())


@pytest.mark.parametrize(
    ("typed", "sentence"),
    [
        ("explain seed", "Sets the seed, e.g. seed 42 or seed none."),
        ("explain trial", "Sets the trial number, e.g. trial 3."),
    ],
)
def test_explaining_a_command_that_takes_a_number_does_not_need_the_number(
    controller: ReloadedController,
    session: FakeSession,
    log: EventLog,
    typed: str,
    sentence: str,
) -> None:
    controller.submit(typed)

    assert any(sentence in m for m in log.messages())
    assert session.seed == 1
    assert session.trial_num == 0


def test_a_bare_explain_says_what_enter_does(
    controller: ReloadedController, log: EventLog
) -> None:
    controller.submit("explain")

    assert any("Enter" in m and "Repeats run at 1x." in m for m in log.messages())


def test_a_lone_question_mark_opens_help(
    controller: ReloadedController, log: EventLog
) -> None:
    controller.submit("?")

    assert any(isinstance(e, HelpEvent) for e in log.events)
    assert not any("Opens help." in m for m in log.messages())


def test_explaining_something_that_is_not_a_command_says_so(
    controller: ReloadedController, log: EventLog
) -> None:
    controller.submit("explain bogus")

    assert any("Not a command. Try help." in m for m in log.messages())


def test_explain_still_works_while_a_run_is_in_progress(
    controller: ReloadedController, session: FakeSession, log: EventLog
) -> None:
    release = threading.Event()
    session.generation_behavior = lambda s: release.wait(5)
    controller.submit("gen")
    assert session.started.wait(5)

    controller.submit("explain seed 42")

    assert any("A run is in progress. Try pause or stop." in m for m in log.messages())
    assert session.seed == 1

    release.set()
    wait_idle(controller)


def test_the_hint_for_an_explain_is_what_enter_will_do(
    controller: ReloadedController, session: FakeSession
) -> None:
    assert controller.describe("explain seed 42") == "Prints what that would do."
    assert controller.describe("explain") == "Prints what Enter would do."
    assert controller.describe("?") == "Opens help."
    assert controller.describe("qu") == "Press Tab to complete quit."


def test_explain_is_offered_as_a_completion_and_listed_in_help(
    controller: ReloadedController,
) -> None:
    assert "explain " in COMMAND_SUGGESTIONS
    assert "explain <cmd>" in [name for name, _ in controller.help_entries()]


# --- pause, resume, step, and live speed ---


def settled(runtime: SteppingRuntime) -> int:
    """How many steps the run has taken once it has had time to take any it was going to."""
    time.sleep(0.03)
    return runtime.steps


def wait_for_steps(runtime: SteppingRuntime, count: int) -> None:
    deadline = time.monotonic() + 5
    while runtime.steps < count:
        assert time.monotonic() < deadline, "the run did not take the steps in time"
        time.sleep(0.002)


@pytest.fixture
def stepping(
    controller: ReloadedController, session: FakeSession
) -> Iterator[SteppingRuntime]:
    """A run in progress that takes steps until it is told to stop."""
    runtime = SteppingRuntime()
    session.behavior = runtime
    controller.submit("run")
    assert session.started.wait(5)
    wait_for_steps(runtime, 3)
    yield runtime
    controller.submit("stop")
    wait_idle(controller)


def test_pause_holds_a_run_and_run_lets_it_carry_on(
    controller: ReloadedController, stepping: SteppingRuntime
) -> None:
    controller.submit("pause")

    assert controller.status().state is RunState.PAUSED
    frozen = settled(stepping)
    assert settled(stepping) == frozen

    controller.submit("run")

    assert controller.status().state is RunState.RUNNING
    wait_for_steps(stepping, frozen + 3)


def test_step_advances_a_paused_run_by_that_many_and_keeps_it_paused(
    controller: ReloadedController, stepping: SteppingRuntime
) -> None:
    controller.submit("pause")
    frozen = settled(stepping)

    controller.submit("step 3")
    wait_for_steps(stepping, frozen + 3)
    assert settled(stepping) == frozen + 3

    controller.submit("step")
    wait_for_steps(stepping, frozen + 4)
    assert settled(stepping) == frozen + 4
    assert controller.status().state is RunState.PAUSED


def test_step_on_a_run_that_is_going_pauses_it(
    controller: ReloadedController, stepping: SteppingRuntime
) -> None:
    controller.submit("step")

    assert controller.status().state is RunState.PAUSED
    frozen = settled(stepping)
    assert settled(stepping) == frozen


def test_stop_ends_a_paused_run(
    controller: ReloadedController, stepping: SteppingRuntime, log: EventLog
) -> None:
    controller.submit("pause")
    settled(stepping)

    controller.submit("stop")
    wait_idle(controller)

    assert controller.status().last_outcome is Outcome.STOPPED
    assert any("stopped by user" in m for m in log.messages())


def test_the_next_run_starts_going_even_if_the_last_ended_paused(
    controller: ReloadedController, session: FakeSession
) -> None:
    first = SteppingRuntime()
    session.behavior = first
    controller.submit("run")
    assert session.started.wait(5)
    controller.submit("pause")
    controller.submit("stop")
    wait_idle(controller)

    second = SteppingRuntime()
    session.behavior = second
    session.started.clear()
    controller.submit("run")
    assert session.started.wait(5)

    assert controller.status().state is RunState.RUNNING
    wait_for_steps(second, 3)
    controller.submit("stop")
    wait_idle(controller)


def test_the_pause_key_pauses_a_run_and_resumes_a_paused_one(
    controller: ReloadedController, stepping: SteppingRuntime
) -> None:
    controller.toggle_pause()
    assert controller.status().state is RunState.PAUSED

    controller.toggle_pause()
    assert controller.status().state is RunState.RUNNING


@pytest.mark.parametrize("word", ["run", "r", "runtime", "RUN"])
def test_every_word_for_run_carries_a_paused_run_on(
    controller: ReloadedController, stepping: SteppingRuntime, word: str
) -> None:
    controller.submit("p")
    assert controller.status().state is RunState.PAUSED

    controller.submit(word)

    assert controller.status().state is RunState.RUNNING


def test_run_with_a_speed_carries_a_paused_run_on_at_that_speed(
    controller: ReloadedController, session: FakeSession, stepping: SteppingRuntime
) -> None:
    controller.submit("pause")

    controller.submit("run 2")

    assert controller.status().state is RunState.RUNNING
    assert session.playback_speed == 2.0
    assert session.run_control.take_speed() == 2.0
    assert session.calls == [True]


@pytest.mark.parametrize("word", ["resume", "continue", "c"])
def test_resume_is_not_a_command_because_run_does_that(
    controller: ReloadedController, log: EventLog, word: str
) -> None:
    controller.submit(word)

    assert any("Unknown command" in m for m in log.messages())


def test_speed_can_change_during_a_run_and_the_run_is_told(
    controller: ReloadedController,
    session: FakeSession,
    stepping: SteppingRuntime,
    log: EventLog,
) -> None:
    controller.submit("speed 2")

    assert session.playback_speed == 2.0
    assert session.run_control.take_speed() == 2.0
    assert controller.status().state is RunState.RUNNING
    assert any("Playback speed set to 2x" in m for m in log.messages())

    controller.submit("run 4")

    assert session.playback_speed == 4.0
    assert session.run_control.take_speed() == 4.0
    assert controller.status().state is RunState.RUNNING
    assert session.calls == [True]


def test_a_bare_number_during_a_run_changes_nothing(
    controller: ReloadedController,
    session: FakeSession,
    stepping: SteppingRuntime,
    log: EventLog,
) -> None:
    controller.submit("0.5")

    assert session.playback_speed == 1.0
    assert session.run_control.take_speed() is None
    assert any("Unknown command" in m for m in log.messages())


def test_a_bad_speed_during_a_run_is_refused_and_changes_nothing(
    controller: ReloadedController,
    session: FakeSession,
    stepping: SteppingRuntime,
    log: EventLog,
) -> None:
    controller.submit("speed fast")
    controller.submit("speed -1")

    assert session.playback_speed == 1.0
    assert session.run_control.take_speed() is None
    assert sum("Invalid speed" in m for m in log.messages()) == 2


def test_speed_while_idle_sets_it_for_the_next_run_without_starting_one(
    controller: ReloadedController, session: FakeSession
) -> None:
    controller.submit("speed 3")

    assert session.playback_speed == 3.0
    assert session.run_control.take_speed() is None
    assert session.calls == []
    assert controller.status().state is RunState.IDLE


@pytest.mark.parametrize(
    ("command", "said"),
    [
        ("pause", "Nothing is running to pause."),
        ("step", "Nothing is running to step."),
        ("step 4", "Nothing is running to step."),
    ],
)
def test_the_run_commands_say_so_when_nothing_is_running(
    controller: ReloadedController,
    session: FakeSession,
    log: EventLog,
    command: str,
    said: str,
) -> None:
    controller.submit(command)

    assert any(said in m for m in log.messages())
    assert controller.status().state is RunState.IDLE
    assert session.calls == []


def test_pausing_a_paused_run_and_running_one_that_is_going_say_so(
    controller: ReloadedController, stepping: SteppingRuntime, log: EventLog
) -> None:
    controller.submit("run")
    controller.submit("pause")
    controller.submit("pause")

    messages = log.messages()
    assert any("The run is already going." in m for m in messages)
    assert any("Already paused." in m for m in messages)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("pause", "Nothing is running to pause."),
        ("step", "Nothing is running to step."),
        ("run", "Generates, then runs at 1x."),
        ("run 0.5", "Generates, then runs at 0.5x."),
        ("speed", "Sets the speed, e.g. speed 0.5 for half."),
        ("speed 2", "Sets speed to 2x for the next run."),
        ("speed fast", "Speed must be a number."),
    ],
)
def test_describe_when_idle(
    controller: ReloadedController, text: str, expected: str
) -> None:
    assert controller.describe(text) == expected


def test_help_lists_the_run_controls_only_with_a_runtime(
    controller: ReloadedController, session: FakeSession
) -> None:
    entries = ("pause / p", "step [N]", "speed <X>")
    names = [name for name, _ in controller.help_entries()]
    for entry in entries:
        assert entry in names
    assert not any("resume" in name for name in names)

    session.runtime = None
    names = [name for name, _ in controller.help_entries()]
    for entry in entries:
        assert entry not in names


def test_the_new_commands_are_offered_as_completions() -> None:
    for word in ("pause", "step ", "speed ", "runtime"):
        assert word in COMMAND_SUGGESTIONS
    assert "resume" not in COMMAND_SUGGESTIONS


@pytest.mark.parametrize(
    "text",
    ["gen now", "stop please", "quit now", "help me", "dojo x"],
)
def test_extra_words_after_a_command_that_takes_none_are_not_that_command(
    controller: ReloadedController, text: str
) -> None:
    assert controller.describe(text) == "Not a command. Try help."


# --- run until ---


def wait_for_state(controller: ReloadedController, state: RunState) -> None:
    deadline = time.monotonic() + 5
    while controller.status().state is not state:
        assert time.monotonic() < deadline, f"never became {state.value}"
        time.sleep(0.005)


def test_run_until_step_pauses_the_run_by_itself_and_says_where(
    controller: ReloadedController,
    session: FakeSession,
    log: EventLog,
) -> None:
    runtime = SteppingRuntime()
    session.behavior = runtime

    controller.submit("run until step 10")
    wait_for_state(controller, RunState.PAUSED)

    assert settled(runtime) == 10
    assert any(
        "Paused" in m and "reached step 10" in m and "step 10" in m
        for m in log.messages()
    )

    controller.submit("run")
    wait_for_steps(runtime, 25)
    assert controller.status().state is RunState.RUNNING
    controller.submit("stop")
    wait_idle(controller)


def test_run_until_time_pauses_at_the_first_step_at_or_past_it(
    controller: ReloadedController, session: FakeSession
) -> None:
    runtime = SteppingRuntime(step_time=0.01)
    session.behavior = runtime

    controller.submit("run until time 0.205")
    wait_for_state(controller, RunState.PAUSED)

    assert settled(runtime) == 21
    controller.submit("stop")
    wait_idle(controller)


def test_run_can_set_the_speed_and_the_target_together(
    controller: ReloadedController, session: FakeSession
) -> None:
    runtime = SteppingRuntime()
    session.behavior = runtime

    controller.submit("r 4 until step 6")
    wait_for_state(controller, RunState.PAUSED)

    assert session.playback_speed == 4.0
    assert settled(runtime) == 6
    controller.submit("stop")
    wait_idle(controller)


def test_a_target_on_a_run_that_is_going_pauses_it_later(
    controller: ReloadedController, stepping: SteppingRuntime, session: FakeSession
) -> None:
    ahead = stepping.steps + 40

    controller.submit(f"run until step {ahead}")
    wait_for_state(controller, RunState.PAUSED)

    assert settled(stepping) == ahead
    assert session.calls == [True]


def test_a_target_on_a_paused_run_carries_it_on_to_that_point(
    controller: ReloadedController, stepping: SteppingRuntime
) -> None:
    controller.submit("pause")
    held = settled(stepping)

    controller.submit(f"run until step {held + 15}")

    wait_for_steps(stepping, held + 15)
    wait_for_state(controller, RunState.PAUSED)
    assert settled(stepping) == held + 15


@pytest.mark.parametrize("state", ["running", "paused"])
def test_a_target_already_passed_is_refused_and_changes_nothing(
    controller: ReloadedController,
    stepping: SteppingRuntime,
    session: FakeSession,
    log: EventLog,
    state: str,
) -> None:
    if state == "paused":
        controller.submit("pause")
        settled(stepping)

    controller.submit("run until step 1")

    assert any("Already at or past step 1" in m for m in log.messages())
    assert session.run_control.target is None
    assert controller.status().state is (
        RunState.PAUSED if state == "paused" else RunState.RUNNING
    )


@pytest.mark.parametrize(
    "text",
    [
        "run until",
        "run until time",
        "run until step",
        "run until time x",
        "run until step 1.5",
        "run until step -1",
        "run until time -1",
        "run until foo 3",
        "run until time 3 now",
        "run 2 until",
        "run until time inf",
    ],
)
def test_an_incomplete_or_bad_target_is_reported_and_runs_nothing(
    controller: ReloadedController, session: FakeSession, log: EventLog, text: str
) -> None:
    controller.submit(text)

    assert any("Invalid target" in m for m in log.messages())
    assert session.calls == []
    assert session.playback_speed == 1.0


def test_a_bad_speed_before_a_target_is_reported_as_a_bad_speed(
    controller: ReloadedController, session: FakeSession, log: EventLog
) -> None:
    controller.submit("run fast until step 5")

    assert any("Invalid speed" in m for m in log.messages())
    assert session.calls == []


def test_the_target_belongs_to_one_run(
    controller: ReloadedController, session: FakeSession
) -> None:
    first = SteppingRuntime()
    session.behavior = first
    controller.submit("run until step 5")
    wait_for_state(controller, RunState.PAUSED)
    controller.submit("stop")
    wait_idle(controller)

    second = SteppingRuntime()
    session.behavior = second
    session.started.clear()
    controller.submit("run")
    assert session.started.wait(5)
    wait_for_steps(second, 30)

    assert controller.status().state is RunState.RUNNING
    controller.submit("stop")
    wait_idle(controller)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("run until time 2.5", "Runs at 1x, pauses at time 2.5."),
        ("run 0.5 until step 500", "Runs at 0.5x, pauses at step 500."),
        ("r until step 10", "Runs at 1x, pauses at step 10."),
        ("run until", "Use: run until time N or step N."),
        ("run until time x", "Use: run until time N or step N."),
        ("run fast until step 5", "Speed must be a number."),
    ],
)
def test_describe_a_run_with_a_target_when_idle(
    controller: ReloadedController, text: str, expected: str
) -> None:
    assert controller.describe(text) == expected
    assert len(controller.describe(text)) <= 45


def test_describe_a_run_with_no_runtime_ignores_the_target(
    controller: ReloadedController, session: FakeSession
) -> None:
    session.runtime = None

    assert (
        controller.describe("run until step 5")
        == "No runtime given, so generates only."
    )


def test_help_and_completion_know_about_run_until(
    controller: ReloadedController,
) -> None:
    names = [name for name, _ in controller.help_entries()]

    assert "run [X] until time <N>" in names
    assert "run [X] until step <N>" in names
    assert "run until time " in COMMAND_SUGGESTIONS
    assert "run until step " in COMMAND_SUGGESTIONS


# --- manual stepping, inf, and Enter ---


@pytest.mark.parametrize(
    ("speed", "label"),
    [(0.0, "manual"), (1.0, "1x"), (0.5, "0.5x"), (2.0, "2x"), (float("inf"), "inf")],
)
def test_a_speed_is_written_the_way_the_status_bar_shows_it(
    speed: float, label: str
) -> None:
    assert speed_label(speed) == label


@pytest.mark.parametrize("text", ["inf", "INF", "infinity"])
def test_infinite_speed_means_as_fast_as_possible(
    controller: ReloadedController,
    session: FakeSession,
    log: EventLog,
    text: str,
) -> None:
    controller.submit(f"speed {text}")

    assert session.playback_speed == float("inf")
    assert controller.status().playback_speed == float("inf")
    assert any("inf: as fast as possible" in m for m in log.messages())


def test_speed_zero_is_announced_as_stepping_by_hand(
    controller: ReloadedController, session: FakeSession, log: EventLog
) -> None:
    controller.submit("speed 0")

    assert session.playback_speed == 0.0
    assert any("steps only when you press Enter" in m for m in log.messages())
    assert session.calls == []


@pytest.fixture
def manual(
    controller: ReloadedController, session: FakeSession
) -> Iterator[SteppingRuntime]:
    """A run started at speed 0, held before its first step."""
    runtime = SteppingRuntime()
    session.behavior = runtime
    controller.submit("speed 0")
    controller.submit("run")
    assert session.started.wait(5)
    wait_for_state(controller, RunState.PAUSED)
    yield runtime
    controller.submit("stop")
    wait_idle(controller)


def test_a_run_at_speed_zero_waits_for_enter_at_every_step(
    controller: ReloadedController, manual: SteppingRuntime, log: EventLog
) -> None:
    assert settled(manual) == 0
    assert any("steps only when you press Enter" in m for m in log.messages())

    for expected in (1, 2, 3):
        controller.submit("")
        wait_for_steps(manual, expected)
        assert settled(manual) == expected
        assert controller.status().state is RunState.PAUSED


def test_step_with_a_count_works_in_manual_mode_too(
    controller: ReloadedController, manual: SteppingRuntime
) -> None:
    controller.submit("step 4")

    wait_for_steps(manual, 4)
    assert settled(manual) == 4


def test_run_alone_does_not_let_a_manual_run_go_and_says_why(
    controller: ReloadedController, manual: SteppingRuntime, log: EventLog
) -> None:
    before = sum("steps only when you press Enter" in m for m in log.messages())

    controller.submit("run")

    assert controller.status().state is RunState.PAUSED
    assert settled(manual) == 0
    after = sum("steps only when you press Enter" in m for m in log.messages())
    assert after == before + 1


def test_run_with_a_speed_lets_a_manual_run_go(
    controller: ReloadedController, manual: SteppingRuntime, session: FakeSession
) -> None:
    controller.submit("run 1")

    assert controller.status().state is RunState.RUNNING
    assert session.playback_speed == 1.0
    wait_for_steps(manual, 5)


def test_changing_the_speed_of_a_manual_run_leaves_it_paused_until_run(
    controller: ReloadedController, manual: SteppingRuntime
) -> None:
    controller.submit("speed 2")

    assert controller.status().state is RunState.PAUSED
    assert settled(manual) == 0

    controller.submit("run")

    assert controller.status().state is RunState.RUNNING
    wait_for_steps(manual, 5)


def test_speed_zero_during_a_run_makes_it_wait_for_enter(
    controller: ReloadedController, stepping: SteppingRuntime
) -> None:
    controller.submit("speed 0")

    wait_for_state(controller, RunState.PAUSED)
    held = settled(stepping)
    assert settled(stepping) == held

    controller.submit("")
    wait_for_steps(stepping, held + 1)
    assert settled(stepping) == held + 1


def test_enter_steps_a_run_that_was_paused_the_usual_way(
    controller: ReloadedController, stepping: SteppingRuntime
) -> None:
    controller.submit("pause")
    held = settled(stepping)

    controller.submit("")

    wait_for_steps(stepping, held + 1)
    assert settled(stepping) == held + 1
    assert controller.status().state is RunState.PAUSED


def test_enter_while_a_run_is_going_only_reminds_you_what_you_can_do(
    controller: ReloadedController,
    stepping: SteppingRuntime,
    session: FakeSession,
    log: EventLog,
) -> None:
    controller.submit("")

    assert controller.status().state is RunState.RUNNING
    assert any("run is in progress" in m for m in log.messages())
    assert session.calls == [True]


def test_pausing_tells_you_how_to_end_the_run(
    controller: ReloadedController, stepping: SteppingRuntime, log: EventLog
) -> None:
    controller.submit("pause")

    message = next(m for m in log.messages() if m.startswith("[dim]Paused."))
    assert "stop" in message
    assert "run" in message
    assert "Enter" in message


def test_a_run_that_pauses_at_its_target_tells_you_how_to_end_it(
    controller: ReloadedController, session: FakeSession, log: EventLog
) -> None:
    runtime = SteppingRuntime()
    session.behavior = runtime

    controller.submit("run until step 3")
    wait_for_state(controller, RunState.PAUSED)

    message = next(m for m in log.messages() if "Paused:" in m)
    assert "reached step 3" in message
    assert "stop" in message
    controller.submit("stop")
    wait_idle(controller)


def test_stop_ends_a_run_paused_by_hand_by_target_or_by_manual_stepping(
    controller: ReloadedController, manual: SteppingRuntime
) -> None:
    controller.submit("stop")
    wait_idle(controller)

    assert controller.status().last_outcome is Outcome.STOPPED


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("speed 0", "Steps only on Enter for the next run."),
        ("speed inf", "Sets speed to inf for the next run."),
        ("run 0", "Generates, then steps on Enter."),
        ("run inf", "Generates, then runs at inf."),
        ("run 0 until step 5", "Generates, then steps on Enter."),
    ],
)
def test_describe_the_special_speeds(
    controller: ReloadedController, text: str, expected: str
) -> None:
    assert controller.describe(text) == expected


def test_describe_enter_when_the_last_run_was_manual(
    controller: ReloadedController, session: FakeSession
) -> None:
    session.playback_speed = 0.0

    assert controller.describe("") == "Repeats run: steps on Enter."


def test_describe_enter_and_run_during_manual_stepping(
    controller: ReloadedController, manual: SteppingRuntime
) -> None:
    assert controller.describe("") == "Advances 1 step."
    assert controller.describe("run") == "Speed is 0, so it steps only on Enter."
    assert controller.describe("run 0") == "Steps only on Enter for this run."
    assert controller.describe("run 2") == "Resumes at 2x."


def test_describe_enter_while_going_and_paused(
    controller: ReloadedController, stepping: SteppingRuntime
) -> None:
    assert controller.describe("") == "A run is in progress. Try pause or stop."

    controller.submit("pause")
    settled(stepping)

    assert controller.describe("") == "Advances 1 step."


# --- quit is the only word that closes Reloaded ---


def test_quit_closes_reloaded(controller: ReloadedController, log: EventLog) -> None:
    controller.submit("quit")

    assert any(isinstance(e, ExitEvent) for e in log.events)


@pytest.mark.parametrize("word", ["exit", "q", "EXIT"])
def test_exit_and_q_are_not_commands_so_nothing_is_mistaken_for_ending_a_run(
    controller: ReloadedController, log: EventLog, word: str
) -> None:
    controller.submit(word)

    assert not any(isinstance(e, ExitEvent) for e in log.events)
    assert any("Unknown command" in m for m in log.messages())


def test_help_and_completion_offer_quit_and_never_exit(
    controller: ReloadedController,
) -> None:
    names = [name for name, _ in controller.help_entries()]

    assert "quit" in names
    assert not any("exit" in name for name in names)
    assert "quit" in COMMAND_SUGGESTIONS
    assert "exit" not in COMMAND_SUGGESTIONS


def test_the_help_for_quit_points_at_stop_for_ending_a_run(
    controller: ReloadedController,
) -> None:
    description = dict(controller.help_entries())["quit"]

    assert "stop" in description


def test_describe_while_a_run_is_going(
    controller: ReloadedController, stepping: SteppingRuntime
) -> None:
    for text, expected in [
        ("pause", "Pauses the run."),
        ("run", "The run is already going."),
        ("run 2", "Sets speed to 2x for this run."),
        ("run fast", "Speed must be a number."),
        ("step", "Pauses, then advances 1 step."),
        ("step 5", "Pauses, then advances 5 steps."),
        ("step x", "Step takes a whole number, 1 or more."),
        ("speed", "Sets the speed, e.g. speed 0.5 for half."),
        ("speed 2", "Sets speed to 2x for this run."),
        ("0.5", "Not a command. Try help."),
        ("speed fast", "Speed must be a number."),
        ("speed -1", "Speed must be 0 or more."),
        ("gen", "A run is in progress. Try pause or stop."),
        ("run until step 100000", "Pauses when the run reaches step 100000."),
        ("run 2 until step 100000", "Sets speed to 2x, pauses at step 100000."),
        ("run until step 1", "Already at or past step 1."),
        ("run until step x", "Use: run until time N or step N."),
    ]:
        assert controller.describe(text) == expected, text
        assert len(controller.describe(text)) <= 45, text


def test_describe_while_a_run_is_paused(
    controller: ReloadedController, stepping: SteppingRuntime
) -> None:
    controller.submit("pause")
    settled(stepping)

    for text, expected in [
        ("pause", "Already paused."),
        ("run", "Resumes the run."),
        ("run 2", "Resumes at 2x."),
        ("run fast", "Speed must be a number."),
        ("step", "Advances 1 step."),
        ("step 3", "Advances 3 steps."),
        ("gen", "Paused. Try run, step, or stop."),
        ("run until step 100000", "Resumes, pausing at step 100000."),
        ("run 2 until step 100000", "Resumes at 2x, pauses at step 100000."),
    ]:
        assert controller.describe(text) == expected, text
        assert len(controller.describe(text)) <= 45, text


def test_a_step_count_that_is_not_a_whole_number_is_refused(
    controller: ReloadedController, stepping: SteppingRuntime, log: EventLog
) -> None:
    controller.submit("pause")
    frozen = settled(stepping)

    for arg in ["x", "0", "-2", "1.5"]:
        controller.submit(f"step {arg}")

    refused = [m for m in log.messages() if "Invalid step count" in m]
    assert len(refused) == len(["x", "0", "-2", "1.5"])
    assert settled(stepping) == frozen


def test_steps_may_be_written_either_way(controller: ReloadedController) -> None:
    assert controller.describe("run until steps 4") == controller.describe(
        "run until step 4"
    )


# --- arguments ---


def test_arg_and_kwarg_read_their_values_as_the_command_line_flags_do(
    controller: ReloadedController, session: FakeSession, log: EventLog
) -> None:
    controller.submit("arg 1.5")
    controller.submit("arg 'gen'")
    controller.submit("kwarg Mode = 'Fast'")
    controller.submit("kwarg gains=[1, 2.5]")

    assert session.args == [1.5, "gen"]
    assert session.kwargs == {"Mode": "Fast", "gains": [1, 2.5]}
    assert [(a.key, a.value, a.type_name) for a in controller.status().arguments] == [
        (0, "1.5", "float"),
        (1, "'gen'", "str"),
        ("Mode", "'Fast'", "str"),
        ("gains", "[1, 2.5]", "list[int | float]"),
    ]
    assert controller.status().arguments[3] == ArgumentView.of("gains", [1, 2.5])
    shown = [Text.from_markup(m).plain for m in log.messages()]
    assert "Added args[0] = 1.5 (float)." in shown
    assert "Added gains = [1, 2.5] (list[int | float])." in shown


def test_a_kwarg_given_again_changes_its_value_where_it_is(
    controller: ReloadedController, session: FakeSession, log: EventLog
) -> None:
    session.kwargs = {"a": 1, "b": 2}

    controller.submit("kwarg a=true")

    assert list(session.kwargs.items()) == [("a", True), ("b", 2)]
    assert any("Changed a = True (bool)" in m for m in log.messages())


def test_an_argument_is_edited_in_its_place_and_removed_by_its_key(
    controller: ReloadedController, session: FakeSession
) -> None:
    session.args = ["a", "b", "c"]
    session.kwargs = {"mode": "slow", "gain": 1}

    controller.edit_argument(1, " 2.5 ")
    controller.edit_argument("mode", "'fast'")
    controller.remove_argument(0)
    controller.remove_argument("gain")

    assert session.args == [2.5, "c"]
    assert session.kwargs == {"mode": "fast"}


def test_an_argument_that_is_gone_is_said_to_be_and_nothing_changes(
    controller: ReloadedController, session: FakeSession, log: EventLog
) -> None:
    session.args = ["a"]

    controller.remove_argument(3)
    controller.edit_argument("mode", "1")

    assert (session.args, session.kwargs) == (["a"], {})
    assert sum("There is no argument" in m for m in log.messages()) == 2


def test_a_kwarg_with_no_name_is_refused(
    controller: ReloadedController, session: FakeSession, log: EventLog
) -> None:
    controller.submit("kwarg =3")
    controller.submit("kwarg 3")

    assert session.kwargs == {}
    assert sum("Invalid keyword argument" in m for m in log.messages()) == 2


def test_arguments_cannot_change_while_a_run_is_in_progress(
    controller: ReloadedController, session: FakeSession, log: EventLog
) -> None:
    session.args = ["a"]
    session.kwargs = {"mode": "slow"}
    release = threading.Event()
    session.generation_behavior = lambda s: release.wait(5)
    controller.submit("gen")
    assert session.started.wait(5)

    controller.add_arg("b")
    controller.set_kwarg("gain=2")
    controller.edit_argument(0, "c")
    controller.remove_argument("mode")

    assert (session.args, session.kwargs) == (["a"], {"mode": "slow"})
    assert sum("run is in progress" in m for m in log.messages()) == 4

    release.set()
    wait_idle(controller)


def test_the_args_command_shows_the_arguments_even_during_a_run(
    controller: ReloadedController, session: FakeSession, log: EventLog
) -> None:
    release = threading.Event()
    session.generation_behavior = lambda s: release.wait(5)
    controller.submit("gen")
    assert session.started.wait(5)

    controller.submit("args")

    assert ShowPaneEvent("args") in log.events
    release.set()
    wait_idle(controller)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("arg", "Adds a positional argument, e.g. arg 1.5."),
        ("arg 1.5", "Adds args[1] = 1.5 (float)."),
        ("arg none", "Adds args[1] = 'none' (str)."),
        ("kwarg", "Adds a keyword argument, e.g. kwarg mode='fast'."),
        ("kwarg gains=[1, 2.5]", "Adds gains = [1, 2.5] (list[int | float])."),
        ("kwarg mode=true", "Replaces mode with True (bool)."),
        ("kwarg 3", "Use kwarg name=value."),
        ("args", "Shows the arguments."),
    ],
)
def test_the_hint_says_the_type_an_argument_is_read_as(
    controller: ReloadedController, session: FakeSession, text: str, expected: str
) -> None:
    session.args = ["a"]
    session.kwargs = {"mode": "slow"}

    assert controller.describe(text) == expected


def test_arg_kwarg_and_args_are_commands_and_take_what_follows_them() -> None:
    assert ReloadedController.is_command("arg 1")
    assert ReloadedController.is_command("kwarg mode=1")
    assert ReloadedController.is_command("args")
    assert not ReloadedController.is_command("args please")


# --- functions ---


def test_the_status_lists_the_generator_the_runtime_and_the_objective(
    controller: ReloadedController, session: FakeSession
) -> None:
    session.objective = "sim.score"

    assert controller.status().functions == (
        FunctionView("generator", "sim.generate", editable=True),
        FunctionView("runtime", "sim.runtime", editable=True),
        FunctionView("objective", "sim.score", editable=True),
    )
    assert [f.removable for f in controller.status().functions] == [False, True, True]


def test_a_function_that_is_not_set_is_listed_without_a_path_and_cannot_be_removed(
    controller: ReloadedController, session: FakeSession
) -> None:
    session.runtime = None

    runtime, objective = controller.status().functions[1:]

    assert (runtime.path, runtime.removable) == (None, False)
    assert (objective.path, objective.removable) == (None, False)


def test_a_session_loaded_from_a_saved_config_has_a_generator_that_cannot_be_edited(
    controller: ReloadedController, session: FakeSession
) -> None:
    session.generator = None

    generator, runtime, _ = controller.status().functions

    assert (generator.path, generator.editable) == (None, False)
    assert runtime.editable


def test_function_gives_a_function_another_path_as_it_was_typed(
    controller: ReloadedController, session: FakeSession, log: EventLog
) -> None:
    controller.submit("function Objective Sim.Score")
    controller.submit("function generator sim.other_generate")
    controller.submit("function RUNTIME sim.other_runtime")

    assert (session.generator, session.runtime, session.objective) == (
        "sim.other_generate",
        "sim.other_runtime",
        "Sim.Score",
    )
    assert [(f.role, f.path) for f in controller.status().functions] == [
        ("generator", "sim.other_generate"),
        ("runtime", "sim.other_runtime"),
        ("objective", "Sim.Score"),
    ]
    assert "The objective is now Sim.Score." in shown(log)


def test_a_new_function_applies_from_the_next_run(
    controller: ReloadedController, session: FakeSession
) -> None:
    seen: list[tuple[str | None, str | None]] = []
    session.generation_behavior = lambda s: seen.append((s.generator, s.runtime))

    controller.submit("function generator sim.other_generate")
    controller.submit("function runtime sim.other_runtime")
    controller.submit("run")
    wait_idle(controller)

    assert seen == [("sim.other_generate", "sim.other_runtime")]


def test_the_runtime_and_the_objective_can_be_removed_and_the_run_button_follows(
    controller: ReloadedController, session: FakeSession, log: EventLog
) -> None:
    session.objective = "sim.score"
    assert controller.status().last_command == "run"
    assert control_states(RunState.IDLE, controller.has_runtime)["run"]

    controller.submit("function runtime none")
    controller.remove_function("objective")

    assert (session.runtime, session.objective) == (None, None)
    assert not controller.has_runtime
    assert not control_states(RunState.IDLE, controller.has_runtime)["run"]
    # Enter would otherwise repeat a run with nothing to run
    assert controller.status().last_command == "gen"
    assert "Removed the runtime." in shown(log)
    assert "Removed the objective." in shown(log)


def test_a_runtime_added_to_a_session_without_one_can_be_run(
    controller: ReloadedController, session: FakeSession, log: EventLog
) -> None:
    session.runtime = None
    assert not control_states(RunState.IDLE, controller.has_runtime)["run"]

    controller.submit("function runtime sim.runtime")
    controller.submit("run")
    wait_idle(controller)

    assert controller.has_runtime
    assert session.calls == [True]
    assert "The runtime is now sim.runtime. Type run to try it." in shown(log)


@pytest.mark.parametrize("word", ["none", "null", "NONE"])
def test_none_removes_a_function_however_it_is_written(
    controller: ReloadedController, session: FakeSession, word: str
) -> None:
    controller.submit(f"function runtime {word}")

    assert session.runtime is None


def test_a_function_that_cannot_be_removed_or_is_not_there_is_refused(
    controller: ReloadedController, session: FakeSession, log: EventLog
) -> None:
    controller.submit("function generator none")
    controller.submit("function objective none")

    assert session.generator == "sim.generate"
    assert session.objective is None
    messages = shown(log)
    assert any("A generator is needed to build the model." in m for m in messages)
    assert "There is no objective to remove." in messages


def test_a_path_the_session_refuses_changes_nothing_and_says_why(
    controller: ReloadedController, session: FakeSession, log: EventLog
) -> None:
    session.function_error = "Failed to import module for `sim.missing`: no module"

    controller.submit("function runtime sim.missing")

    assert session.runtime == "sim.runtime"
    messages = [m for m in shown(log) if "was not changed" in m]
    assert messages == [
        "The runtime was not changed. Failed to import module for `sim.missing`: no module"
    ]
    assert any(isinstance(e, LogEvent) and e.problem for e in log.events)


def test_function_without_a_known_function_says_how_it_is_written(
    controller: ReloadedController, session: FakeSession, log: EventLog
) -> None:
    controller.submit("function jumper sim.x")

    assert (session.generator, session.runtime) == ("sim.generate", "sim.runtime")
    assert any("Invalid function." in m for m in shown(log))
    assert any(isinstance(e, LogEvent) and e.problem for e in log.events)


def test_functions_cannot_change_while_a_run_is_in_progress(
    controller: ReloadedController, session: FakeSession, log: EventLog
) -> None:
    release = threading.Event()
    session.generation_behavior = lambda s: release.wait(5)
    controller.submit("gen")
    assert session.started.wait(5)

    controller.submit("function runtime sim.other")
    controller.remove_function("runtime")

    assert session.runtime == "sim.runtime"
    assert sum("run is in progress" in m for m in log.messages()) == 2

    release.set()
    wait_idle(controller)


def test_the_functions_command_shows_the_functions_even_during_a_run(
    controller: ReloadedController, session: FakeSession, log: EventLog
) -> None:
    release = threading.Event()
    session.generation_behavior = lambda s: release.wait(5)
    controller.submit("gen")
    assert session.started.wait(5)

    controller.submit("functions")

    assert ShowPaneEvent("functions") in log.events
    release.set()
    wait_idle(controller)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("function", "Sets a function, e.g. function runtime sim.runtime."),
        (
            "function jumper",
            "Use function generator, runtime, or objective, then a path.",
        ),
        (
            "function runtime",
            "Give the runtime's import path, e.g. function runtime sim.runtime.",
        ),
        ("function runtime sim.other", "Sets the runtime to sim.other."),
        ("function Runtime Sim.Other", "Sets the runtime to Sim.Other."),
        ("function runtime none", "Removes the runtime."),
        ("function objective none", "There is no objective to remove."),
        ("function generator none", "The generator cannot be removed."),
        ("functions", "Shows the functions."),
    ],
)
def test_the_hint_says_what_a_function_command_would_do(
    controller: ReloadedController, text: str, expected: str
) -> None:
    assert controller.describe(text) == expected


def test_the_hint_says_a_saved_config_has_no_generator_to_change(
    controller: ReloadedController, session: FakeSession
) -> None:
    session.generator = None

    assert (
        controller.describe("function generator sim.other")
        == "A saved config has no generator to change."
    )


def test_function_and_functions_are_commands_and_the_help_lists_them(
    controller: ReloadedController,
) -> None:
    assert ReloadedController.is_command("function runtime sim.runtime")
    assert ReloadedController.is_command("functions")
    assert not ReloadedController.is_command("functions please")
    assert {"function ", "functions"} <= set(COMMAND_SUGGESTIONS)
    assert {"functions", "function <role> <path>"} <= {
        command for command, _ in controller.help_entries()
    }
    assert ReloadedController.did_you_mean("funtion runtime sim.runtime") == (
        "function runtime sim.runtime"
    )


def test_function_role_reads_a_name_in_any_case_and_nothing_else() -> None:
    assert function_role("Generator") == "generator"
    assert function_role(" runtime ") == "runtime"
    assert function_role("OBJECTIVE") == "objective"
    assert function_role("run") is None
    assert function_role("") is None


# --- what a run reports ---


def shown(log: EventLog) -> list[str]:
    return [Text.from_markup(m).plain for m in log.messages()]


def test_a_failed_requirement_is_reported_and_fails_the_run(
    controller: ReloadedController, session: FakeSession, log: EventLog
) -> None:
    def checked(s: FakeSession) -> None:
        s.requirement_results = [
            RequirementResult(name="upright", passed=False, message="tilted [40] deg"),
            RequirementResult(name="arrives", passed=True, message="ok"),
        ]

    session.behavior = checked
    controller.submit("run")
    wait_idle(controller)

    status = controller.status()
    assert status.last_outcome is Outcome.UNMET
    assert status.last_detail == "upright failed"
    assert "✗ 1 of 2 requirements failed:" in shown(log)
    assert "  upright: tilted [40] deg" in shown(log)
    assert [(r.name, r.verdict) for r in status.requirements] == [
        ("upright", "failed"),
        ("arrives", "passed"),
    ]


def test_requirements_that_all_pass_say_so(
    controller: ReloadedController, session: FakeSession, log: EventLog
) -> None:
    def checked(s: FakeSession) -> None:
        s.requirement_results = [RequirementResult(name="a", passed=True, message="")]

    session.behavior = checked
    controller.submit("run")
    wait_idle(controller)

    assert controller.status().last_outcome is Outcome.SUCCESS
    assert "✓ 1 of 1 requirement passed." in shown(log)


def test_each_metric_is_logged_and_listed_after_a_run(
    controller: ReloadedController, session: FakeSession, log: EventLog
) -> None:
    def measured(s: FakeSession) -> None:
        s.metric_results = [
            MetricResult(name="peak [z]", value=9.81234567),
            MetricResult(name="settle", value=None, message="never settled"),
        ]

    session.behavior = measured
    controller.submit("run")
    wait_idle(controller)

    lines = shown(log)
    start = lines.index("Metrics")
    assert lines[start + 1 : start + 3] == [
        "  peak [z]: 9.81235",
        "  settle: no value (never settled)",
    ]
    assert [m.name for m in controller.status().metrics] == ["peak [z]", "settle"]


def test_each_score_is_shown_beside_the_one_before_it(
    controller: ReloadedController, session: FakeSession, log: EventLog
) -> None:
    scores = iter([1.5, 1.25])

    def scored(s: FakeSession) -> None:
        s.objective_score = next(scores)

    session.behavior = scored
    for command in ("run", "gen", "run"):
        controller.submit(command)
        wait_idle(controller)
        if command == "gen":
            assert controller.status().last_score is None

    assert [line for line in shown(log) if line.startswith("Score")] == [
        "Score 1.5",
        "Score 1.25 (was 1.5)",
    ]
    assert controller.status().last_score == 1.25


@pytest.mark.parametrize(
    ("state", "verdict", "at"),
    [
        (rt.RequirementState("a", None, None, "", None, False, None), "at end", None),
        (rt.RequirementState("a", 5, None, "", None, False, None), "waiting", None),
        (rt.RequirementState("a", 1, None, "soon", 0.2, False, None), "undecided", 0.2),
        (rt.RequirementState("a", 1, True, "ok", 0.3, False, None), "passing", 0.3),
        # a live failure fails the run, even once it passes again
        (rt.RequirementState("a", 1, True, "ok", 0.3, False, 0.1), "failed", 0.1),
        (rt.RequirementState("a", 1, True, "done", 0.2, True, None), "passed", 0.2),
        (rt.RequirementState("a", 1, False, "no", 0.2, True, 0.2), "failed", 0.2),
    ],
)
def test_a_requirement_partway_through_a_run_reads_as_it_stands(
    state: rt.RequirementState, verdict: str, at: float | None
) -> None:
    view = RequirementView.live(state)
    assert (view.verdict, view.at) == (verdict, at)


def test_the_requirements_are_live_during_a_run_and_final_after_it(
    controller: ReloadedController, session: FakeSession
) -> None:
    release = threading.Event()

    def running(s: FakeSession) -> None:
        s.live_requirements = [
            rt.RequirementState("upright", 10, True, "ok", 0.5, False, None)
        ]
        release.wait(5)
        s.requirement_results = [
            RequirementResult(name="upright", passed=True, message="ok", every=10)
        ]

    session.generation_behavior = running
    controller.submit("gen")
    assert session.started.wait(5)
    time.sleep(0.05)
    assert [(r.verdict, r.check) for r in controller.status().requirements] == [
        ("passing", "every 10 steps")
    ]

    release.set()
    wait_idle(controller)
    assert [(r.verdict, r.check) for r in controller.status().requirements] == [
        ("passed", "every 10 steps")
    ]


# --- pins ---


def a_named_value(
    name: str,
    *values: float,
    category: str = "uncategorized",
    display_name: str | None = None,
    source: str | None = None,
    comment: str = "",
) -> NamedValue[np.ndarray]:
    return NamedValue[np.ndarray](
        name=ValueName(name),
        stored_value=np.array(values),
        category=category,
        display_name=display_name,
        source=source,
        comment=comment,
    )


def test_a_pin_holds_a_value_and_unpin_lets_it_be_drawn_again(
    controller: ReloadedController, session: FakeSession, log: EventLog
) -> None:
    session.named_values = {
        "gain": a_named_value("gain", 0.5),
        "mass": a_named_value("mass", 2.0),
    }
    session.file_overrides = frozenset({"mass"})

    controller.submit("pin gain=0.3")

    assert np.asarray(session.pins["gain"].stored_value).tolist() == [0.3]
    assert [(v.name, v.value, v.origin) for v in controller.status().named_values] == [
        ("gain", "0.3", "pinned"),
        ("mass", "2.0", "file"),
    ]
    assert "Pinned gain to 0.3." in shown(log)

    controller.edit_named_value("gain", "0.4")
    assert np.asarray(session.pins["gain"].stored_value).tolist() == [0.4]

    controller.submit("unpin gain")
    assert session.pins == {}
    assert controller.status().named_values[0].origin == "drawn"


def test_a_pin_without_a_value_holds_the_value_it_has(
    controller: ReloadedController, session: FakeSession, log: EventLog
) -> None:
    session.named_values = {"v": a_named_value("v", 1.0, 2.0, 3.0)}

    controller.submit("pin v")
    assert np.asarray(session.pins["v"].stored_value).tolist() == [1.0, 2.0, 3.0]
    assert "Pinned v to [1.0, 2.0, 3.0]." in shown(log)

    # the pin button toggles: off, then on again at the value the model has
    controller.toggle_pin("v")
    assert session.pins == {}
    controller.toggle_pin("v")
    assert "v" in session.pins


def test_a_pin_that_does_not_fit_or_names_nothing_is_refused(
    controller: ReloadedController, session: FakeSession, log: EventLog
) -> None:
    session.named_values = {"v": a_named_value("v", 1.0, 2.0, 3.0)}

    controller.submit("pin v=[1, 2]")
    controller.submit("pin w")
    controller.toggle_pin("w")
    controller.submit("unpin w")

    assert session.pins == {}
    assert "Not pinned. v has 3 values, so give one number or 3." in shown(log)
    assert sum("did not draw w" in m for m in log.messages()) == 2
    assert "w is not pinned." in shown(log)


def test_a_value_carries_the_details_its_author_gave_it(
    controller: ReloadedController, session: FakeSession
) -> None:
    session.named_values = {
        "mass": a_named_value(
            "mass",
            2.0,
            category="Mass Property",
            display_name="Box mass",
            source="CAD",
            comment="dry",
        ),
        "plain": a_named_value("plain", 1.0),
    }

    mass, plain = controller.status().named_values

    assert (mass.category, mass.display_name, mass.source, mass.comment) == (
        "Mass Property",
        "Box mass",
        "CAD",
        "dry",
    )
    assert (plain.category, plain.display_name, plain.source) == (
        "uncategorized",
        None,
        None,
    )


def test_a_value_not_drawn_yet_can_be_pinned_with_a_warning(
    controller: ReloadedController, session: FakeSession, log: EventLog
) -> None:
    controller.submit("pin later=2")

    assert np.asarray(session.pins["later"].stored_value).tolist() == [2]
    assert any("did not draw later" in m for m in log.messages())
    assert controller.status().named_values[0].origin == "pinned"


def test_a_saved_config_has_nothing_to_pin(
    controller: ReloadedController, session: FakeSession, log: EventLog
) -> None:
    session.generator = None

    controller.submit("pin gain=1")

    assert session.pins == {}
    assert controller.status().pinnable is False
    assert (
        controller.describe("pin gain=1") == "A saved config's values cannot be pinned."
    )


def test_pins_cannot_change_while_a_run_is_in_progress(
    controller: ReloadedController, session: FakeSession, log: EventLog
) -> None:
    release = threading.Event()
    session.generation_behavior = lambda s: release.wait(5)
    controller.submit("gen")
    assert session.started.wait(5)

    controller.pin("gain=1")
    controller.edit_named_value("gain", "1")

    assert session.pins == {}
    assert sum("run is in progress" in m for m in log.messages()) == 2
    release.set()
    wait_idle(controller)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("pin", "Pins a named value, e.g. pin friction=0.3."),
        ("pin gain=0.3", "Pins gain to 0.3."),
        ("pin v=[1, 2]", "v has 3 values, so give one number or 3."),
        ("pin gain", "Pins gain at 0.5."),
        ("pin w", "w was not drawn. Use pin w=value."),
        ("unpin", "Unpins a named value, e.g. unpin friction."),
        ("unpin gain", "gain is not pinned."),
        ("values", "Shows the named values."),
        ("requirements", "Shows the requirements and metrics."),
    ],
)
def test_the_hint_says_what_a_pin_would_do(
    controller: ReloadedController, session: FakeSession, text: str, expected: str
) -> None:
    session.named_values = {
        "gain": a_named_value("gain", 0.5),
        "v": a_named_value("v", 1.0, 2.0, 3.0),
    }

    assert controller.describe(text) == expected


@pytest.mark.parametrize("pane", ["values", "requirements"])
def test_values_and_requirements_show_their_panes(
    controller: ReloadedController, log: EventLog, pane: Pane
) -> None:
    controller.submit(pane)

    assert ShowPaneEvent(pane) in log.events


# --- mistyped commands ---


@pytest.mark.parametrize(
    ("text", "meant"),
    [
        ("trail 3", "trial 3"),
        ("Trail 3", "trial 3"),
        ("sede 4", "seed 4"),
        ("rnu", "run"),
        ("stpe 5", "step 5"),
        ("vlaues", "values"),
        # a long word may be two letters off
        ("requirments", "requirements"),
        ("explian seed", "explain seed"),
        # the rest of the line keeps its case, which a key's name needs
        ("kye Tossed", "key Tossed"),
        ("trial 3", None),
        ("g", None),
        ("go", None),
        ("fast", None),
        ("xyz", None),
    ],
)
def test_a_typo_of_a_command_is_matched_to_what_was_meant(
    text: str, meant: str | None
) -> None:
    assert ReloadedController.did_you_mean(text) == meant


def test_only_a_typo_of_four_letters_or_more_is_sent_on_from_a_pane_of_values() -> None:
    assert ReloadedController.is_typo("trail 3")
    # a short word is too likely a value, such as `low` beside `log`
    assert not ReloadedController.is_typo("low")
    assert not ReloadedController.is_typo("trial 3")


def problems(log: EventLog) -> list[str]:
    return [
        Text.from_markup(e.message).plain
        for e in log.events
        if isinstance(e, LogEvent) and e.problem
    ]


def test_an_unknown_command_says_what_was_meant_and_is_a_problem(
    controller: ReloadedController, log: EventLog
) -> None:
    controller.submit("trail 3")
    controller.submit("blorp")

    assert problems(log) == [
        "Unknown command: 'trail 3'. Did you mean trial 3?",
        "Unknown command: 'blorp'. Type help for the command list.",
    ]


def test_an_unknown_command_during_a_run_is_called_unknown_and_not_busy(
    controller: ReloadedController, session: FakeSession, log: EventLog
) -> None:
    release = threading.Event()
    session.generation_behavior = lambda s: release.wait(5)
    controller.submit("gen")
    assert session.started.wait(5)

    controller.submit("pasue")
    assert controller.describe("pasue") == "Not a command. Did you mean pause?"
    controller.submit("seed 3")

    found = problems(log)
    assert found[0] == "Unknown command: 'pasue'. Did you mean pause?"
    assert "run is in progress" in found[1]
    release.set()
    wait_idle(controller)


def test_a_command_that_is_refused_is_a_problem_and_one_that_is_done_is_not(
    controller: ReloadedController, log: EventLog
) -> None:
    controller.submit("seed abc")
    controller.submit("step")
    controller.submit("seed 4")

    assert problems(log) == [
        "Invalid seed. Use: seed <integer> or seed none",
        "Nothing is running to step.",
    ]
    assert "Seed set to 4." in [Text.from_markup(m).plain for m in log.messages()]


@pytest.mark.parametrize(
    ("text", "hint"),
    [
        ("tri", "Press Tab to complete trial."),
        ("trail 3", "Not a command. Did you mean trial 3?"),
        ("seeds 5", "Not a command. Did you mean seed 5?"),
        ("blorp", "Not a command. Try help."),
    ],
)
def test_the_hint_says_what_a_typo_was_meant_to_be(
    controller: ReloadedController, text: str, hint: str
) -> None:
    assert controller.describe(text) == hint
