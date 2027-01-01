# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for Reloaded's `sensai` command: how the controller reads it and reports the conversation, and how `ask` puts a question to the docs agent.

No real model is called. The controller's tests replace `ask`, and `ask`'s own tests give the docs agent a scripted `FunctionModel`.
"""

import asyncio
import json
import re
import threading
import time
from collections.abc import AsyncIterator, Callable, Iterator, Sequence
from typing import Any
from pathlib import Path

import pytest
from pydantic import BaseModel
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    UserPromptPart,
)
from pydantic_ai.toolsets import FunctionToolset
from pydantic_ai.models.function import (
    AgentInfo,
    DeltaToolCall,
    DeltaToolCalls,
    FunctionModel,
)
from pydantic_ai.profiles import ModelProfile
from pydantic_ai.usage import RequestUsage
from reloaded_fakes import EventLog, FakeBackend, FakeSession, wait_idle

from mujoco_mojo.settings import SensAIFeatures, SensAIModelEntry, SensAISettings
from mujoco_mojo.typing import ModelProvider
from mujoco_mojo.utils import chat_store
from mujoco_mojo.utils.sensai.compaction import (
    ContextGauge,
    context_gauge,
    message_texts,
)
from mujoco_mojo.utils.layers.reloaded import sensai
from mujoco_mojo.utils.sensai.agents.docs import docs_agent, progress_label
from mujoco_mojo.utils.layers.reloaded.controller import (
    COMMAND_SUGGESTIONS,
    ControllerEvent,
    ReloadedController,
    RunState,
    SensAIBusyEvent,
    SensAIClearedEvent,
    SensAIContextEvent,
    SensAIEvent,
    SensAIReadEvent,
    SensAIProgressEvent,
    SensAIStreamEvent,
    ShowPaneEvent,
)


@pytest.fixture
def session() -> FakeSession:
    return FakeSession(seed=1)


@pytest.fixture
def log() -> EventLog:
    return EventLog()


@pytest.fixture
def controller(
    session: FakeSession, log: EventLog, tmp_path: Path
) -> Iterator[ReloadedController]:
    controller = ReloadedController(
        session, FakeBackend(), watch_path=tmp_path, sink=log
    )
    controller.start()
    yield controller
    controller.shutdown()


class Asked(BaseModel):
    """Stands in for `sensai.ask`: records each question and the conversation it came with, and answers it once `release` is set, when one is given."""

    model_config = {"arbitrary_types_allowed": True}

    questions: list[str] = []
    histories: list[list[str]] = []
    """The text of the conversation each question came with."""
    release: threading.Event | None = None
    text: str = "Use `pause`."
    compacted_to: list[ModelMessage] | None = None
    """When set, what the conversation becomes with the next answer, as a summary would leave it."""

    def __call__(
        self,
        question: str,
        history: Sequence[ModelMessage] = (),
        on_text: Callable[[str], None] | None = None,
        on_progress: Callable[[str], None] | None = None,
        stop: threading.Event | None = None,
    ) -> sensai.Answer:
        self.questions.append(question)
        self.histories.append(message_texts(history))
        if on_progress is not None:
            on_progress(f'Searching the docs for "{question}"...')
        # the answer is written in two pieces before it is whole
        if on_text is not None:
            half = len(self.text) // 2
            on_text(self.text[:half])
            on_text(self.text[half:])
        if self.release is not None:
            assert self.release.wait(5)
        before = list(history) if self.compacted_to is None else self.compacted_to
        return sensai.Answer(
            text=self.text,
            model="model-b",
            history=[*before, *exchange(question, self.text)],
            context=GAUGE,
            compacted=self.compacted_to is not None,
        )


GAUGE = ContextGauge(used_tokens=1_250, window_tokens=10_000, known_window=True)
"""How full every fake answer leaves the context: 12.5%."""


def exchange(question: str, answer: str) -> list[ModelMessage]:
    return [
        ModelRequest(parts=[UserPromptPart(question)]),
        ModelResponse(parts=[TextPart(answer)]),
    ]


@pytest.fixture
def asked(monkeypatch: pytest.MonkeyPatch) -> Asked:
    fake = Asked()
    monkeypatch.setattr(sensai, "ask", fake)
    return fake


@pytest.fixture
def now(monkeypatch: pytest.MonkeyPatch) -> int:
    """Stops the clock that dates messages."""
    monkeypatch.setattr(chat_store, "now_ms", lambda: 5_000)
    return 5_000


def said(events: list[ControllerEvent]) -> list[SensAIEvent]:
    """What went to SensAI's pane, in order."""
    return [event for event in events if isinstance(event, SensAIEvent)]


def wait_for_said(log: EventLog, text: str) -> None:
    assert log.wait_for(lambda events: any(text in e.message for e in said(events)))


def wait_until_answered(controller: ReloadedController) -> None:
    """Until SensAI takes a question again, which is once the last answer is in and its thread is done."""
    deadline = time.monotonic() + 5
    while controller.describe("sensai x") == "SensAI is still on the last question.":
        assert time.monotonic() < deadline, "SensAI did not finish"
        time.sleep(0.01)


def ask_and_wait(controller: ReloadedController, question: str) -> None:
    controller.submit(f"sensai {question}")
    wait_until_answered(controller)


class TestTheCommand:
    def test_a_question_ending_in_a_question_mark_is_asked_and_not_explained(
        self, controller: ReloadedController, log: EventLog, asked: Asked
    ) -> None:
        controller.submit("sensai How do I PAUSE a run?")
        wait_for_said(log, "Use `pause`.")

        assert asked.questions == ["How do I PAUSE a run?"]
        assert [e.model for e in said(log.events) if e.markdown] == ["model-b"]

    def test_the_conversation_goes_to_the_sensai_pane_and_not_the_log(
        self, controller: ReloadedController, log: EventLog, asked: Asked, now: int
    ) -> None:
        controller.submit("sensai how do I pause?")
        wait_for_said(log, "Use `pause`.")

        assert ShowPaneEvent("sensai") in log.events
        question, *_rest, answer = said(log.events)
        assert question == SensAIEvent("how do I pause?", question=True, sent=now)
        assert answer == SensAIEvent(
            "Use `pause`.", markdown=True, sent=now, model="model-b"
        )
        assert not any("pause" in m for m in log.messages())

    def test_sensai_alone_shows_its_pane_and_asks_nothing(
        self, controller: ReloadedController, log: EventLog, asked: Asked
    ) -> None:
        controller.submit("sensai")

        assert log.events[-1] == ShowPaneEvent("sensai")
        assert asked.questions == []

    def test_log_shows_the_log_again(
        self, controller: ReloadedController, log: EventLog
    ) -> None:
        controller.submit("log")

        assert log.events[-1] == ShowPaneEvent("log")

    def test_a_follow_up_question_carries_the_conversation(
        self, controller: ReloadedController, asked: Asked
    ) -> None:
        ask_and_wait(controller, "how do I pause?")
        ask_and_wait(controller, "and step?")
        ask_and_wait(controller, "and in the Dojo?")

        assert asked.histories == [
            [],
            ["how do I pause?", "Use `pause`."],
            ["how do I pause?", "Use `pause`.", "and step?", "Use `pause`."],
        ]

    def test_a_summary_the_answer_came_back_with_is_what_the_next_question_gets(
        self, controller: ReloadedController, log: EventLog, asked: Asked
    ) -> None:
        ask_and_wait(controller, "how do I pause?")
        asked.compacted_to = [ModelRequest(parts=[UserPromptPart("summary")])]
        ask_and_wait(controller, "and step?")
        asked.compacted_to = None
        ask_and_wait(controller, "and in the Dojo?")

        assert asked.histories[-1] == ["summary", "and step?", "Use `pause`."]
        wait_for_said(log, "SensAI summarized its earlier part")

    def test_sensai_compact_summarizes_and_the_next_question_goes_on_from_it(
        self,
        controller: ReloadedController,
        log: EventLog,
        asked: Asked,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        compacted: list[list[str]] = []

        def compact(
            history: Sequence[ModelMessage], stop: threading.Event | None = None
        ) -> sensai.Compacted:
            compacted.append(message_texts(history))
            return sensai.Compacted(
                history=[ModelRequest(parts=[UserPromptPart("summary")])],
                context=ContextGauge(
                    used_tokens=1, window_tokens=1_000, known_window=False
                ),
            )

        monkeypatch.setattr(sensai, "compact", compact)
        ask_and_wait(controller, "how do I pause?")
        ask_and_wait(controller, "and step?")
        controller.submit("sensai compact")
        wait_for_said(log, "Summarized the conversation so far.")
        wait_until_answered(controller)
        ask_and_wait(controller, "and in the Dojo?")

        assert SensAIContextEvent(0.001, estimated=True) in log.events
        assert compacted == [
            ["how do I pause?", "Use `pause`.", "and step?", "Use `pause`."]
        ]
        assert asked.histories[-1] == ["summary"]
        assert "compact" not in asked.questions

    def test_the_answer_streams_before_it_is_whole_and_the_stream_ends_first(
        self, controller: ReloadedController, log: EventLog, asked: Asked, now: int
    ) -> None:
        ask_and_wait(controller, "how do I pause?")

        progress = log.events.index(
            SensAIProgressEvent('Searching the docs for "how do I pause?"...')
        )
        streamed = [e for e in log.events if isinstance(e, SensAIStreamEvent)]
        assert streamed == [
            SensAIStreamEvent("Use `p"),
            SensAIStreamEvent("ause`."),
            SensAIStreamEvent(None),
        ]
        # the end of the stream comes before the answer takes its place
        end = log.events.index(SensAIStreamEvent(None))
        answer = log.events.index(
            SensAIEvent("Use `pause`.", markdown=True, sent=now, model="model-b")
        )
        # what SensAI did comes before what it wrote
        assert progress < log.events.index(streamed[0]) < end < answer

    def test_the_stream_ends_before_why_there_is_no_answer(
        self,
        controller: ReloadedController,
        log: EventLog,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        def refuse(
            question: str,
            history: Sequence[ModelMessage] = (),
            on_text: Callable[[str], None] | None = None,
            on_progress: Callable[[str], None] | None = None,
            stop: threading.Event | None = None,
        ) -> sensai.Answer:
            if on_text is not None:
                on_text("Half an ")
            raise sensai.NoAnswer("503")

        monkeypatch.setattr(sensai, "ask", refuse)
        controller.submit("sensai hi")
        wait_for_said(log, "SensAI:")

        end = log.events.index(SensAIStreamEvent(None))
        reason = next(
            i
            for i, e in enumerate(log.events)
            if isinstance(e, SensAIEvent) and "503" in e.message
        )
        assert end < reason

    def test_an_answer_reports_how_full_the_context_is(
        self, controller: ReloadedController, log: EventLog, asked: Asked
    ) -> None:
        ask_and_wait(controller, "how do I pause?")

        assert SensAIContextEvent(0.125, estimated=False) in log.events

    def test_starting_over_empties_the_context(
        self, controller: ReloadedController, log: EventLog, asked: Asked
    ) -> None:
        ask_and_wait(controller, "how do I pause?")
        controller.submit("sensai clear")

        # nothing is measured until SensAI answers again
        assert log.events[-1] == SensAIContextEvent(None)

    def test_sensai_compact_with_nothing_said_yet_says_so(
        self, controller: ReloadedController, log: EventLog
    ) -> None:
        controller.submit("sensai compact")

        wait_for_said(log, "Nothing to summarize yet.")

    def test_sensai_compact_that_shortens_nothing_leaves_the_conversation(
        self,
        controller: ReloadedController,
        log: EventLog,
        asked: Asked,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setattr(
            sensai,
            "compact",
            lambda history, stop=None: sensai.Compacted(
                history=list(history), context=GAUGE
            ),
        )
        ask_and_wait(controller, "how do I pause?")
        controller.submit("sensai compact")
        wait_for_said(log, "only its first and latest questions")
        wait_until_answered(controller)
        ask_and_wait(controller, "and step?")

        assert asked.histories[-1] == ["how do I pause?", "Use `pause`."]

    def test_a_question_with_no_answer_is_not_remembered(
        self, controller: ReloadedController, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        histories: list[list[str]] = []

        def refuse(
            question: str,
            history: Sequence[ModelMessage] = (),
            on_text: Callable[[str], None] | None = None,
            on_progress: Callable[[str], None] | None = None,
            stop: threading.Event | None = None,
        ) -> sensai.Answer:
            histories.append(message_texts(history))
            raise sensai.NoAnswer("no model")

        monkeypatch.setattr(sensai, "ask", refuse)
        ask_and_wait(controller, "first")
        ask_and_wait(controller, "second")

        assert histories == [[], []]

    def test_sensai_clear_starts_a_new_conversation(
        self, controller: ReloadedController, log: EventLog, asked: Asked
    ) -> None:
        ask_and_wait(controller, "how do I pause?")
        controller.submit("sensai clear")
        ask_and_wait(controller, "how do I step?")

        assert SensAIClearedEvent() in log.events
        assert asked.histories[-1] == []
        assert "clear" not in asked.questions

    def test_the_conversation_is_not_cleared_while_an_answer_is_coming(
        self, controller: ReloadedController, log: EventLog, asked: Asked
    ) -> None:
        asked.release = threading.Event()
        controller.submit("sensai how do I pause?")
        controller.submit("sensai clear")

        wait_for_said(log, "Start over once the answer is in.")
        assert SensAIClearedEvent() not in log.events
        asked.release.set()
        wait_until_answered(controller)
        ask_and_wait(controller, "and step?")
        assert asked.histories[-1] == ["how do I pause?", "Use `pause`."]

    def test_a_question_can_be_asked_during_a_run(
        self,
        controller: ReloadedController,
        session: FakeSession,
        log: EventLog,
        asked: Asked,
    ) -> None:
        release = threading.Event()
        session.generation_behavior = lambda s: release.wait(5)
        controller.submit("gen")
        assert session.started.wait(5)

        controller.submit("sensai what does gen do")
        wait_for_said(log, "Use `pause`.")

        assert controller.status().state is RunState.RUNNING
        release.set()
        wait_idle(controller)

    def test_one_question_is_answered_at_a_time(
        self, controller: ReloadedController, log: EventLog, asked: Asked
    ) -> None:
        asked.release = threading.Event()
        controller.submit("sensai first")
        controller.submit("sensai second")

        wait_for_said(log, "still answering")
        assert (
            controller.describe("sensai third")
            == "SensAI is still on the last question."
        )
        asked.release.set()
        wait_for_said(log, "Use `pause`.")
        assert asked.questions == ["first"]

    @pytest.mark.parametrize("command", ["sensai stop", "stop"])
    def test_an_answer_can_be_stopped_and_is_not_remembered(
        self,
        controller: ReloadedController,
        log: EventLog,
        monkeypatch: pytest.MonkeyPatch,
        command: str,
    ) -> None:
        def waits(
            question: str,
            history: Sequence[ModelMessage] = (),
            on_text: Callable[[str], None] | None = None,
            on_progress: Callable[[str], None] | None = None,
            stop: threading.Event | None = None,
        ) -> sensai.Answer:
            assert stop is not None and stop.wait(5)
            raise sensai.Stopped("Half an ")

        monkeypatch.setattr(sensai, "ask", waits)
        controller.submit("sensai how do I pause?")
        assert controller.describe(command) == "Stops SensAI."
        controller.submit(command)
        wait_until_answered(controller)

        # what had been written stays above the word that it stopped
        assert [e.message for e in said(log.events)][-2:] == [
            "Half an ",
            "[dim]Stopped.[/dim]",
        ]
        assert SensAIBusyEvent(False) == log.events[-1]
        fake = Asked()
        monkeypatch.setattr(sensai, "ask", fake)
        ask_and_wait(controller, "and step?")
        assert fake.histories == [[]]

    def test_a_summary_can_be_stopped_and_leaves_the_conversation(
        self,
        controller: ReloadedController,
        log: EventLog,
        asked: Asked,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        def waits(
            history: Sequence[ModelMessage], stop: threading.Event | None = None
        ) -> sensai.Compacted:
            assert stop is not None and stop.wait(5)
            raise sensai.Stopped

        monkeypatch.setattr(sensai, "compact", waits)
        ask_and_wait(controller, "how do I pause?")
        controller.submit("sensai compact")
        controller.submit("sensai stop")
        wait_for_said(log, "Stopped summarizing.")
        wait_until_answered(controller)
        ask_and_wait(controller, "and step?")

        assert asked.histories[-1] == ["how do I pause?", "Use `pause`."]

    def test_stop_with_sensai_idle_says_so(
        self, controller: ReloadedController, log: EventLog
    ) -> None:
        controller.submit("sensai stop")

        wait_for_said(log, "SensAI is not working on anything.")

    def test_stop_during_a_run_stops_the_run_and_not_sensai(
        self,
        controller: ReloadedController,
        session: FakeSession,
        asked: Asked,
    ) -> None:
        asked.release = threading.Event()
        release = threading.Event()
        session.generation_behavior = lambda s: release.wait(5)
        controller.submit("sensai how do I pause?")
        controller.submit("gen")
        assert session.started.wait(5)

        controller.submit("stop")

        assert session.stop_event.is_set()
        assert controller.sensai_busy
        release.set()
        wait_idle(controller)
        asked.release.set()
        wait_until_answered(controller)

    def test_no_answer_is_said_with_its_reason(
        self,
        controller: ReloadedController,
        log: EventLog,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        def refuse(
            question: str,
            history: Sequence[ModelMessage] = (),
            on_text: Callable[[str], None] | None = None,
            on_progress: Callable[[str], None] | None = None,
            stop: threading.Event | None = None,
        ) -> sensai.Answer:
            raise sensai.NoAnswer("SensAI is off [really].")

        monkeypatch.setattr(sensai, "ask", refuse)
        controller.submit("sensai hi")

        wait_for_said(log, "SensAI is off \\[really].")

    def test_an_unexpected_error_is_said_and_the_command_still_works(
        self,
        controller: ReloadedController,
        log: EventLog,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        def broken(
            question: str,
            history: Sequence[ModelMessage] = (),
            on_text: Callable[[str], None] | None = None,
            on_progress: Callable[[str], None] | None = None,
            stop: threading.Event | None = None,
        ) -> sensai.Answer:
            raise RuntimeError("settings file is broken")

        monkeypatch.setattr(sensai, "ask", broken)
        controller.submit("sensai hi")
        wait_for_said(log, "SensAI failed:")
        wait_until_answered(controller)

        fake = Asked()
        monkeypatch.setattr(sensai, "ask", fake)
        controller.submit("sensai again")
        wait_for_said(log, "Use `pause`.")

    def test_explain_points_to_sensai_only_the_first_time(
        self, controller: ReloadedController, log: EventLog
    ) -> None:
        controller.submit("explain gen")
        controller.submit("explain seed 4")
        controller.submit("explain sensai")

        pointers = [m for m in log.messages() if "For an answer from AI" in m]
        assert len(pointers) == 1
        assert any("Sets the seed to 4." in m for m in log.messages())

    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            ("sensai", "Shows SensAI's pane."),
            ("sensai how do I pause?", "Asks SensAI. It answers from the docs."),
            ("SensAI how?", "Asks SensAI. It answers from the docs."),
            ("sensai clear", "Starts a new conversation."),
            ("sensai compact", "Summarizes the conversation so far."),
            ("sensai chats", "Lists the saved chats."),
            ("sensai open 2", "Opens that saved chat."),
            ("log", "Shows the log."),
            ("explain sensai how?", "Prints what that would do."),
            ("sensai?", "Not a command. Did you mean sensai?"),
            ("sens", "Press Tab to complete sensai."),
        ],
    )
    def test_describe(
        self, controller: ReloadedController, text: str, expected: str
    ) -> None:
        sentence = controller.describe(text)

        assert sentence == expected
        assert len(sentence) <= 45

    @pytest.mark.parametrize(
        "text",
        [
            "gen",
            "g",
            "run 0.5",
            "run until step 5",
            "seed abc",
            "explain gen",
            "sensai hi",
            "log",
            "?",
            "help",
            "step 5",
            "  quit  ",
        ],
    )
    def test_a_command_is_known_as_one(self, text: str) -> None:
        assert ReloadedController.is_command(text)

    @pytest.mark.parametrize(
        "text",
        [
            "",
            "how do I pause?",
            "help me find the seed",
            "gen now",
            "what is a seed",
            "sens",
            "log the forces",
        ],
    )
    def test_a_question_is_not_a_command(self, text: str) -> None:
        """While SensAI's pane shows, a line that is not a command is a question for it."""
        assert not ReloadedController.is_command(text)

    def test_it_is_in_the_help_and_the_completions(
        self, controller: ReloadedController
    ) -> None:
        names = [name for name, _ in controller.help_entries()]
        for name in (
            "sensai <question>",
            "sensai",
            "sensai compact",
            "sensai clear",
            "sensai chats",
            "sensai open <number>",
            "sensai stop",
            "log",
        ):
            assert name in names
        assert "sensai " in COMMAND_SUGGESTIONS
        assert "log" in COMMAND_SUGGESTIONS


def only_chat() -> chat_store.Chat:
    """The one saved chat."""
    (summary,) = chat_store.page().chats
    chat = chat_store.get(summary.id)
    assert chat is not None
    return chat


def saved(chat: chat_store.Chat) -> list[tuple[str, str]]:
    return [(m["role"], m["content"]) for m in chat.messages]


def dojo_chat(chat_id: str, question: str, answer: str) -> None:
    """A chat as the Dojo would leave it."""
    chat_store.append(
        chat_id,
        {"role": "user", "content": question, "ts": 1_000, "job": "/runs/bounce"},
        title=question,
    )
    chat_store.append(chat_id, {"role": "assistant", "content": answer, "ts": 2_000})


class TestSavedChats:
    def test_an_exchange_is_saved_with_what_the_chat_goes_on_from(
        self, controller: ReloadedController, asked: Asked
    ) -> None:
        ask_and_wait(controller, "how do I pause?")
        ask_and_wait(controller, "and step?")

        chat = only_chat()
        assert chat.title == "how do I pause?"
        assert saved(chat) == [
            ("user", "how do I pause?"),
            ("assistant", "Use `pause`."),
            ("user", "and step?"),
            ("assistant", "Use `pause`."),
        ]
        assert chat.messages[-1]["model"] == "model-b"
        assert [e["content"] for e in chat.context or []] == [m[1] for m in saved(chat)]
        assert chat.context_usage == {"fraction": 0.125, "estimated": False}

    def test_a_long_chat_opens_with_its_latest_messages_and_gives_the_earlier_ones(
        self, controller: ReloadedController, log: EventLog
    ) -> None:
        for number in range(25):
            dojo_chat("from-dojo", f"q{number}", f"a{number}")

        def shown(events: Sequence[object]) -> list[str]:
            return [e.message for e in events if isinstance(e, SensAIEvent)]

        controller.open_sensai_chat("from-dojo")

        assert shown(log.events)[0] == "q15"
        assert shown(log.events)[-1] == "a24"
        assert shown(controller.older_sensai_messages())[0::19] == ["q5", "a14"]
        assert shown(controller.older_sensai_messages())[0::9] == ["q0", "a4"]
        assert controller.older_sensai_messages() == []

    def test_a_chat_that_was_left_gives_no_earlier_messages(
        self, controller: ReloadedController
    ) -> None:
        for number in range(25):
            dojo_chat("from-dojo", f"q{number}", f"a{number}")
        controller.open_sensai_chat("from-dojo")

        controller.submit("sensai clear")

        assert controller.older_sensai_messages() == []

    @staticmethod
    def read_again(log: EventLog) -> list[list[str]]:
        """What the pane was told to show each time the chat was found spoken in elsewhere."""
        return [
            [m.message for m in event.messages]
            for event in log.events
            if isinstance(event, SensAIReadEvent)
        ]

    def test_what_the_dojo_says_in_the_open_chat_is_shown(
        self, controller: ReloadedController, log: EventLog
    ) -> None:
        dojo_chat("from-dojo", "one", "first")
        controller.open_sensai_chat("from-dojo")
        controller.refresh_sensai_chat()
        assert self.read_again(log) == []

        dojo_chat("from-dojo", "two", "second")
        controller.refresh_sensai_chat()
        controller.refresh_sensai_chat()

        assert self.read_again(log) == [["one", "first", "two", "second"]]

    def test_it_is_shown_above_a_question_asked_after_it(
        self, controller: ReloadedController, log: EventLog, asked: Asked
    ) -> None:
        ask_and_wait(controller, "how do I pause?")
        # its own exchange is in the pane already
        assert self.read_again(log) == []
        (chat,) = chat_store.page().chats
        dojo_chat(chat.id, "two", "second")

        ask_and_wait(controller, "and step?")

        assert self.read_again(log) == [
            ["how do I pause?", "Use `pause`.", "two", "second"]
        ]
        read = next(
            i for i, e in enumerate(log.events) if isinstance(e, SensAIReadEvent)
        )
        asked_at = next(
            i
            for i, e in enumerate(log.events)
            if isinstance(e, SensAIEvent) and e.message == "and step?"
        )
        assert read < asked_at

    def test_what_is_said_while_an_answer_comes_is_shown_in_the_order_saved(
        self,
        controller: ReloadedController,
        log: EventLog,
        monkeypatch: pytest.MonkeyPatch,
        asked: Asked,
    ) -> None:
        ask_and_wait(controller, "how do I pause?")
        (chat,) = chat_store.page().chats
        ask = sensai.ask

        def while_the_dojo_is_asked(*args: Any, **kwargs: Any) -> sensai.Answer:
            dojo_chat(chat.id, "two", "second")
            return ask(*args, **kwargs)

        monkeypatch.setattr(sensai, "ask", while_the_dojo_is_asked)

        ask_and_wait(controller, "and step?")

        (shown,) = self.read_again(log)
        assert shown == [m[1] for m in saved(only_chat())]
        assert shown[-4:] == ["two", "second", "and step?", "Use `pause`."]

    def test_clear_leaves_the_chat_saved_and_starts_another(
        self, controller: ReloadedController, asked: Asked
    ) -> None:
        ask_and_wait(controller, "how do I pause?")
        controller.submit("sensai clear")
        ask_and_wait(controller, "how do I step?")

        assert [c.title for c in chat_store.page().chats] == [
            "how do I step?",
            "how do I pause?",
        ]

    def test_a_chat_from_the_dojo_is_listed_opened_and_continued(
        self, controller: ReloadedController, log: EventLog, asked: Asked
    ) -> None:
        dojo_chat("from-dojo", "why did trial 3 fail?", "It fell over.")

        controller.submit("sensai chats")
        controller.submit("sensai open 1")

        assert any("why did trial 3 fail?" in e.message for e in said(log.events))
        assert any("bounce" in e.message for e in said(log.events))
        # with when each was said, for the pane to show how long ago
        assert (
            SensAIEvent("why did trial 3 fail?", question=True, sent=1_000)
            in log.events
        )
        assert SensAIEvent("It fell over.", markdown=True, sent=2_000) in log.events

        ask_and_wait(controller, "how do I plot that?")

        assert asked.histories == [["why did trial 3 fail?", "It fell over."]]
        chat = only_chat()
        assert len(chat.messages) == 4
        assert chat.messages[-1]["job"] == "/runs/bounce"

    @pytest.mark.parametrize(
        ("seconds", "ago"),
        [
            (5, "Just now"),
            (5 * 60, "5m ago  "),
            (3 * 3600, "3h ago  "),
            (2 * 86400, "2d ago  "),
        ],
    )
    def test_a_choice_starts_with_how_long_ago_and_ends_with_the_job(
        self, controller: ReloadedController, seconds: int, ago: str
    ) -> None:
        chat_store.append(
            "from-dojo",
            {
                "role": "user",
                "content": "a question",
                "ts": chat_store.now_ms() - seconds * 1000,
                "job": "/runs/bounce",
            },
            title="a question",
        )

        choices, chosen = controller.sensai_chat_choices()

        assert choices == (
            ("New chat", ""),
            (f"{ago}  a question  (bounce)", "from-dojo"),
        )
        assert chosen == ""

    def test_what_is_said_elsewhere_is_taken_in(
        self, controller: ReloadedController, asked: Asked
    ) -> None:
        ask_and_wait(controller, "how do I pause?")
        (summary,) = chat_store.page().chats
        dojo_chat(summary.id, "asked in the Dojo", "answered there")
        chat_store.set_context(summary.id, None, None)

        ask_and_wait(controller, "and step?")

        assert asked.histories[-1] == [
            "how do I pause?",
            "Use `pause`.",
            "asked in the Dojo",
            "answered there",
        ]

    def test_why_there_is_no_answer_is_saved(
        self, controller: ReloadedController, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def fail(*args: object, **kwargs: object) -> sensai.Answer:
            raise sensai.NoAnswer("the model is down")

        monkeypatch.setattr(sensai, "ask", fail)
        ask_and_wait(controller, "how do I pause?")

        chat = only_chat()
        assert saved(chat)[-1] == ("assistant", "the model is down")
        assert chat.messages[-1]["error"] is True

    def test_nothing_is_saved_while_sensai_is_off(
        self, controller: ReloadedController, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def off(*args: object, **kwargs: object) -> sensai.Answer:
            raise sensai.NotReady("SensAI is off.")

        monkeypatch.setattr(sensai, "ask", off)
        ask_and_wait(controller, "how do I pause?")

        assert chat_store.page().chats == []

    @pytest.mark.parametrize("text", ["sensai open 2", "sensai open 0"])
    def test_a_number_that_is_not_listed_opens_nothing(
        self, controller: ReloadedController, log: EventLog, asked: Asked, text: str
    ) -> None:
        dojo_chat("from-dojo", "a question", "an answer")

        controller.submit(text)

        assert any("There is no chat" in e.message for e in said(log.events))
        assert SensAIClearedEvent() not in log.events

    def test_a_question_that_starts_with_open_is_asked(
        self, controller: ReloadedController, asked: Asked
    ) -> None:
        ask_and_wait(controller, "open the viewer how?")

        assert asked.questions == ["open the viewer how?"]

    def test_an_opened_chat_can_be_summarized(
        self,
        controller: ReloadedController,
        log: EventLog,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        def compact(
            history: Sequence[ModelMessage], stop: threading.Event | None = None
        ) -> sensai.Compacted:
            assert message_texts(history) == ["a question", "an answer"]
            return sensai.Compacted(
                history=[ModelRequest(parts=[UserPromptPart("summary")])],
                context=GAUGE,
            )

        monkeypatch.setattr(sensai, "compact", compact)
        dojo_chat("from-dojo", "a question", "an answer")

        controller.submit("sensai open 1")
        controller.submit("sensai compact")
        wait_for_said(log, "Summarized the conversation so far.")

        assert only_chat().context == [{"role": "user", "content": "summary"}]


class _Settings(BaseModel):
    sensai: SensAISettings


Reply = Callable[[list[ModelMessage], AgentInfo], ModelResponse]


def streaming(function: Reply, **kwargs: Any) -> FunctionModel:
    """`function` as a model that can also stream, which `ask` asks for: each response's text comes as one piece, and its tool calls as calls. A summary request is not streamed and goes to `function`."""

    async def stream(
        messages: list[ModelMessage], info: AgentInfo
    ) -> AsyncIterator[str | DeltaToolCalls]:
        for index, part in enumerate(function(messages, info).parts):
            if isinstance(part, TextPart):
                yield part.content
            elif isinstance(part, ToolCallPart):
                yield {
                    index: DeltaToolCall(
                        name=part.tool_name, json_args=json.dumps(part.args)
                    )
                }

    return FunctionModel(function, stream_function=stream, **kwargs)


def use(
    monkeypatch: pytest.MonkeyPatch, settings: SensAISettings, model: FunctionModel
) -> None:
    monkeypatch.setattr(
        sensai, "MujocoMojoSettings", lambda: _Settings(sensai=settings)
    )
    monkeypatch.setattr(sensai, "build_fallback_model", lambda: model)


class TestAsk:
    def test_the_docs_agent_answers_and_the_model_is_named(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def reply(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
            if len(messages) == 1:
                return ModelResponse(
                    parts=[ToolCallPart("search_docs", {"query": "pause a run"})]
                )
            return ModelResponse(parts=[TextPart("Type pause.")])

        use(
            monkeypatch,
            SensAISettings(enabled=True),
            streaming(reply, model_name="m1"),
        )

        answer = sensai.ask("how do I pause?")

        assert (answer.text, answer.model, answer.compacted) == (
            "Type pause.",
            "m1",
            False,
        )
        # the model knows no window, so the gauge is measured against Harness's default
        assert answer.context.used_tokens > 0
        assert not answer.context.known_window
        # the search the answer took is not carried on with the conversation
        assert message_texts(answer.history) == ["how do I pause?", "Type pause."]

    def test_each_tool_call_is_reported_as_it_starts(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        page = "user-guides/features/reloaded/reloaded.md"

        def reply(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
            if len(messages) == 1:
                return ModelResponse(
                    parts=[ToolCallPart("search_docs", {"query": "pause a run"})]
                )
            if len(messages) == 3:
                return ModelResponse(parts=[ToolCallPart("read_docs", {"path": page})])
            return ModelResponse(parts=[TextPart("Type pause.")])

        use(monkeypatch, SensAISettings(enabled=True), streaming(reply))
        progress: list[str] = []
        texts: list[str] = []

        def on_progress(label: str) -> None:
            progress.append(label)
            # nothing of the answer is written while SensAI still looks
            assert texts == []

        sensai.ask("how do I pause?", on_text=texts.append, on_progress=on_progress)

        assert progress == [
            'Searching the docs for "pause a run"...',
            f"Reading {page}...",
        ]
        assert texts == ["Type pause."]

    def test_off_is_said_and_no_model_is_asked(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        use(
            monkeypatch,
            SensAISettings(enabled=False),
            streaming(lambda *_: pytest.fail("asked")),
        )

        with pytest.raises(sensai.NoAnswer, match=re.escape("sensai.enabled true")):
            sensai.ask("hi")

    def test_the_docs_feature_off_is_said(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        settings = SensAISettings(enabled=True, features=SensAIFeatures(docs=False))
        use(monkeypatch, settings, streaming(lambda *_: pytest.fail("asked")))

        with pytest.raises(
            sensai.NoAnswer, match=re.escape("sensai.features.docs true")
        ):
            sensai.ask("hi")

    def test_running_out_of_requests_names_the_setting(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def loop(_messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
            return ModelResponse(parts=[ToolCallPart("search_docs", {"query": "x"})])

        use(
            monkeypatch,
            SensAISettings(enabled=True, max_requests=2),
            streaming(loop),
        )

        with pytest.raises(
            sensai.NoAnswer, match=r"after 2 model requests.*sensai\.max_requests"
        ):
            sensai.ask("hi")

    def test_the_conversation_so_far_is_sent_with_the_question(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The docs agent's instructions go with it too: pydantic-ai leaves a system prompt out of a run that has history."""
        sent: list[list[ModelMessage]] = []

        def reply(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
            sent.append(messages)
            return ModelResponse(parts=[TextPart("Type step.")])

        use(monkeypatch, SensAISettings(enabled=True), streaming(reply))

        sensai.ask("and step?", exchange("how do I pause?", "Type pause."))

        messages = sent[0]
        prompts = [
            part.content
            for message in messages
            if isinstance(message, ModelRequest)
            for part in message.parts
            if isinstance(part, UserPromptPart)
        ]
        replies = [
            part.content
            for message in messages
            if isinstance(message, ModelResponse)
            for part in message.parts
            if isinstance(part, TextPart)
        ]
        assert prompts == ["how do I pause?", "and step?"]
        assert replies == ["Type pause."]
        last = messages[-1]
        assert isinstance(last, ModelRequest)
        assert "docs agent of SensAI" in (last.instructions or "")

    @staticmethod
    def summarizing(sent: list[str], window: int = 400) -> FunctionModel:
        """A model with a context window of `window` tokens, which answers a summary request with "summary" (and records it) and anything else with "Type step."."""

        def reply(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
            last = messages[-1]
            asked_for = last.instructions if isinstance(last, ModelRequest) else None
            if asked_for and "summarization" in asked_for:
                sent.append("summary")
                return ModelResponse(parts=[TextPart("summary")])
            sent.append("answer")
            return ModelResponse(parts=[TextPart("Type step.")])

        return streaming(reply, profile=ModelProfile(context_window=window))

    def test_a_conversation_that_fills_the_context_window_is_summarized_first(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        sent: list[str] = []
        use(
            monkeypatch,
            SensAISettings(enabled=True, compact_at=0.5),
            self.summarizing(sent),
        )
        history = [
            message
            for number in range(12)
            for message in exchange(
                f"question {number} " + "word " * 20, f"answer {number}"
            )
        ]

        answer = sensai.ask("and step?", history)

        assert sent == ["summary", "answer"]
        assert answer.compacted
        texts = message_texts(answer.history)
        assert "summary" in texts
        assert texts[-2:] == ["and step?", "Type step."]
        assert len(answer.history) < len(history)
        # measured against the model's own window, and smaller than before the summary
        assert (answer.context.window_tokens, answer.context.known_window) == (
            400,
            True,
        )
        assert answer.context.fraction < context_gauge(history, 400).fraction

    def test_a_context_window_set_on_the_model_entry_is_what_the_conversation_must_fit(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The model knows no window of its own (as with most Ollama models), so without the entry's it would be measured against Harness's 200K default and never summarized."""
        sent: list[str] = []

        def reply(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
            last = messages[-1]
            asked_for = last.instructions if isinstance(last, ModelRequest) else None
            sent.append(
                "summary" if asked_for and "summarization" in asked_for else "answer"
            )
            return ModelResponse(parts=[TextPart(sent[-1])])

        entry = SensAIModelEntry(
            provider=ModelProvider.OLLAMA,
            model_name="llama3.1",
            base_url="http://localhost:11434/v1",
            context_window=400,
        )
        use(
            monkeypatch,
            SensAISettings(enabled=True, compact_at=0.5, models=[entry]),
            streaming(reply),
        )
        history = [
            message
            for number in range(12)
            for message in exchange(
                f"question {number} " + "word " * 20, f"answer {number}"
            )
        ]

        answer = sensai.ask("and step?", history)

        assert sent == ["summary", "answer"]
        assert answer.compacted

    def test_what_goes_with_every_request_counts_toward_the_summary(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The conversation and the docs agent's instructions (about 1,800 tokens, which the estimate of a request's text does count) are under half of a 6,000-token window, but the provider counted 4,000 for the request the last answer came from, the tool definitions included, which no estimate of text sees."""

        def ask_after(usage: RequestUsage) -> list[str]:
            sent: list[str] = []
            use(
                monkeypatch,
                SensAISettings(enabled=True, compact_at=0.5),
                self.summarizing(sent, window=6_000),
            )
            # more than the latest ten messages a summary keeps, so there is something to summarize
            history = [
                *[
                    message
                    for number in range(6)
                    for message in exchange(f"question {number}", f"answer {number}")
                ],
                ModelRequest(parts=[UserPromptPart("how do I pause?")]),
                ModelResponse(parts=[TextPart("Type pause.")], usage=usage),
            ]
            sensai.ask("and step?", history)
            return sent

        assert ask_after(RequestUsage(input_tokens=4_000, output_tokens=5)) == [
            "summary",
            "answer",
        ]
        # the same conversation with no count of what goes with it is not summarized
        assert ask_after(RequestUsage()) == ["answer"]

    def test_the_last_answer_carries_the_providers_count_and_the_gauge_reads_it(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        sent: list[str] = []
        use(monkeypatch, SensAISettings(enabled=True), self.summarizing(sent))

        answer = sensai.ask("how do I pause?")

        last = answer.history[-1]
        assert isinstance(last, ModelResponse)
        assert last.usage.input_tokens > 0
        assert answer.context.used_tokens >= last.usage.input_tokens

    def test_a_short_conversation_is_not_summarized(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        sent: list[str] = []
        use(
            monkeypatch,
            SensAISettings(enabled=True, compact_at=0.9),
            self.summarizing(sent),
        )

        answer = sensai.ask("and step?", exchange("how do I pause?", "Type pause."))

        assert sent == ["answer"]
        assert not answer.compacted

    def test_compact_summarizes_all_but_the_first_and_latest_questions(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        sent: list[str] = []
        use(monkeypatch, SensAISettings(enabled=True), self.summarizing(sent))
        history = [
            message
            for number in range(4)
            for message in exchange(f"question {number}", f"answer {number}")
        ]

        compacted = sensai.compact(history)

        assert sent == ["summary"]
        assert compacted.context.window_tokens == 400
        texts = message_texts(compacted.history)
        assert texts[0] == "question 0"
        assert "summary" in texts
        assert texts[-2:] == ["question 3", "answer 3"]
        assert "question 1" not in texts

    def test_the_answer_is_handed_over_as_it_is_written(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        async def stream(
            _messages: list[ModelMessage], _info: AgentInfo
        ) -> AsyncIterator[str]:
            yield "Type "
            yield "pause."

        use(
            monkeypatch,
            SensAISettings(enabled=True),
            FunctionModel(stream_function=stream),
        )
        pieces: list[str] = []

        answer = sensai.ask("how do I pause?", on_text=pieces.append)

        assert pieces == ["Type ", "pause."]
        assert answer.text == "Type pause."

    def test_what_was_written_before_a_failure_is_in_its_reason(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        async def stream(
            _messages: list[ModelMessage], _info: AgentInfo
        ) -> AsyncIterator[str]:
            yield "Type pau"
            raise RuntimeError("503 overloaded")

        use(
            monkeypatch,
            SensAISettings(enabled=True),
            FunctionModel(stream_function=stream),
        )

        with pytest.raises(sensai.NoAnswer) as raised:
            sensai.ask("how do I pause?")

        assert "503 overloaded" in str(raised.value)
        assert "What the model had written:\n\nType pau" in str(raised.value)

    def test_setting_stop_ends_the_wait_for_the_model(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        stop = threading.Event()
        cancelled = threading.Event()

        async def stream(
            _messages: list[ModelMessage], _info: AgentInfo
        ) -> AsyncIterator[str]:
            yield "Type "
            try:
                await asyncio.sleep(30)
            finally:
                cancelled.set()

        use(
            monkeypatch,
            SensAISettings(enabled=True),
            FunctionModel(stream_function=stream),
        )

        with pytest.raises(sensai.Stopped) as raised:
            sensai.ask("how do I pause?", on_text=lambda _: stop.set(), stop=stop)

        assert raised.value.written == "Type "
        assert cancelled.is_set()

    def test_a_summary_asked_to_stop_is_not_made(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        sent: list[str] = []
        use(monkeypatch, SensAISettings(enabled=True), self.summarizing(sent))
        stop = threading.Event()
        stop.set()
        history = [
            message
            for number in range(4)
            for message in exchange(f"question {number}", f"answer {number}")
        ]

        with pytest.raises(sensai.Stopped):
            sensai.compact(history, stop=stop)

        assert sent == []

    def test_a_model_that_fails_is_reported_in_one_line(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def fail(_messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
            raise RuntimeError("503 overloaded")

        use(monkeypatch, SensAISettings(enabled=True), streaming(fail))

        with pytest.raises(
            sensai.NoAnswer, match=r"No answer from the model\.\n\n503 overloaded"
        ):
            sensai.ask("hi")


class TestProgressLabel:
    """What the user is told SensAI is doing, a line per tool call of the docs agent."""

    def test_every_tool_of_the_docs_agent_has_one(self) -> None:
        tools = [
            name
            for toolset in docs_agent.toolsets
            if isinstance(toolset, FunctionToolset)
            for name in toolset.tools
        ]

        assert tools
        assert all(progress_label(name, {}) is not None for name in tools)

    @pytest.mark.parametrize(
        ("name", "args", "expected"),
        [
            ("search_docs", {"query": "pause"}, 'Searching the docs for "pause"...'),
            ("read_docs", {"path": "a/b.md"}, "Reading a/b.md..."),
            (
                "read_docs",
                {"path": "a/b.md", "section": "Pausing"},
                'Reading "Pausing" in a/b.md...',
            ),
            ("read_settings", {}, "Listing the settings..."),
            (
                "search_api",
                {"query": "accelerometer"},
                'Searching the Python API for "accelerometer"...',
            ),
            (
                "read_api",
                {"name": "mojo.Body"},
                "Reading mojo.Body in the Python API...",
            ),
            (
                "read_settings",
                {"section": "sensai"},
                'Looking up "sensai" in the settings...',
            ),
            ("get_job_summary", {}, None),
        ],
    )
    def test_it_says_what_the_call_reads(
        self, name: str, args: dict[str, str], expected: str | None
    ) -> None:
        assert progress_label(name, args) == expected
