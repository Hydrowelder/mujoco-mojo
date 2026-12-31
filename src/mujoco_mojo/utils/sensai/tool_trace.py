# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""A record of the tool calls made while SensAI answers one message, so the chat can show how it got to its reply."""

from __future__ import annotations

from collections.abc import AsyncIterable, AsyncIterator, Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any, Literal

from pydantic import BaseModel
from pydantic_ai import RunContext
from pydantic_ai.messages import (
    AgentStreamEvent,
    FunctionToolCallEvent,
    FunctionToolResultEvent,
    ToolReturnPart,
)

ARGS_LENGTH = 2000
"""The most characters of a call's arguments kept for the chat."""

RESULT_LENGTH = 4000
"""The most characters of a call's result kept for the chat. A job report or the column list can be many times that, and the chat saves every reply with its calls, so it is not kept whole."""

CHAT_AGENT = "chat"
"""The `agent` of a call the chat agent made itself, which is a hand-off to a specialist. A specialist's own calls carry the specialist's route (`job_status`, `plot_config`, ...)."""

ToolStatus = Literal["running", "ok", "rejected", "failed"]
"""How a call went: still running, returned a result, turned away by the tool with a reason the model was told (a refused plot edit, bad arguments), or no result (the tool raised or was denied, the specialist gave up, or the message hit its request limit)."""


class ToolCallRecord(BaseModel):
    """One tool call, as the chat shows it."""

    id: int
    """Its place in the message, from 1, in the order the calls started."""

    name: str
    """The tool's name, such as `edit_plot_config`."""

    agent: str
    """Who called it: `chat` for a hand-off, else the specialist's route."""

    args: str
    """The arguments the model sent, as JSON, cut to `ARGS_LENGTH`."""

    status: ToolStatus = "running"
    """How the call ended, or that it is still running."""

    result: str | None = None
    """What the tool returned, or why it was refused, cut to `RESULT_LENGTH`. None while it runs and when it never returned."""


Emit = Callable[[str, dict[str, Any]], Awaitable[None]]
"""Sends one event to the chat as it happens, by name and payload."""

EventHandler = Callable[
    [RunContext[Any], AsyncIterable[AgentStreamEvent]], Awaitable[None]
]
"""An `event_stream_handler` that fits the run of any agent, whatever its deps, since it does not read them."""


def _cut(text: str, limit: int) -> str:
    """The text with its lines as they are, cut to `limit` characters with `...` when it is longer."""
    text = text.strip()
    return text if len(text) <= limit else f"{text[: limit - 3].rstrip()}..."


@dataclass
class ToolTrace:
    """The tool calls one chat message made, from the chat agent and from every specialist it handed the request to.

    Each agent's run gets a handler from `handler` (the chat agent's own goes through `tap`), which records a call when it starts and its outcome when it ends, and tells `emit` so the chat can show each one live. `calls` is the whole list once the message is done.
    """

    emit: Emit | None = None
    """Called with `tool_start` as a call begins and `tool_end` as it finishes, or None to only record."""

    calls: list[ToolCallRecord] = field(default_factory=list)
    """Every call so far, in the order it started."""

    _running: dict[tuple[str, str], ToolCallRecord] = field(
        default_factory=dict, init=False, repr=False
    )

    async def tap(
        self, agent: str, events: AsyncIterable[AgentStreamEvent]
    ) -> AsyncIterator[AgentStreamEvent]:
        """Records the tool calls in `events` as they pass and gives every event on, unchanged, so a caller that reads the events for something else can use it in place of `events`."""
        async for event in events:
            await self._record(agent, event)
            yield event

    def handler(self, agent: str) -> EventHandler:
        """An `event_stream_handler` for the run of `agent` that records its tool calls and does nothing else."""

        async def record(
            _: RunContext[Any], events: AsyncIterable[AgentStreamEvent]
        ) -> None:
            async for _event in self.tap(agent, events):
                pass

        return record

    def finish(self) -> None:
        """Marks every call that never returned as failed. Call it when the message is over, since a specialist that gave up or a message that ran out of requests leaves its call open."""
        for record in self._running.values():
            record.status = "failed"
        self._running.clear()

    async def _record(self, agent: str, event: AgentStreamEvent) -> None:
        if isinstance(event, FunctionToolCallEvent):
            record = ToolCallRecord(
                id=len(self.calls) + 1,
                name=event.part.tool_name,
                agent=agent,
                args=_cut(event.part.args_as_json_str(), ARGS_LENGTH),
            )
            self.calls.append(record)
            self._running[agent, event.part.tool_call_id] = record
            await self._send("tool_start", record.model_dump())
        elif isinstance(event, FunctionToolResultEvent):
            record = self._running.pop((agent, event.tool_call_id), None)
            if record is None:
                return
            part = event.part
            if not isinstance(part, ToolReturnPart):
                return
            match part.outcome:
                case "success":
                    record.status = "ok"
                case "retried":
                    record.status = "rejected"
                case _:
                    record.status = "failed"
            # the content as the tool gave it: the model's copy of a refusal is wrapped in {"error": ...}
            text = part.model_response_str(wrap_if_error=False)
            record.result = _cut(text, RESULT_LENGTH)
            await self._send(
                "tool_end",
                {"id": record.id, "status": record.status, "result": record.result},
            )

    async def _send(self, event: str, payload: dict[str, Any]) -> None:
        if self.emit is not None:
            await self.emit(event, payload)
