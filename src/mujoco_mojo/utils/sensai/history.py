# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""The conversation a saved chat is continued from, as it is kept and as pydantic-ai reads it. The Dojo and Reloaded share it, so either can continue the other's chat."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Literal

from pydantic import BaseModel, ValidationError
from pydantic_ai.messages import (
    CompactionPart,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    UserPromptPart,
)
from pydantic_ai.usage import RequestUsage

from mujoco_mojo.utils import chat_store
from mujoco_mojo.utils.log import get_logger
from mujoco_mojo.utils.sensai.compaction import ContextGauge

logger = get_logger(__name__)

# how many messages a chat with no kept conversation is continued from
_LATEST = 20


class HistoryEntry(BaseModel):
    """A single prior turn in the conversation, or a summary of earlier ones."""

    role: Literal["user", "assistant", "summary"]
    """Who the entry is from, or that it is a summary."""
    content: str
    """The entry's text."""
    input_tokens: int | None = None
    """On the answer that carries it, the provider's count of the context up to it, instructions and tool definitions included (see `anchored`), which is how the context is measured from it."""
    output_tokens: int | None = None
    """The tokens of the answer, as the provider counted them."""
    instructions: str | None = None
    """On the latest question only, the instructions it was sent with, which that count includes: the estimate of the next request swaps them for the new ones and does not add them on top."""


class ContextReading(BaseModel):
    """How full the context window is with a chat's conversation, for the chat to show."""

    fraction: float
    """The share of the window the conversation takes up."""
    estimated: bool
    """Whether the window is a guess, for a model whose window is not known."""

    @classmethod
    def of(cls, gauge: ContextGauge) -> ContextReading:
        """The reading of a context gauge."""
        return cls(fraction=gauge.fraction, estimated=not gauge.known_window)


def kept_history(chat: chat_store.Chat | None) -> list[HistoryEntry]:
    """The conversation the next message carries: the one kept from the last reply, or else the latest messages.

    Returns:
        The entries, oldest first.

    """
    if chat is None:
        return []
    if chat.context:
        try:
            return [HistoryEntry.model_validate(entry) for entry in chat.context]
        except ValidationError:
            logger.warning("A chat's saved conversation could not be read.")
    return [
        HistoryEntry(role=m["role"], content=m["content"])
        for m in chat.messages[-_LATEST:]
        if m.get("role") in ("user", "assistant") and isinstance(m.get("content"), str)
    ]


def to_model_messages(history: list[HistoryEntry]) -> list[ModelMessage]:
    """Converts role/content entries to pydantic-ai messages. A summary is a `CompactionPart`, which a model with no compaction of its own is sent as text.

    Returns:
        The messages.

    """
    messages: list[ModelMessage] = []
    for entry in history:
        if entry.role == "user":
            messages.append(
                ModelRequest(
                    parts=[UserPromptPart(content=entry.content)],
                    instructions=entry.instructions,
                )
            )
        elif entry.role == "summary":
            messages.append(ModelRequest(parts=[CompactionPart(content=entry.content)]))
        elif entry.input_tokens:
            usage = RequestUsage(
                input_tokens=entry.input_tokens, output_tokens=entry.output_tokens or 0
            )
            messages.append(
                ModelResponse(parts=[TextPart(content=entry.content)], usage=usage)
            )
        else:
            messages.append(ModelResponse(parts=[TextPart(content=entry.content)]))
    return messages


def to_history(conversation: Sequence[ModelMessage]) -> list[HistoryEntry]:
    """A conversation (from `conversation_only`) as the role/content entries that are kept with its chat.

    Returns:
        The entries.

    """
    entries: list[HistoryEntry] = []
    for message in conversation:
        start = len(entries)
        for part in message.parts:
            if isinstance(part, CompactionPart):
                entries.append(HistoryEntry(role="summary", content=part.content or ""))
            elif isinstance(part, UserPromptPart):
                content = (
                    part.content if isinstance(part.content, str) else str(part.content)
                )
                entries.append(HistoryEntry(role="user", content=content))
            elif isinstance(part, TextPart):
                entries.append(HistoryEntry(role="assistant", content=part.content))
        question = next((e for e in entries[start:] if e.role == "user"), None)
        if isinstance(message, ModelRequest) and message.instructions and question:
            # only the latest instructions count, so only the latest are kept
            for entry in entries[:start]:
                entry.instructions = None
            question.instructions = message.instructions
        # a provider count goes on the answer it came with, on its last part
        if (
            isinstance(message, ModelResponse)
            and message.usage.input_tokens
            and entries
            and entries[-1].role == "assistant"
        ):
            entries[-1].input_tokens = message.usage.input_tokens
            entries[-1].output_tokens = message.usage.output_tokens
    return entries


def keep(
    chat_id: str, conversation: Sequence[ModelMessage], gauge: ContextGauge
) -> None:
    """Saves the conversation (from `conversation_only`) that a chat is continued from, and how full the context is with it."""
    chat_store.set_context(
        chat_id,
        dumped(to_history(conversation)),
        ContextReading.of(gauge).model_dump(),
    )


def dumped(history: list[HistoryEntry]) -> list[dict[str, Any]]:
    """The entries as they are written to a chat.

    Returns:
        One dictionary an entry, without what it does not have.

    """
    return [entry.model_dump(exclude_none=True) for entry in history]
