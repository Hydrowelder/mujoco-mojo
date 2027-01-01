# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""SensAI's saved chats in the user's data folder, and the one place that reads or writes them. Needs nothing of pydantic-ai.

Each chat is a log, `<id>.jsonl`, with one message on each line that is only ever added to, and `<id>.meta.json` beside it for what changes.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import tempfile
import threading
import time
from collections.abc import Callable, Generator
from pathlib import Path
from typing import Any

from filelock import FileLock
from pydantic import AliasChoices, BaseModel, Field, ValidationError

from mujoco_mojo.meta import SENSAI_DIR

ID_PATTERN = r"^[A-Za-z0-9_-]{1,64}$"
"""What a chat's id may be. It names the chat's files, so nothing that could leave the folder is allowed."""

PAGE = 50
"""How many chats one page of the list holds."""

MESSAGES = 20
"""How many of a chat's messages one read gives, plus what it takes to start at a question."""

_TITLE_LENGTH = 80

# how much of a log is read at a time from its end
_CHUNK = 64 * 1024

# routes run in a thread pool, and `_writing` takes this ahead of the file lock
_lock = threading.Lock()
_busy: set[str] = set()


class Mark(BaseModel):
    """What the browser did with a reply, which is only known once the reply is written."""

    lab_update: dict[str, Any] | None = None
    """The lab as it went into its tab."""
    moves_done: list[int] = Field(default_factory=list)
    """The places in `lab_moves` of the moves that were made."""


class Meta(BaseModel):
    """What of a chat changes, kept beside its log."""

    title: str
    """The chat's title."""
    auto_titled: bool = Field(
        default=True,
        validation_alias=AliasChoices("autoTitled", "auto_titled"),
        serialization_alias="autoTitled",
    )
    """False once the user named it."""
    created: int = 0
    """When the chat was started, in milliseconds since the epoch."""
    context: list[dict[str, Any]] | None = None
    """The conversation SensAI goes on from, or None for the latest messages."""
    context_usage: dict[str, Any] | None = Field(
        default=None,
        validation_alias=AliasChoices("contextUsage", "context_usage"),
        serialization_alias="contextUsage",
    )
    """How full the context window is with `context`."""
    marks: dict[int, Mark] = Field(default_factory=dict)
    """What the browser did with each reply, by message number."""


class Chat(Meta):
    """One chat."""

    messages: list[dict[str, Any]] = Field(default_factory=list)
    """The messages that were read, oldest first, each with its `number`."""
    older: bool = False
    """Whether the chat has messages from before these."""


class ChatSummary(BaseModel):
    """A chat without its messages."""

    id: str
    """The chat's id."""
    title: str
    """The chat's title."""
    job: str
    """The working directory its latest question was about."""
    updated: int
    """When its latest message was written, in milliseconds since the epoch."""
    messages: int
    """How many messages it has."""


class ChatPage(BaseModel):
    """Part of the list of chats."""

    chats: list[ChatSummary]
    """The chats, the latest spoken in first."""
    older: str | None = None
    """What to ask for the chats after these with, or None when there are no more."""


class DamagedChat(Exception):
    """A chat's file is there and cannot be read."""


def now_ms() -> int:
    """The time in milliseconds since the epoch, which is how messages are stamped."""
    return time.time_ns() // 1_000_000


def title_of(question: str) -> str:
    """The title a chat takes from its first question."""
    text = " ".join(question.split())
    return (
        text
        if len(text) <= _TITLE_LENGTH
        else text[: _TITLE_LENGTH - 1].rstrip() + "\u2026"
    )


def is_busy(chat_id: str) -> bool:
    """Whether a request for the chat is running in this process."""
    return chat_id in _busy


@contextlib.contextmanager
def claimed(chat_id: str) -> Generator[bool]:
    """Holds the chat for one request, so that two cannot interleave their messages.

    Yields:
        False when another request holds it.

    """
    with _lock:
        mine = chat_id not in _busy
        _busy.add(chat_id)
    try:
        yield mine
    finally:
        if mine:
            _busy.discard(chat_id)


def _log(chat_id: str) -> Path:
    return SENSAI_DIR / f"{chat_id}.jsonl"


def _meta_path(chat_id: str) -> Path:
    return SENSAI_DIR / f"{chat_id}.meta.json"


@contextlib.contextmanager
def _writing() -> Generator[None]:
    """Held for a read and the write that follows it, against other threads and other processes."""
    SENSAI_DIR.mkdir(parents=True, exist_ok=True)
    with _lock, FileLock(SENSAI_DIR / ".lock"):
        yield


def _replace(path: Path, data: bytes) -> None:
    # written beside it and moved into place, so a reader never sees half a file
    with tempfile.NamedTemporaryFile(
        dir=path.parent, suffix=".tmp", delete=False
    ) as partial:
        partial.write(data)
    Path(partial.name).replace(path)


def _line(message: dict[str, Any]) -> bytes:
    text = json.dumps(message, ensure_ascii=False, separators=(",", ":"))
    return f"{text}\n".encode()


def _parsed(line: bytes) -> dict[str, Any] | None:
    """The message on a line, or None for one that holds none, such as half of one a crash left."""
    try:
        message = json.loads(line)
    except ValueError:
        return None
    if isinstance(message, dict) and isinstance(message.get("number"), int):
        return message
    return None


def _lines_from_end(path: Path) -> Generator[bytes]:
    with path.open("rb") as log:
        left = log.seek(0, os.SEEK_END)
        held = b""
        while left > 0:
            size = min(_CHUNK, left)
            left -= size
            log.seek(left)
            # the first part may go on before what has been read
            held, *whole = (log.read(size) + held).split(b"\n")
            yield from reversed(whole)
        yield held


def _last(chat_id: str) -> dict[str, Any] | None:
    for line in _lines_from_end(_log(chat_id)):
        if (message := _parsed(line)) is not None:
            return message
    return None


def _messages(
    chat_id: str, before: int | None, since: int | None
) -> tuple[list[dict[str, Any]], bool]:
    """The messages asked for, oldest first, and whether there are any before them. The log is read from its end, so a read takes as long as it reaches back and not as long as the chat is."""
    found: list[dict[str, Any]] = []
    older = parsed = garbled = False
    for line in _lines_from_end(_log(chat_id)):
        if (message := _parsed(line)) is None:
            garbled = garbled or bool(line.strip())
            continue
        parsed = True
        number = message["number"]
        if before is not None and number >= before:
            continue
        if since is not None:
            older = number < since
        else:
            # a page does not start partway through an exchange
            older = len(found) >= MESSAGES and found[-1].get("role") == "user"
        if older:
            break
        found.append(message)
    if garbled and not parsed:
        raise DamagedChat(chat_id)
    return found[::-1], older


def _extend(chat_id: str, line: bytes) -> None:
    with _log(chat_id).open("a+b") as log:
        if log.seek(0, os.SEEK_END):
            log.seek(-1, os.SEEK_END)
            # half a line would otherwise take this one with it
            if log.read(1) != b"\n":
                line = b"\n" + line
        log.write(line)


def _read_meta(chat_id: str) -> Meta:
    """The chat's meta file, or a title from its first message when that file is lost."""
    try:
        return Meta.model_validate_json(_meta_path(chat_id).read_bytes())
    except (FileNotFoundError, ValidationError):
        pass
    except OSError as exc:
        raise DamagedChat(chat_id) from exc
    with _log(chat_id).open("rb") as log:
        first = next((m for line in log if (m := _parsed(line)) is not None), None)
    return Meta(title=title_of(str(first.get("content", ""))) if first else "Chat")


def _write_meta(chat_id: str, meta: Meta) -> None:
    data = meta.model_dump_json(by_alias=True, exclude_none=True)
    _replace(_meta_path(chat_id), data.encode())


def _marked(chat: Chat) -> Chat:
    """Puts what the browser did with each reply onto its message."""
    for message in chat.messages:
        mark = chat.marks.get(message["number"])
        if mark is None:
            continue
        if mark.lab_update is not None:
            message["lab_update"] = mark.lab_update
        moves = message.get("lab_moves", [])
        for place in mark.moves_done:
            if 0 <= place < len(moves):
                moves[place]["done"] = True
    return chat


def get(
    chat_id: str, *, before: int | None = None, since: int | None = None
) -> Chat | None:
    """The chat with its latest messages, and the browser's marks put onto them.

    Args:
        chat_id: the chat.
        before: give the messages that come before this number instead of the latest.
        since: give every message from this number on, however many there are.

    Returns:
        The chat, or None if there is none.

    Raises:
        DamagedChat: its file cannot be read.

    """
    try:
        messages, older = _messages(chat_id, before, since)
        meta = _read_meta(chat_id)
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise DamagedChat(chat_id) from exc
    return _marked(Chat(**meta.model_dump(), messages=messages, older=older))


def _summary(chat_id: str, written_ns: int) -> ChatSummary | None:
    try:
        last = _last(chat_id)
        if last is None:
            return None
        title = _read_meta(chat_id).title
    except (DamagedChat, OSError):
        return None
    ts = last.get("ts")
    return ChatSummary(
        id=chat_id,
        title=title,
        job=str(last.get("job") or ""),
        updated=int(ts) if isinstance(ts, int | float) else written_ns // 1_000_000,
        messages=last["number"],
    )


def _logs() -> list[tuple[int, str]]:
    """Every log as (when it was written, id), the latest first."""
    found: list[tuple[int, str]] = []
    for path in SENSAI_DIR.glob("*.jsonl"):
        if re.fullmatch(ID_PATTERN, path.stem):
            with contextlib.suppress(OSError):
                found.append((path.stat().st_mtime_ns, path.stem))
    return sorted(found, reverse=True)


def page(before: str | None = None, limit: int = PAGE) -> ChatPage:
    """The chats, the latest spoken in first. Only the ones returned are read.

    Args:
        before: the `older` of the page before, for the chats after it.
        limit: how many to give.

    Returns:
        The chats of this page, and where the next one starts.

    """
    logs = _logs()
    if before:
        # by time and id, since a count would shift as chats are spoken in
        written, _, last_id = before.partition(":")
        logs = [log for log in logs if log < (int(written), last_id)]
    chats: list[ChatSummary] = []
    read = 0
    for read, (written_ns, chat_id) in enumerate(logs, 1):
        if summary := _summary(chat_id, written_ns):
            chats.append(summary)
        if len(chats) == limit:
            break
    older = f"{logs[read - 1][0]}:{logs[read - 1][1]}" if read < len(logs) else None
    return ChatPage(chats=chats, older=older)


def append(
    chat_id: str,
    message: dict[str, Any],
    *,
    title: str | None = None,
    auto_titled: bool = True,
) -> int | None:
    """Adds a message to a chat, creating the chat under `title` when it is new. A message with no `job` takes the one before it.

    Returns:
        The message's number, or None for a chat that is not there and was given no title, such as a reply to one deleted meanwhile.

    """
    with _writing():
        last = None
        if _log(chat_id).exists():
            last = _last(chat_id)
        elif title is None:
            return None
        else:
            meta = Meta(title=title, auto_titled=auto_titled, created=now_ms())
            _write_meta(chat_id, meta)
        number = int(last["number"]) + 1 if last else 1
        kept = {**message, "number": number}
        if not kept.get("job") and last and last.get("job"):
            kept["job"] = last["job"]
        _extend(chat_id, _line(kept))
    return number


def _change(chat_id: str, change: Callable[[Meta], None]) -> bool:
    with _writing():
        if not _log(chat_id).exists():
            return False
        meta = _read_meta(chat_id)
        change(meta)
        _write_meta(chat_id, meta)
    return True


def set_context(
    chat_id: str,
    context: list[dict[str, Any]] | None,
    usage: dict[str, Any] | None,
) -> None:
    """Replaces the conversation SensAI goes on from."""

    def change(meta: Meta) -> None:
        meta.context, meta.context_usage = context, usage

    _change(chat_id, change)


def rename(chat_id: str, title: str) -> bool:
    """Gives a chat the user's own title. False when there is no such chat."""

    def change(meta: Meta) -> None:
        meta.title, meta.auto_titled = title, False

    return _change(chat_id, change)


def mark(chat_id: str, number: int, done: Mark) -> bool:
    """Records what the browser did with the reply of that number, which may not be written yet. False when there is no such chat."""

    def change(meta: Meta) -> None:
        held = meta.marks.setdefault(number, Mark())
        if done.lab_update is not None:
            held.lab_update = done.lab_update
        held.moves_done = sorted({*held.moves_done, *done.moves_done})

    return _change(chat_id, change)


def delete(chat_id: str) -> None:
    """Deletes a chat. One already gone is not an error."""
    with _writing():
        for path in (_log(chat_id), _meta_path(chat_id)):
            path.unlink(missing_ok=True)
