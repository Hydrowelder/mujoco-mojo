# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""The Dojo's SensAI chats, saved as one JSON file each in the user's data folder so they can be reopened from any job, and the rule for who may use SensAI. Needs nothing of pydantic-ai."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi import Path as PathParam
from pydantic import BaseModel, ConfigDict, ValidationError

import mujoco_mojo.utils.layers.dojo.shared as shared
from mujoco_mojo.meta import SENSAI_DIR

ID_PATTERN = r"^[A-Za-z0-9_-]{1,64}$"
"""What a chat's id may be. It names the chat's file, so nothing that could leave the folder is allowed."""


def require_localhost(request: Request) -> None:
    """Refuses a request from another machine: a chat spends the owner's API key, and the saved ones are the owner's."""
    if not shared.is_localhost(request):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="SensAI can only be used from the machine running Dojo.",
        )


router = APIRouter(prefix="/chats", dependencies=[Depends(require_localhost)])

ChatId = Annotated[str, PathParam(pattern=ID_PATTERN)]


class SavedChat(BaseModel):
    """One chat as the browser keeps it. Only what the server reads is declared, and the rest is saved as it was sent."""

    model_config = ConfigDict(extra="allow")

    title: str
    """The chat's title."""
    messages: list[dict[str, Any]]
    """The chat's messages."""
    open: bool = True
    """Whether the chat is open as a tab."""
    job: str = ""
    """The workdir of the job its latest question was asked about."""


class ChatSummary(BaseModel):
    """A saved chat without its messages."""

    id: str
    """The chat's id."""
    title: str
    """The chat's title."""
    open: bool
    """Whether the chat is open as a tab."""
    job: str
    """The working directory its latest question was about."""
    updated: int
    """When its latest message was written, in milliseconds since the epoch."""
    messages: int
    """How many messages it has."""


class ChatList(BaseModel):
    """The saved chats."""

    chats: list[ChatSummary]
    """One summary for each saved chat."""


def _read(path: Path) -> SavedChat | None:
    """The chat saved in `path`, or None if it cannot be read or is not one."""
    try:
        return SavedChat.model_validate_json(path.read_bytes())
    except (OSError, ValidationError):
        return None


def _last_said(chat: SavedChat, path: Path) -> int:
    """When the chat's latest message was written, or else when its file was."""
    # the file is also rewritten by closing or reopening the chat, which is not using it
    times = [m["ts"] for m in chat.messages if isinstance(m.get("ts"), int | float)]
    return int(max(times, default=path.stat().st_mtime * 1000))


@router.get("")
def list_chats() -> ChatList:
    """Every saved chat, the latest spoken in first."""
    chats = []
    for path in SENSAI_DIR.glob("*.json"):
        chat = _read(path)
        if chat is None:
            continue
        chats.append(
            ChatSummary(
                id=path.stem,
                title=chat.title,
                open=chat.open,
                job=chat.job,
                updated=_last_said(chat, path),
                messages=len(chat.messages),
            )
        )
    return ChatList(chats=sorted(chats, key=lambda c: c.updated, reverse=True))


@router.get("/{chat_id}")
def get_chat(chat_id: ChatId) -> SavedChat:
    """One saved chat."""
    chat = _read(SENSAI_DIR / f"{chat_id}.json")
    if chat is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="No such chat."
        )
    return chat


@router.put("/{chat_id}", status_code=status.HTTP_204_NO_CONTENT)
def put_chat(chat_id: ChatId, body: SavedChat) -> None:
    """Saves a chat. An unchanged one is not written again."""
    SENSAI_DIR.mkdir(parents=True, exist_ok=True)
    path = SENSAI_DIR / f"{chat_id}.json"
    text = json.dumps(body.model_dump(mode="json"), indent=2, ensure_ascii=False)
    if path.exists() and path.read_text(encoding="utf-8") == text:
        return
    # written beside it and moved into place, so a reader never sees half a file
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=SENSAI_DIR, suffix=".tmp", delete=False
    ) as partial:
        partial.write(text)
    Path(partial.name).replace(path)


@router.delete("/{chat_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_chat(chat_id: ChatId) -> None:
    """Deletes a saved chat. One already gone is not an error."""
    (SENSAI_DIR / f"{chat_id}.json").unlink(missing_ok=True)
