# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""The routes for the Dojo's saved SensAI chats, and the rule for who may use SensAI. Messages are written by the routes that run the agents, so there is none here to add one. Needs nothing of pydantic-ai."""

from __future__ import annotations

from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from fastapi import Path as PathParam
from pydantic import BaseModel, Field

import mujoco_mojo.utils.layers.dojo.shared as shared
from mujoco_mojo.utils import chat_store


def require_localhost(request: Request) -> None:
    """Refuses a request from another machine: a chat spends the owner's API key, and the saved ones are the owner's."""
    if not shared.is_localhost(request):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="SensAI can only be used from the machine running Dojo.",
        )


router = APIRouter(prefix="/chats", dependencies=[Depends(require_localhost)])

ChatId = Annotated[str, PathParam(pattern=chat_store.ID_PATTERN)]

_NO_CHAT = HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="No such chat.")


class Rename(BaseModel):
    """A new name for a chat."""

    title: str = Field(min_length=1)
    """The user's title for it."""


class Done(chat_store.Mark):
    """What the browser did with one reply."""

    number: int = Field(ge=1)
    """The reply's number in the chat."""


@router.get("")
def list_chats(
    before: Annotated[
        str | None, Query(pattern=r"^\d{1,20}:[A-Za-z0-9_-]{1,64}$")
    ] = None,
) -> chat_store.ChatPage:
    """The saved chats, the latest spoken in first, a page at a time."""
    return chat_store.page(before)


@router.get("/{chat_id}")
def get_chat(
    chat_id: ChatId,
    before: Annotated[int | None, Query(ge=1)] = None,
    since: Annotated[int | None, Query(ge=1)] = None,
) -> dict[str, Any]:
    """One chat with its latest messages, or those `before` a message or `since` one, and without the conversation SensAI keeps for itself."""
    try:
        chat = chat_store.get(chat_id, before=before, since=since)
    except chat_store.DamagedChat as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="This chat's file could not be read.",
        ) from exc
    if chat is None:
        raise _NO_CHAT
    return chat.model_dump(
        mode="json",
        by_alias=True,
        exclude={"context", "marks", "created"},
        exclude_none=True,
    )


@router.patch("/{chat_id}", status_code=status.HTTP_204_NO_CONTENT)
def rename_chat(chat_id: ChatId, body: Rename) -> None:
    """Renames a chat."""
    if not chat_store.rename(chat_id, body.title):
        raise _NO_CHAT


@router.post("/{chat_id}/marks", status_code=status.HTTP_204_NO_CONTENT)
def mark_reply(chat_id: ChatId, body: Done) -> None:
    """Records which of a reply's moves were made, or the lab it went into."""
    done = chat_store.Mark(lab_update=body.lab_update, moves_done=body.moves_done)
    if not chat_store.mark(chat_id, body.number, done):
        raise _NO_CHAT


@router.delete("/{chat_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_chat(chat_id: ChatId) -> None:
    """Deletes a saved chat. One already gone is not an error."""
    chat_store.delete(chat_id)
