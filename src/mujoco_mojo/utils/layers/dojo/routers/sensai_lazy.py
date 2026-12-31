# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""The SensAI routes the Dojo registers at start, which load pydantic-ai on the first chat and not before, so a Dojo that never chats does not pay for it."""

from __future__ import annotations

import asyncio
import importlib
import importlib.util

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ValidationError
from sse_starlette.sse import EventSourceResponse

import mujoco_mojo.utils.layers.dojo.shared as shared
from mujoco_mojo.settings import MujocoMojoSettings, SensAISettings

from . import sensai_chats
from .sensai_chats import require_localhost

config_router = APIRouter()
"""The settings and saved chat routes, which need nothing of pydantic-ai, so the page can read them as it opens."""

router = APIRouter()
"""What `main.py` registers: the settings routes and a stand-in for each route that runs an agent."""

CHAT_MODULE = f"{__package__}.sensai"
"""The module with the agent routes, and the only one in this package that imports pydantic-ai."""


def sensai_installed() -> bool:
    """Whether the `sensai` extra is installed, found without importing it."""
    return all(
        importlib.util.find_spec(name) is not None
        for name in ("pydantic_ai", "pydantic_ai_harness")
    )


@config_router.get("/config")
async def get_config(request: Request) -> JSONResponse:
    """Returns the current SensAI settings, whether this caller may use SensAI, and the job that is open, which a chat records."""
    return JSONResponse(
        {
            **MujocoMojoSettings().sensai.model_dump(mode="json"),
            "is_localhost": shared.is_localhost(request),
            "workdir": str(shared.current_workdir() or ""),
        }
    )


@config_router.post("/config", dependencies=[Depends(require_localhost)])
async def post_config(body: SensAISettings) -> SensAISettings:
    """Persists updated SensAI settings to disk."""
    updated = MujocoMojoSettings().model_copy(update={"sensai": body})
    updated.save()
    return updated.sensai


# included once their routes are all declared, since a route added to an included router is not always picked up
config_router.include_router(sensai_chats.router)
router.include_router(config_router)


async def _load() -> None:
    """Imports the agent routes in a thread, so the first chat does not hold up the server's other requests while pydantic-ai loads."""
    await asyncio.to_thread(importlib.import_module, CHAT_MODULE)


async def _body[T: BaseModel](request: Request, model: type[T]) -> T:
    """The request's body as `model`, refused the way FastAPI refuses a body it was declared to take."""
    try:
        return model.model_validate_json(await request.body())
    except ValidationError as exc:
        raise HTTPException(
            status_code=422,
            detail=exc.errors(
                include_url=False, include_context=False, include_input=False
            ),
        ) from exc


@router.post("/chat", dependencies=[Depends(require_localhost)])
async def post_chat(request: Request) -> EventSourceResponse:
    """Runs the SensAI agents and streams the response as SSE."""
    await _load()
    from . import sensai as chat

    return await chat.post_chat(await _body(request, chat.ChatRequest))


@router.post("/compact", dependencies=[Depends(require_localhost)])
async def post_compact(request: Request) -> JSONResponse:
    """Summarizes a chat's conversation, all but its first question and its latest question and answer."""
    await _load()
    from . import sensai as chat

    answer = await chat.post_compact(await _body(request, chat.CompactRequest), request)
    return JSONResponse(answer.model_dump(mode="json", exclude_none=True))
