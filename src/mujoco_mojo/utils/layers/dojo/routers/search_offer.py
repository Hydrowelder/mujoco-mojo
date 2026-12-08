"""The Dojo's side of search by meaning: the offer to get it ready and whether it is in use (`utils/search_offer.py`), and how far indexing has got (`utils/index_progress.py`)."""

from __future__ import annotations

import asyncio
from typing import Literal

from fastapi import APIRouter, HTTPException, Request, status
from pydantic import BaseModel

from mujoco_mojo.utils.index_progress import IndexProgress, indexing_progress
from mujoco_mojo.utils.search_offer import (
    IndexOffer,
    SearchStatus,
    accept_offer,
    index_offer,
    search_status,
    stop_offering,
)

from .. import shared

router = APIRouter()


class OfferAnswer(BaseModel):
    """What the user chose. Not now needs no request."""

    answer: Literal["yes", "never"]


@router.get("")
async def get_offer(request: Request) -> IndexOffer | None:
    """The offer to show, if any. Only the machine running the Dojo is asked, since a yes writes its settings and uses its processors."""
    if not shared.is_localhost(request):
        return None
    return await asyncio.to_thread(index_offer)


@router.get("/status")
async def get_status() -> SearchStatus | None:
    """How SensAI searches the docs now, or null while it does not."""
    return await asyncio.to_thread(search_status)


@router.get("/progress")
async def get_progress() -> IndexProgress | None:
    """How far indexing has got, or null when none is going on."""
    return indexing_progress()


@router.post("")
async def post_answer(request: Request, body: OfferAnswer) -> None:
    """Starts indexing, or turns the offer off for good."""
    if not shared.is_localhost(request):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Only the machine running the Dojo can answer this.",
        )
    if body.answer == "never":
        stop_offering()
        return
    # worked out again here, so a request cannot name a model of its own
    offer = await asyncio.to_thread(index_offer)
    if offer is None:
        return
    try:
        accept_offer(offer)
    except (OSError, ValueError) as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT, detail=str(exc)
        ) from exc
