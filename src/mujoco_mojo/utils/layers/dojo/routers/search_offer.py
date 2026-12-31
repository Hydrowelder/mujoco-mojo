# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""The Dojo's side of search by meaning: the offer to get it ready and whether it is in use (`utils/search_offer.py`), and how far indexing has got (`utils/index_progress.py`)."""

from __future__ import annotations

import asyncio
import hashlib
import json
from typing import Any, Literal

from fastapi import APIRouter, Depends, HTTPException, Request, status
from pydantic import BaseModel, Field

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
from .sensai_chats import require_localhost

router = APIRouter()


class OfferAnswer(BaseModel):
    """What the user chose. Not now needs no request."""

    answer: Literal["yes", "never"]
    """Index now, or do not ask again."""


@router.get("")
async def get_offer(request: Request) -> IndexOffer | None:
    """The offer to show, if any. Only the machine running the Dojo is asked, since a yes writes its settings and uses its processors."""
    if not shared.is_localhost(request):
        return None
    return await asyncio.to_thread(index_offer)


@router.get("/status")
async def get_status() -> SearchStatus | None:
    """How SensAI searches the docs now, or null while it does not."""
    return await asyncio.to_thread(search_status, True)


@router.get("/progress")
async def get_progress() -> IndexProgress | None:
    """How far indexing has got, or null when none is going on."""
    return indexing_progress()


class SignalsBody(BaseModel):
    """A trial's signals, which the picker searches by meaning."""

    columns: list[str]
    """The trial's signals."""
    column_metadata: dict[str, Any] = Field(default_factory=dict)
    """Each signal's `description`, `quantity` and `unit`, for the ones that have them."""


class SignalsRegistered(BaseModel):
    """Whether the trial's signals are searched by meaning, and the key to search them by."""

    enabled: bool
    """Whether signals can be searched by meaning."""
    key: str = ""
    """What to search the registered signals with."""
    ready: bool = False
    """Whether every signal is embedded already."""


class SignalMatches(BaseModel):
    """The signals RAG search finds for a query."""

    ready: bool
    """Whether the signals have been embedded."""
    names: list[str]
    """The signals near the query."""


# the signals of the last few trials opened, found again by the key `register_signals` made
_REGISTERED: dict[str, tuple[list[str], dict[str, Any]]] = {}
_KEPT_TRIALS = 4
# more than the picker shows, since a base picker's signals share one entry for each of their components
_MAX_SIMILAR = 40


@router.post("/signals", dependencies=[Depends(require_localhost)])
async def register_signals(body: SignalsBody) -> SignalsRegistered:
    """Takes a trial's signals and starts embedding them, which is what the picker's search by meaning waits for."""
    return await asyncio.to_thread(_register, body)


def _register(body: SignalsBody) -> SignalsRegistered:
    try:
        from mujoco_mojo.utils.sensai.tools import signal_search
        from mujoco_mojo.utils.signal_metadata import ColumnMetadata
    except ModuleNotFoundError:
        return SignalsRegistered(enabled=False)
    if not signal_search.enabled():
        return SignalsRegistered(enabled=False)
    metadata = {
        name: ColumnMetadata.lenient(meta)
        for name, meta in body.column_metadata.items()
    }
    key = hashlib.sha1(
        json.dumps([body.columns, body.column_metadata], sort_keys=True).encode(),
        usedforsecurity=False,
    ).hexdigest()[:16]
    _REGISTERED.pop(key, None)
    _REGISTERED[key] = (body.columns, metadata)
    while len(_REGISTERED) > _KEPT_TRIALS:
        del _REGISTERED[next(iter(_REGISTERED))]
    ready = signal_search.prepare(body.columns, metadata)
    return SignalsRegistered(enabled=True, key=key, ready=ready)


class SignalsSearch(BaseModel):
    """What the picker searches for, and what it lists."""

    key: str
    """The key given when the signals were registered."""
    q: str
    """The query."""
    only: list[str] | None = None
    """What the picker lists, when that is not every signal. Others are not searched, so the best of them is the best the picker can use. A base such as `Bodies/b/quat` stands for its components."""


@router.post("/signals/search", dependencies=[Depends(require_localhost)])
async def search_signals(body: SignalsSearch) -> SignalMatches:
    """The signals of a registered trial that RAG search finds for `q`, or none while they are being embedded. A key the server does not know (it was restarted) is a 404, and the page registers again."""
    entry = _REGISTERED.get(body.key)
    if entry is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND)
    return await asyncio.to_thread(_search, *entry, body)


def _covering(columns: list[str], names: list[str]) -> set[str]:
    """The signals that `names` stand for: each itself, and the components of a base (`Bodies/b/quat` for `Bodies/b/quat:w`)."""
    named = set(names)
    return {c for c in columns if c in named or c.rsplit(":", 1)[0] in named}


def _search(
    columns: list[str], metadata: dict[str, Any], body: SignalsSearch
) -> SignalMatches:
    from mujoco_mojo.utils.sensai.tools import signal_search

    if not signal_search.prepare(columns, metadata):
        return SignalMatches(ready=False, names=[])
    candidates = columns if body.only is None else sorted(_covering(columns, body.only))
    return SignalMatches(
        ready=True,
        names=signal_search.by_meaning(
            candidates, metadata, body.q, limit=_MAX_SIMILAR
        ),
    )


class NodesSearch(BaseModel):
    """What the Add Node picker searches for. An empty query only starts embedding the nodes."""

    q: str
    """The query."""


class NodeMatches(BaseModel):
    """The nodes RAG search finds for a query."""

    enabled: bool
    """Whether nodes can be searched by meaning."""
    ready: bool = False
    """Whether the nodes have been embedded."""
    keys: list[str] = Field(default_factory=list)
    """The picker's keys: a node's type such as `Logic/select`, or a choice of it such as `Logic/match:eq`."""


@router.post("/nodes/search", dependencies=[Depends(require_localhost)])
async def search_nodes(body: NodesSearch) -> NodeMatches:
    """The Signal Lab nodes that RAG search finds for `q`, or none while they are being embedded. Off unless SensAI is on and a search model is chosen, and it sends the model only Mojo's own node descriptions."""
    return await asyncio.to_thread(_search_nodes, body.q)


def _search_nodes(query: str) -> NodeMatches:
    try:
        from mujoco_mojo.utils.sensai.tools import node_search
    except ModuleNotFoundError:
        return NodeMatches(enabled=False)
    if not node_search.enabled():
        return NodeMatches(enabled=False)
    if not node_search.prepare():
        return NodeMatches(enabled=True)
    return NodeMatches(enabled=True, ready=True, keys=node_search.by_meaning(query))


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
