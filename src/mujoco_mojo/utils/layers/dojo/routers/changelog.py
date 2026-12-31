# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""Changelog API for the Dojo footer's "What's Changed" button."""

from __future__ import annotations

from fastapi import APIRouter, Request
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

import mujoco_mojo.utils.layers.dojo.shared as shared
from mujoco_mojo.__about__ import __version__
from mujoco_mojo.settings import MujocoMojoSettings
from mujoco_mojo.utils.changelog import (
    ChangelogEntry,
    ChangelogStatus,
    load_changelog,
    read_last_seen_version,
    version_tuple,
    write_last_seen_version,
)
from mujoco_mojo.utils.log import get_logger

router = APIRouter()

logger = get_logger(__name__)


class ChangelogEntryOut(ChangelogEntry):
    """A release as the What's Changed window shows it."""

    is_new: bool
    """Whether this entry's version is newer than the last version the user explicitly acknowledged (see `POST /mark-seen`)."""


class ChangelogResponse(BaseModel):
    """What the What's Changed window is given."""

    entries: list[ChangelogEntryOut]
    """The releases, newest first."""
    installed_version: str
    """The version that is installed."""
    latest_version: str | None
    """The newest release, which `entries` may not reach yet (see `status`), or None if nothing could be loaded."""
    update_available: bool
    """Whether `latest_version` is newer than `installed_version` - independent of `is_new`/acknowledgment, and true across restarts until the user actually upgrades."""
    show_whats_changed: bool
    """Whether the window may open by itself."""
    is_localhost: bool
    """Whether this request came from the machine running Dojo - the What's Changed toggle only writes to settings.toml when this is true, same restriction as the Settings panel."""
    status: ChangelogStatus | None = None
    """`current`, `notes_unavailable` (there is a newer release whose notes could not be fetched) or `unchecked` (PyPI could not be asked). None when nothing could be loaded."""
    error: str | None = None
    """Why there is no changelog, when there is none."""


@router.get("/data")
async def get_changelog_data(request: Request) -> ChangelogResponse:
    """The changelog and how it stands against this install."""
    loaded = await run_in_threadpool(load_changelog)
    if loaded is None:
        logger.warning("No changelog could be loaded from a saved copy or the package")
        entries_in, status, latest_version = [], None, None
        error = "Couldn't load the changelog right now."
    else:
        entries_in, status, error = loaded.entries, loaded.status, None
        latest_version = loaded.latest_version

    # read fresh every request, not cached in memory: a mark-seen write
    # (below) then takes effect immediately, for a later page load in this
    # same Dojo process and across a full restart of it, with no separate
    # per-session bookkeeping needed on either end
    seen = await run_in_threadpool(read_last_seen_version)
    baseline = version_tuple(seen or __version__)
    entries = [
        ChangelogEntryOut(
            **entry.model_dump(), is_new=version_tuple(entry.version) > baseline
        )
        for entry in entries_in
    ]
    return ChangelogResponse(
        entries=entries,
        installed_version=__version__,
        latest_version=latest_version,
        update_available=latest_version is not None
        and version_tuple(latest_version) > version_tuple(__version__),
        show_whats_changed=MujocoMojoSettings().dojo.show_whats_changed,
        is_localhost=shared.is_localhost(request),
        status=status,
        error=error,
    )


class MarkSeenRequest(BaseModel):
    """The version the user has now seen."""

    version: str
    """The version."""


@router.post("/mark-seen")
async def mark_changelog_seen(body: MarkSeenRequest) -> dict[str, str]:
    """Acknowledges `body.version` (the newest entry the modal showed, sent on close), so it and everything older stop being flagged `is_new` and stop triggering the auto-open, on this launch and every future one, until a genuinely newer version appears."""
    await run_in_threadpool(write_last_seen_version, body.version)
    return {"status": "ok"}
