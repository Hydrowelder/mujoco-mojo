# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""The Monitor page and its stream of job status."""

import asyncio
import functools
import json
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse
from sse_starlette.sse import EventSourceResponse

from mujoco_mojo.settings import MujocoMojoSettings
from mujoco_mojo.utils.log import get_logger
from mujoco_mojo.utils.statusing import TRIAL_STATUS_FNAME, JobStatus, TrialStatus

from .. import shared

logger = get_logger(__name__)

router = APIRouter()


AUTOREFRESH_PERIOD = 5.0
ACTIVE_CONNECTIONS: set[asyncio.Queue[str]] = set()


async def broadcast_updates() -> None:
    """This function refreshes the CURRENT_JOB and broadcasts to listeners simultaneously.

    When clients connect, they join the broadcast to recieve updates.
    """
    loop = asyncio.get_running_loop()
    synced_connections: set[asyncio.Queue[str]] = set()

    while True:
        job = shared.CURRENT_JOB
        if not job or not ACTIVE_CONNECTIONS:
            await asyncio.sleep(AUTOREFRESH_PERIOD)
            continue

        if new_job := await loop.run_in_executor(None, job.reload_if_new_run):
            shared.CURRENT_JOB = job = new_job

        new_listeners = ACTIVE_CONNECTIONS - synced_connections

        if job.is_done and not new_listeners:
            # Job is finished and everyone has already had at least one
            # catch-up. Keep resending the final state cheaply (no disk
            # refresh, no progress bar) so a client that missed the
            # earlier "final" message - e.g. a dropped SSE frame - still
            # gets it on a later tick.
            await _emit_to_all(
                {
                    "type": "final",
                    "status": await loop.run_in_executor(None, job.to_monitor_json),
                }
            )
        else:
            # 1. Start event for the progress bar
            await _emit_to_all({"type": "start", "total": job.n_trial})

            # 2. Only perform the heavy disk scan if the job is actually active
            last_reported = [0]

            def sync_reporter(pct: float) -> None:
                if pct >= last_reported[0] + 5 or pct >= 100:
                    last_reported[0] = int(pct // 5) * 5
                    asyncio.run_coroutine_threadsafe(
                        _emit_to_all({"type": "progress", "value": pct}), loop
                    )

            await loop.run_in_executor(
                None,
                functools.partial(
                    job.refresh_from_disk,
                    progress_callback=sync_reporter,
                    persist=False,
                ),
            )

            # 3. Always send the "final" state to everyone
            # worked out off the event loop: with thousands of trials it takes a good part of a second, which held up every other request, the page's connection check among them
            final_data = await loop.run_in_executor(None, job.to_monitor_json)
            await _emit_to_all({"type": "progress", "value": 100})
            await _emit_to_all({"type": "final", "status": final_data})

            # Mark everyone as synced
            synced_connections.update(ACTIVE_CONNECTIONS)

        # Cleanup synced set when clients disconnect
        synced_connections &= ACTIVE_CONNECTIONS

        await asyncio.sleep(AUTOREFRESH_PERIOD)


async def _emit_to_all(message_dict: dict[str, Any]) -> None:
    """Helper to push a message to every queue on the bus."""
    if not ACTIVE_CONNECTIONS:
        return

    payload = json.dumps(message_dict)
    for queue in ACTIVE_CONNECTIONS:
        await queue.put(payload)


@router.get("/", response_class=HTMLResponse)
async def get_monitor(request: Request) -> HTMLResponse:
    """Serves the initial monitor frame."""
    dojo_settings = MujocoMojoSettings().dojo
    chime = dojo_settings.chime_source
    chime_src: str | None
    if chime is None:
        # the page makes its own chime when it has no sound to play
        chime_src = None
    elif isinstance(chime, Path):
        chime_src = "/monitor/chime"
    else:
        chime_src = str(chime)

    return shared.templates.TemplateResponse(
        request=request,
        name="monitor.html",
        context={
            "request": request,
            "job": shared.current_job(),
            "chime_src": chime_src,
            "chime_enabled": dojo_settings.chime_enabled,
        },
    )


@router.get("/chime")
async def get_custom_chime() -> FileResponse:
    """Serves the configured local chime file (dojo.chime_source, when it's a Path) so the browser can play it without direct filesystem access."""
    chime = MujocoMojoSettings().dojo.chime_source
    if not isinstance(chime, Path) or not chime.is_file():
        raise HTTPException(status_code=404, detail="No custom chime file configured.")
    return FileResponse(chime)


@router.get("/api/status/job")
async def get_job_status() -> dict[str, Any]:
    """Returns aggregate job status for the monitor and trial viewer pages."""
    job = shared.current_job()
    if not job:
        return {"error": "No job loaded"}

    loop = asyncio.get_running_loop()

    if new_job := await loop.run_in_executor(None, job.reload_if_new_run):
        job = new_job
        shared.replace_job(job)

    await loop.run_in_executor(
        None,
        functools.partial(job.refresh_from_disk, force_refetch=True, persist=False),
    )

    return await loop.run_in_executor(None, job.to_monitor_json)


@router.get("/api/status/alive")
async def get_alive() -> dict[str, Any]:
    """Answers whether the server is up and whether the job it shows is complete, for the page's connection check.

    That check runs every few seconds and gives up after two, so it cannot be the job status route, which reads every trial again.

    Returns:
        Whether the job is complete, or the error when none is loaded.

    """
    job = shared.current_job()
    if not job:
        return {"error": "No job loaded"}

    loop = asyncio.get_running_loop()

    if new_job := await loop.run_in_executor(None, job.reload_if_new_run):
        job = new_job
        shared.replace_job(job)

    return {"is_complete": job.is_done}


@router.get("/api/status/trial/{trial_num}")
async def get_trial_status(trial_num: int) -> TrialStatus:
    """Returns step-level execution details for a specific trial."""
    job = shared.current_job()
    if not job:
        raise HTTPException(status_code=503, detail="No job loaded")

    status = job.get_trial_status(trial_num)
    if status is None:
        path = job.trial_num_to_path(trial_num) / TRIAL_STATUS_FNAME
        if path.exists():
            try:
                loop = asyncio.get_running_loop()
                text = await loop.run_in_executor(None, path.read_text)
                status = TrialStatus.model_validate_json(text)
            except Exception:
                logger.debug(f"Could not read {path}", exc_info=True)

    if status is None:
        raise HTTPException(status_code=404, detail=f"Trial {trial_num} not found")

    return status


async def _finished_job(
    request: Request, job: JobStatus | None
) -> AsyncIterator[dict[str, Any]]:
    """The stream of the demo, which has run: its end state once, then nothing until the page goes. It stays out of the broadcast, which is the real job's."""
    yield {"comment": "connected"}
    if job:
        status = await asyncio.to_thread(job.to_monitor_json)
        yield {"data": json.dumps({"type": "final", "status": status})}
    while not await request.is_disconnected():
        await asyncio.sleep(AUTOREFRESH_PERIOD)


@router.get("/api/status/stream")
async def status_stream(request: Request) -> EventSourceResponse:
    """Streams job loading progress to the monitor via SSE."""
    if shared.on_demo():
        return EventSourceResponse(_finished_job(request, shared.current_job()))

    client_queue: asyncio.Queue[str] = asyncio.Queue()
    ACTIVE_CONNECTIONS.add(client_queue)

    async def event_generator() -> AsyncIterator[dict[str, Any]]:
        # a dict with "comment" (not a bare string) so sse_starlette emits a
        # real SSE comment line (": connected", no data: field) instead of
        # wrapping the string as the payload of a data: field -- yielding
        # the string directly here previously did the latter, so the client
        # received a literal ": connected\n\n" as event.data on every
        # connect and failed to JSON.parse it.
        yield {"comment": "connected"}

        try:
            while True:
                # check for disconnect
                if await request.is_disconnected():
                    break

                # wait for the next bus update
                data = await client_queue.get()
                if data is None:
                    return
                yield {"data": data}

        finally:
            ACTIVE_CONNECTIONS.remove(client_queue)

    return EventSourceResponse(event_generator())
