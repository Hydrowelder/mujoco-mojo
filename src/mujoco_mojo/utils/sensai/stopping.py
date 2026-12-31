# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""Stopping something SensAI is doing before it finishes."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Coroutine
from typing import Any

__all__ = ["WorkStopped", "unless_stopped"]

STOP_CHECK_SECONDS = 0.1
"""How often `unless_stopped` asks whether to stop."""


class WorkStopped(Exception):
    """The work was stopped before it finished."""


async def unless_stopped[T](
    work: Coroutine[Any, Any, T], stopped: Callable[[], Awaitable[bool]]
) -> T:
    """Runs `work`, cancelling it when `stopped` says to, which is asked every `STOP_CHECK_SECONDS`.

    Returns:
        The result of `work`.

    Raises:
        WorkStopped: `stopped` said to, and `work` has wound down.

    """
    task = asyncio.create_task(work)
    try:
        while not task.done():
            if await stopped():
                raise WorkStopped
            await asyncio.wait({task}, timeout=STOP_CHECK_SECONDS)
        return task.result()
    finally:
        if not task.done():
            task.cancel()
            # waits without raising what the work ends with, which nobody wants now
            await asyncio.wait({task})
            if not task.cancelled():
                task.exception()
