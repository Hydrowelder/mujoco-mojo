# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""How far the indexing for search by meaning has got, which whatever is doing it writes down for Reloaded and the Dojo to show. It imports nothing of SensAI's, so they can ask as often as they like."""

from __future__ import annotations

import os
import time
from contextlib import suppress
from pathlib import Path

from filelock import FileLock, Timeout
from pydantic import BaseModel

from mujoco_mojo.meta import SEARCH_DIR

__all__ = [
    "IndexProgress",
    "build_lock",
    "clear_progress",
    "indexing_progress",
    "is_building",
    "report_progress",
]


class IndexProgress(BaseModel):
    """What the indexing is doing now."""

    stage: str
    """What is being indexed."""

    done: int = 0
    """How many pieces have been embedded."""

    total: int = 0
    """0 when there is no telling how much there is to do."""

    left: str = ""
    """About how long the stage has to go, such as `about 1m 20s left`, or empty while there is no telling."""


_ESTIMATE_AFTER = 2.0
"""Seconds of a stage to see before its pace means anything."""

_since: tuple[str, int, float] | None = None
"""The stage being timed, how much of it was done when that began, and when that was."""


def _left(stage: str, done: int, total: int) -> str:
    global _since
    now = time.monotonic()
    # a smaller count is the next file of a download
    if _since is None or _since[0] != stage or done < _since[1]:
        _since = (stage, done, now)
    _, first, began = _since
    if now - began < _ESTIMATE_AFTER or not first < done < total:
        return ""
    # to the nearest five seconds, as the guess is no finer
    seconds = max(5, 5 * round((now - began) * (total - done) / (done - first) / 5))
    minutes, seconds = divmod(seconds, 60)
    parts = [f"{minutes}m" if minutes else "", f"{seconds}s" if seconds else ""]
    return f"about {' '.join(filter(None, parts))} left"


def build_lock() -> Path:
    """The file locked by whoever is indexing."""
    return SEARCH_DIR / "building.lock"


def _progress_file() -> Path:
    return SEARCH_DIR / "progress.json"


def is_building() -> bool:
    """Whether an index is being made now, by another process or another thread of this one."""
    if not build_lock().exists():
        return False
    lock = FileLock(build_lock())
    try:
        lock.acquire(timeout=0)
    except Timeout:
        return True
    lock.release()
    return False


def report_progress(stage: str, done: int = 0, total: int = 0) -> None:
    """Writes down how far the indexing has got. Only the holder of `build_lock` should."""
    path = _progress_file()
    partial = path.with_name(f"{path.stem}.{os.getpid()}.partial.json")
    progress = IndexProgress(
        stage=stage, done=done, total=total, left=_left(stage, done, total)
    )
    # not worth stopping the indexing over, such as when Windows has the file open
    with suppress(OSError):
        path.parent.mkdir(parents=True, exist_ok=True)
        partial.write_text(progress.model_dump_json())
        partial.replace(path)


def clear_progress() -> None:
    """Removes what was last written down, and starts timing afresh."""
    global _since
    _since = None
    with suppress(OSError):
        _progress_file().unlink(missing_ok=True)


def indexing_progress() -> IndexProgress | None:
    """How far the indexing going on in any process has got, or None when there is none."""
    if not is_building():
        return None
    try:
        return IndexProgress.model_validate_json(_progress_file().read_text())
    except (OSError, ValueError):
        return IndexProgress(stage="Getting ready to index")
