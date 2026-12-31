# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""Deleted labs, which can be restored for `KEEP_DAYS` days.

Each one is kept as `<trash>/<when>/<name>.json`, `when` being the time it was deleted in nanoseconds, so the folders it was in and two labs of one name deleted at different times both survive.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import TypedDict

__all__ = ["KEEP_DAYS", "TrashedLab", "list_trash", "restore_lab", "trash_lab"]

KEEP_DAYS = 7
_KEEP_NS = KEEP_DAYS * 24 * 60 * 60 * 10**9


class TrashedLab(TypedDict):
    """A deleted lab. `deleted` is in milliseconds, as a lab's `modified` is."""

    id: str
    """What identifies the deleted lab in the trash."""
    name: str
    """The name it had."""
    deleted: int
    """When it was deleted."""


def _entries(trash_dir: Path) -> list[Path]:
    # anything not named for a time is not ours, so it is left alone
    if not trash_dir.is_dir():
        return []
    return [p for p in trash_dir.iterdir() if p.is_dir() and p.name.isdigit()]


def _purge(trash_dir: Path, now: int) -> None:
    for entry in _entries(trash_dir):
        if now - int(entry.name) > _KEEP_NS:
            shutil.rmtree(entry)


def trash_lab(lab_dir: Path, trash_dir: Path, path: Path, now: int) -> str:
    """Move the lab file `path` of `lab_dir` into the trash, and return the id it restores by. `now` is in nanoseconds."""
    _purge(trash_dir, now)
    target = trash_dir / str(now) / path.relative_to(lab_dir)
    target.parent.mkdir(parents=True, exist_ok=True)
    path.rename(target)
    return str(now)


def list_trash(trash_dir: Path, now: int) -> list[TrashedLab]:
    """The labs that can still be restored, the last deleted first. Older ones are removed for good."""
    _purge(trash_dir, now)
    return [
        TrashedLab(
            id=entry.name,
            name=file.relative_to(entry).with_suffix("").as_posix(),
            deleted=int(entry.name) // 10**6,
        )
        for entry in sorted(
            _entries(trash_dir), key=lambda p: int(p.name), reverse=True
        )
        for file in entry.rglob("*.json")
    ]


def restore_lab(lab_dir: Path, trash_dir: Path, entry_id: str, now: int) -> str:
    """Put a deleted lab back where it was.

    Returns:
        The lab's name.

    Raises:
        FileNotFoundError: If there is no such deleted lab.
        FileExistsError: If another lab has its place.

    """
    _purge(trash_dir, now)
    entry = trash_dir / entry_id
    file = next(entry.rglob("*.json"), None) if entry_id.isdigit() else None
    if file is None:
        raise FileNotFoundError("That lab is no longer there to restore.")
    relative = file.relative_to(entry)
    name = relative.with_suffix("").as_posix()
    target = lab_dir / relative
    if target.exists():
        raise FileExistsError(f'A lab named "{name}" is already there.')
    target.parent.mkdir(parents=True, exist_ok=True)
    file.rename(target)
    shutil.rmtree(entry)
    return name
