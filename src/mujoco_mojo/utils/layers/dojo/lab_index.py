# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""What each saved lab reads and makes.

The list of saved labs is asked for often, so what a file gave is kept and only the files that changed are read again.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Collection, Iterable
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from mujoco_mojo.utils.log import get_logger
from mujoco_mojo.utils.signal_metadata import ColumnMetadata

from . import lab_run
from .lab_executor import LabExecutor
from .lab_graph import LabGraph

__all__ = [
    "LabSummary",
    "SavedLab",
    "column_metadata",
    "forget",
    "lab_columns",
    "read_graph",
    "read_graphs",
    "read_labs",
    "revision_of",
]

logger = get_logger(__name__)


class LabSummary(BaseModel):
    """What can be told of a saved lab without running it. One that cannot be read has no signals and no outputs."""

    name: str
    """The lab's name."""
    modified: int
    """When it was last changed, in milliseconds."""
    revision: str
    """A hash of the lab's file."""
    signal_in_columns: list[str] = Field(default_factory=list)
    """The columns its Signal In nodes read."""
    frame_columns: list[str] = Field(default_factory=list)
    """The columns its frame settings read."""
    templates: list[str] = Field(default_factory=list)
    """The templates it holds."""
    outputs: list[str] = Field(default_factory=list)
    """The names of its Signal Outs."""
    notes: list[str] = Field(default_factory=list)
    """What the lab's Notes say, which the lab list's search reads."""
    is_template: bool = False
    """Whether it can be used as a template."""
    template_inputs: list[str] = Field(default_factory=list)
    """The names of its Template In ports."""
    template_outputs: list[str] = Field(default_factory=list)
    """The names of its Template Out ports."""
    output_metadata: dict[str, ColumnMetadata] = Field(
        default_factory=dict, exclude=True
    )
    """The metadata of each output."""


# the file's modification and change times, size and inode, which tell whether it has to be read again
_Stamp = tuple[int, int, int, int]

# for each folder, what each of its files gave
_kept: dict[Path, dict[Path, tuple[_Stamp, LabSummary]]] = {}


class SavedLab(BaseModel):
    """A saved lab as written and as read. Both are shared by everyone who asks, so neither may be changed."""

    raw: dict[str, Any]
    """The file's contents."""
    graph: LabGraph
    """The contents as a graph."""


# what each file held when it was last read: the lab, or why it could not be read
_graphs: dict[Path, tuple[_Stamp, SavedLab | str]] = {}


def _stamp_of(stat: os.stat_result) -> _Stamp:
    return (stat.st_mtime_ns, stat.st_ctime_ns, stat.st_size, stat.st_ino)


def revision_of(content: bytes) -> str:
    """What tells one saved state of a lab from another."""
    return hashlib.sha1(content, usedforsecurity=False).hexdigest()[:16]


def _summarize(name: str, modified: int, content: bytes) -> LabSummary:
    summary = LabSummary(name=name, modified=modified, revision=revision_of(content))
    try:
        executor = LabExecutor(json.loads(content), inspectors=False)
        inputs = executor.template_in_labels
        outputs = executor.template_out_labels
        return summary.model_copy(
            update={
                "signal_in_columns": executor.signal_in_columns,
                "frame_columns": executor.frame_columns,
                "templates": executor.template_names,
                "outputs": executor.output_labels,
                "notes": executor.notes,
                "is_template": bool(inputs or outputs),
                "template_inputs": inputs,
                "template_outputs": outputs,
                "output_metadata": executor.output_metadata,
            }
        )
    except Exception as exc:
        logger.warning(f"Lab '{name}' could not be read: {exc}")
        return summary


def read_labs(folder: Path) -> list[LabSummary]:
    """The saved labs under `folder`, the last changed first."""
    before = _kept.get(folder, {})
    now: dict[Path, tuple[_Stamp, LabSummary]] = {}
    for path in folder.rglob("*.json"):
        try:
            stat = path.stat()
            stamp = _stamp_of(stat)
            entry = before.get(path)
            if entry is None or entry[0] != stamp:
                name = path.relative_to(folder).with_suffix("").as_posix()
                summary = _summarize(name, int(stat.st_mtime * 1000), path.read_bytes())
                entry = (stamp, summary)
        except OSError as exc:
            logger.warning(f"Lab file {path} could not be read: {exc}")
            continue
        now[path] = entry
    # replaced whole, so a request in another thread never sees half of it
    _kept[folder] = now
    return sorted(
        (summary for _, summary in now.values()),
        key=lambda lab: lab.modified,
        reverse=True,
    )


def read_graph(path: Path) -> SavedLab:
    """The lab in a file, read again only when the file changed.

    Returns:
        The lab.

    Raises:
        ValueError: If the file cannot be read as a lab, with why.
        OSError: If it cannot be opened.

    """
    stamp = _stamp_of(path.stat())
    kept = _graphs.get(path)
    if kept is None or kept[0] != stamp:
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            result: SavedLab | str = SavedLab(
                raw=raw, graph=LabGraph.model_validate(raw)
            )
        except ValueError as exc:
            logger.warning(f"Could not read the lab {path}: {exc}")
            result = str(exc).split("\n")[0]
        kept = _graphs[path] = (stamp, result)
    if isinstance(kept[1], str):
        raise ValueError(kept[1])
    return kept[1]


def read_graphs(
    folder: Path,
) -> tuple[dict[str, SavedLab], dict[str, str]]:
    """Every saved lab under `folder` by name, and why each that cannot be read cannot."""
    found: dict[str, SavedLab] = {}
    unread: dict[str, str] = {}
    for path in sorted(folder.rglob("*.json")):
        name = path.relative_to(folder).with_suffix("").as_posix()
        try:
            found[name] = read_graph(path)
        except (ValueError, OSError) as exc:
            unread[name] = str(exc).split("\n")[0]
    return found, unread


def forget(path: Path) -> None:
    """Has a lab we just wrote read again, since two writes close together can leave a file's stamp as it was."""
    for entries in list(_kept.values()):
        entries.pop(path, None)
    _graphs.pop(path, None)


def lab_columns(labs: Iterable[LabSummary], recorded: Collection[str]) -> list[str]:
    """The `Lab/<name>/<output>` signals of every lab that can run where the `recorded` signals are."""
    by_name = {lab.name: lab for lab in labs}
    available = set(recorded)
    made: list[str] = []
    for name in lab_run.dependency_order(
        {name: lab.signal_in_columns for name, lab in by_name.items()}
    ):
        lab = by_name[name]
        if available.issuperset(lab.signal_in_columns):
            columns = [lab_run.lab_column(name, output) for output in lab.outputs]
            made.extend(columns)
            available.update(columns)
    return made


def column_metadata(labs: Iterable[LabSummary]) -> dict[str, ColumnMetadata]:
    """The metadata declared on the labs' Signal Out nodes, keyed by `Lab/<name>/<output>`."""
    return {
        lab_run.lab_column(lab.name, output): metadata
        for lab in labs
        for output, metadata in lab.output_metadata.items()
    }
