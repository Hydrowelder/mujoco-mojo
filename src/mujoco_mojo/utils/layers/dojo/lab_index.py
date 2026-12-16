"""
What each saved lab reads and makes.

The list of saved labs is asked for often, so what a file gave is kept and only the files that changed are read again.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Collection, Iterable
from pathlib import Path

from pydantic import BaseModel, Field

from mujoco_mojo.utils.log import get_logger
from mujoco_mojo.utils.signal_metadata import ColumnMetadata

from . import lab_run
from .lab_executor import LabExecutor

__all__ = [
    "LabSummary",
    "column_metadata",
    "forget",
    "lab_columns",
    "read_labs",
    "revision_of",
]

logger = get_logger(__name__)


class LabSummary(BaseModel):
    """What can be told of a saved lab without running it. One that cannot be read has no signals and no outputs."""

    name: str
    modified: int
    """When it was last changed, in milliseconds."""
    revision: str
    signal_in_columns: list[str] = Field(default_factory=list)
    frame_columns: list[str] = Field(default_factory=list)
    templates: list[str] = Field(default_factory=list)
    outputs: list[str] = Field(default_factory=list)
    is_template: bool = False
    template_inputs: list[str] = Field(default_factory=list)
    template_outputs: list[str] = Field(default_factory=list)
    output_metadata: dict[str, ColumnMetadata] = Field(
        default_factory=dict, exclude=True
    )


# the file's modification and change times, size and inode, which tell whether it has to be read again
_Stamp = tuple[int, int, int, int]

# for each folder, what each of its files gave
_kept: dict[Path, dict[Path, tuple[_Stamp, LabSummary]]] = {}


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
            stamp = (stat.st_mtime_ns, stat.st_ctime_ns, stat.st_size, stat.st_ino)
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


def forget(path: Path) -> None:
    """Has a lab we just wrote read again, since two writes close together can leave a file's stamp as it was."""
    for entries in list(_kept.values()):
        entries.pop(path, None)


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
