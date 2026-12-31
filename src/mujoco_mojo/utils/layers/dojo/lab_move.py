# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""Moving saved labs between folders.

A lab's name is how others refer to it: the `Lab/<name>/<output>` signals it makes, and the templates other labs hold. Moving one renames it, so what refers to it in the saved labs and profiles is renamed with it.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from mujoco_mojo.utils.layers.dojo.lab_run import lab_column, split_lab_column
from mujoco_mojo.utils.log import get_logger

__all__ = [
    "LabMove",
    "move_labs",
    "moved_path",
    "plan_move",
    "rename_in_files",
    "rename_references",
]

logger = get_logger(__name__)


class LabMove(BaseModel):
    """A saved lab, or with `is_folder` a folder of them, and the folder it is to move into (empty for the top)."""

    source: str
    """The lab or folder to move."""
    into: str
    """The folder to move it into."""
    is_folder: bool = False
    """Whether what moves is a folder."""


def _inside(folder: Path, relative: str) -> Path:
    path = (folder / relative).resolve()
    if not path.is_relative_to(folder):
        raise ValueError(f'"{relative}" is outside the labs folder.')
    return path


def moved_path(source: str, into: str, name: str = "") -> str:
    """Where `source`, a lab's name or a folder's path, is once it is in the folder `into`, under `name` when one is given."""
    name = name or source.strip("/").rpartition("/")[2]
    into = into.strip("/")
    return f"{into}/{name}" if into else name


def _taken(path: Path, source: Path) -> bool:
    # on a file system that ignores case, a change of case finds the thing itself
    return path.exists() and not path.samefile(source)


def plan_move(
    lab_dir: Path, source: str, into: str, is_folder: bool, name: str = ""
) -> dict[str, str]:
    """The new name of every lab that moving `source` into the folder `into` renames, by its old name. Nothing is changed.

    `source` is a lab, or with `is_folder` a folder, and an empty `into` is the top. With `name` it is also renamed.

    Returns:
        The new names by old name.

    Raises:
        ValueError: If the move cannot be made.
        FileNotFoundError: If there is nothing to move.
        FileExistsError: If a lab or folder is already in the way.

    """
    source, into = source.strip("/"), into.strip("/")
    if not source:
        raise ValueError("Nothing to move.")
    if "/" in name:
        raise ValueError("A name cannot hold a /. Drag it to move it.")
    _inside(lab_dir, into)
    target = moved_path(source, into, name)

    if is_folder:
        folder = _inside(lab_dir, source)
        if into == source or into.startswith(f"{source}/"):
            raise ValueError("A folder cannot be moved into itself.")
        if not folder.is_dir():
            raise FileNotFoundError(f'There is no folder "{source}".')
        if target == source:
            return {}
        if _taken(_inside(lab_dir, target), folder):
            raise FileExistsError(f'A folder named "{target}" is already there.')
        names = [
            p.relative_to(lab_dir).with_suffix("").as_posix()
            for p in sorted(folder.rglob("*.json"))
        ]
        return {name: target + name[len(source) :] for name in names}

    path = _inside(lab_dir, f"{source}.json")
    if not path.is_file():
        raise FileNotFoundError(f'There is no saved lab at "{source}".')
    if target == source:
        return {}
    if _taken(_inside(lab_dir, f"{target}.json"), path):
        raise FileExistsError(f'A lab named "{target}" is already there.')
    return {source: target}


def move_labs(
    lab_dir: Path, source: str, into: str, is_folder: bool, name: str = ""
) -> dict[str, str]:
    """Moves `source` into the folder `into` and returns the labs it renamed, as `plan_move` does, which raises for a move that cannot be made. A folder moves as it is, empty folders and all."""
    renames = plan_move(lab_dir, source, into, is_folder, name)
    source = source.strip("/")
    target = moved_path(source, into, name)
    if target != source:
        suffix = "" if is_folder else ".json"
        new = _inside(lab_dir, f"{target}{suffix}")
        new.parent.mkdir(parents=True, exist_ok=True)
        _inside(lab_dir, f"{source}{suffix}").rename(new)
    return renames


def _column(value: str, renames: Mapping[str, str]) -> str:
    read = split_lab_column(value)
    if read is None or read[0] not in renames:
        return value
    return lab_column(renames[read[0]], read[1])


def rename_references(value: Any, renames: Mapping[str, str]) -> Any:
    """`value`, a saved lab or profile as JSON, with every reference to a renamed lab following its new name."""
    if isinstance(value, str):
        return _column(value, renames)
    if isinstance(value, list):
        return [rename_references(v, renames) for v in value]
    if not isinstance(value, dict):
        return value

    renamed = {
        _column(k, renames): rename_references(v, renames) for k, v in value.items()
    }
    # a template node also holds the plain name of the template it was picked from
    if str(renamed.get("type", "")).endswith("/template_ref"):
        properties = renamed.get("properties") or {}
        old = str(properties.get("name") or "")
        if new := renames.get(old):
            renamed["properties"] = {**properties, "name": new}
            if widgets := renamed.get("widgets_values"):
                renamed["widgets_values"] = [new if w == old else w for w in widgets]
    return renamed


def rename_in_files(folder: Path, renames: Mapping[str, str]) -> list[str]:
    """Rewrites the saved JSON files under `folder` that refer to a renamed lab, and names them. One that cannot be read is left as it is."""
    changed: list[str] = []
    for path in sorted(folder.rglob("*.json")):
        try:
            before = json.loads(path.read_text(encoding="utf-8"))
            after = rename_references(before, renames)
            if after != before:
                path.write_text(json.dumps(after), encoding="utf-8")
                changed.append(path.relative_to(folder).with_suffix("").as_posix())
        except (OSError, ValueError) as exc:
            logger.warning(f"Could not update the references in {path}: {exc}")
    return changed
