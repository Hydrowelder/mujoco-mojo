# SPDX-FileCopyrightText: 2021 DeepMind Technologies Limited
# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0
# SPDX-License-Identifier: CC-BY-4.0

"""Replacing `<include>` elements with what their files hold, as MuJoCo does before it reads a model."""

from __future__ import annotations

from pathlib import Path
from xml.etree.ElementTree import Element, ParseError

from defusedxml import ElementTree

from mujoco_mojo.utils.log import get_logger

logger = get_logger(__name__)

__all__ = ["expand_includes"]

# the elements whose files MuJoCo also looks for beside the file that holds them
_ASSET_TAGS = ("flexcomp", "hfield", "mesh", "skin", "texture")

_FILE_ATTRIBUTES = (
    "file",
    "fileright",
    "fileleft",
    "fileup",
    "filedown",
    "filefront",
    "fileback",
)


def _refuse(msg: str) -> ValueError:
    logger.error(msg)
    return ValueError(msg)


def _included(element: Element, base: Path, folder: Path, seen: set[Path]) -> Path:
    """The file an `<include>` names, looked for beside the model file and then beside the file that includes it."""
    name = element.get("file")
    if name is None or len(element) or element.keys() != ["file"]:
        raise _refuse("An <include> takes a file and nothing else.")
    for path in (base / name, folder / name):
        if path.is_file():
            if path.resolve() in seen:
                raise _refuse(f"{path} is included more than once.")
            seen.add(path.resolve())
            return path
    raise _refuse(f"The included file {name!r} was not found.")


def _splice(
    element: Element,
    base: Path,
    folder: Path,
    seen: set[Path],
    moved: list[tuple[Element, Path]],
) -> None:
    """Replaces the includes under `element`, adding to `moved` what came from a folder other than `base`."""
    children: list[Element] = []
    for child in element:
        if child.tag != "include":
            _splice(child, base, folder, seen, moved)
            if folder != base:
                moved.append((child, folder))
            children.append(child)
            continue

        path = _included(child, base, folder, seen)
        try:
            root = ElementTree.parse(path).getroot()
        except ParseError as error:
            msg = f"The included file {path} is not well formed: {error}."
            raise _refuse(msg) from error
        if not len(root):
            raise _refuse(f"The included file {path} holds no elements.")
        # the root only wraps what is included, whatever its tag
        _splice(root, base, path.parent, seen, moved)
        children.extend(root)
    element[:] = children


def _follow_assets(
    root: Element, base: Path, moved: list[tuple[Element, Path]]
) -> None:
    """Points an included element's file at the one beside its own XML file, where the compiler's folder lacks it."""
    folders = {
        key: value
        for compiler in root.findall("compiler")
        for key, value in compiler.items()
        if key in ("assetdir", "meshdir", "texturedir")
    }
    for element, folder in moved:
        if element.tag not in _ASSET_TAGS:
            continue
        key = "texturedir" if element.tag == "texture" else "meshdir"
        directory = folders.get(key, folders.get("assetdir", ""))
        for attribute in _FILE_ATTRIBUTES:
            name = element.get(attribute)
            if (
                name
                and not (base / directory / name).is_file()
                and (folder / name).is_file()
            ):
                element.set(attribute, str((folder / name).resolve()))


def expand_includes(root: Element, path: Path | None) -> None:
    """Replaces every `<include>` of a document, in place.

    Args:
        root: The root element of the document.
        path: The file the document was read from, or `None` for XML text, whose includes are relative to the working directory.

    Raises:
        ValueError: If an include has no file, names one that is missing, empty, or not well formed, or names one that was already included.

    """
    base = Path() if path is None else path.resolve().parent
    seen = set() if path is None else {path.resolve()}
    moved: list[tuple[Element, Path]] = []
    _splice(root, base, base, seen, moved)
    _follow_assets(root, base, moved)
