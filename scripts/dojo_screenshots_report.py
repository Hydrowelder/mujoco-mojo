# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""The page `gen_dojo_screenshots.py` writes beside its diff pictures: the tree of states and shots, with what each looked like in both themes and what changed. It needs no server, so it opens from the file system.

It lives apart from the script, which needs Playwright, so it can be tested without a browser.
"""

from __future__ import annotations

import json
import os
import shutil
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path

TEMPLATE = Path(__file__).with_suffix(".html")
PAGE = "index.html"
"""The report, in the folder of the diff pictures."""
BEFORE = "before"
"""The folder of the committed images that the ones in the docs differ from."""
STEPS = "steps"
"""The folder of the pictures of the states."""


@dataclass(frozen=True)
class Node:
    """A state or a shot of the tree."""

    id: str
    """What identifies the node in the report."""
    kind: str
    """`state` or `shot`."""
    name: str
    """The name of the state or shot."""
    parent: str | None
    """The id of the state it starts from."""
    describe: str
    """What the state or shot does."""
    path: str
    """The page it starts on."""
    job: str
    """The kind of job it needs."""


def picture_path(name: str, theme: str) -> str:
    """Where the picture of the shot or state `name` is in `theme`, under a folder of pictures. The theme's folder goes after the guide a shot's name begins with, as in `monitor/light/view.webp`."""
    guide, _, stem = name.rpartition("/")
    return Path(guide, theme, f"{stem}.webp").as_posix()


def clear_report(folder: Path, subfolders: Iterable[str]) -> None:
    """Deletes what an earlier run left in `folder`, and nothing that a run does not write. `subfolders` are the ones its pictures of changes are in."""
    for name in (*subfolders, BEFORE, STEPS):
        shutil.rmtree(folder / name, ignore_errors=True)
    (folder / PAGE).unlink(missing_ok=True)


def images_of(
    node: Node, folder: Path, docs: Path, themes: Iterable[str]
) -> dict[str, dict[str, str]]:
    """The pictures there are of `node` in each theme, as addresses from `folder`: `after` (what it looks like now), and where a shot differs from the last commit, `before` and `diff`."""
    found: dict[str, dict[str, str]] = {}
    for theme in themes:
        name = Path(picture_path(node.name, theme))
        files = (
            {"after": folder / STEPS / name}
            if node.kind == "state"
            else {
                "after": docs / name,
                "before": folder / BEFORE / name,
                "diff": folder / name.with_suffix(".png"),
            }
        )
        found[theme] = {
            key: Path(os.path.relpath(file, folder)).as_posix()
            for key, file in files.items()
            if file.exists()
        }
    return found


def write_report(
    folder: Path,
    nodes: Iterable[Node],
    docs: Path,
    themes: Iterable[str],
    failures: dict[str, str],
    changed: Iterable[str],
    new: Iterable[str],
) -> Path:
    """Writes the report of a run into `folder` and returns it. `failures` is why each node id failed. `changed` are the images of `docs` that differ from the last commit and `new` the ones it does not have, both as `<folder>/<theme>/<name>.webp`."""
    themes = tuple(themes)
    marked = {"changed": set(changed), "new": set(new)}
    entries = []
    for node in nodes:
        images = images_of(node, folder, docs, themes)
        status = "same"
        if node.id in failures:
            status = "failed"
        elif node.kind == "shot":
            names = {picture_path(node.name, theme) for theme in themes}
            status = next((s for s, found in marked.items() if names & found), status)
        entries.append(
            {
                **asdict(node),
                "status": status,
                "error": failures.get(node.id, ""),
                "images": images,
            }
        )
    # a `<` in a description or an error must not end the script element that holds the data
    data = json.dumps({"themes": themes, "nodes": entries}).replace("<", "\\u003c")
    folder.mkdir(parents=True, exist_ok=True)
    page = folder / PAGE
    page.write_text(
        TEMPLATE.read_text(encoding="utf-8").replace("__DATA__", data), encoding="utf-8"
    )
    return page
