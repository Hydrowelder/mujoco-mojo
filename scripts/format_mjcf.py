# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""Puts the `attributes` of each MJCF class, and the fields the class declares, in the order MuJoCo's XML reference lists them.

The order comes from `XMLreference.rst` as it ships inside the installed `mujoco` package, read by the same parser as `check_mjcf_spec_coverage.py`. An entry the reference does not list (Mojo's own, or a `children` field) stays in its own place while the others trade places around it. A class that several elements share (a sensor base, for one) is ordered by the element that lists the most of its attributes, and is left alone when another element disagrees.

Only the order of what is already written changes: an entry in `attributes` or a field together with its docstring and the comments directly above it. An inherited entry (`*TendonBase.attributes`) stays where it is, and so does the order between a class and its base, so `check_mjcf_spec_coverage.py` can still report a mismatch that is left.

Fields are validated in the order they are declared, so run the tests after a rewrite.

Usage:
    python scripts/format_mjcf.py                  # rewrite the files
    python scripts/format_mjcf.py --check          # list what would move, exit 1 when anything would
    python scripts/format_mjcf.py --check --diff   # the same, with the changes as a diff
    python scripts/format_mjcf.py --reference path/to/XMLreference.rst
"""

from __future__ import annotations

import argparse
import ast
import difflib
import inspect
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from itertools import pairwise
from pathlib import Path
from typing import TYPE_CHECKING

import mujoco
from check_mjcf_spec_coverage import (
    SpecElement,
    _out_of_place,
    _spec_ranks,
    collect_xml_model_classes,
    merge_by_bare_name,
    normalize_field_name,
    parse_spec,
)
from rich.console import Console
from rich.markup import escape
from rich.syntax import Syntax

if TYPE_CHECKING:
    from mujoco_mojo.mjcf.xml_model import XMLModel

console = Console(soft_wrap=True, highlight=False)

REFERENCE = Path(mujoco.__file__).parent / "doc" / "XMLreference.rst"
ROOT = Path(__file__).resolve().parent.parent


@dataclass
class Edit:
    """Replaces the lines `start` up to `end` (0-based, `end` not included)."""

    start: int
    """First line replaced, counted from 1."""
    end: int
    """Last line replaced, counted from 1."""
    lines: list[str]
    """The lines that replace them."""


@dataclass
class Note:
    """A move made, or one skipped, in a class."""

    owner: str
    """The class the note is about."""
    kind: str
    """`attributes` or `fields`."""
    text: str
    """What moved, or why nothing did."""


@dataclass
class FileChange:
    """What reordering does to one file."""

    path: Path
    """The file."""
    old: str
    """The text before."""
    new: str
    """The text after."""
    moves: list[Note] = field(default_factory=list)
    """What was reordered."""
    skips: list[Note] = field(default_factory=list)
    """What had to stay as it was."""


@dataclass
class Unit:
    """A field with its docstring and the comments directly above it."""

    name: str
    """The field's name."""
    start: int
    """First line, counted from 1."""
    end: int
    """Last line, counted from 1."""
    first_stmt: int
    """Index of the field's first statement in the class body."""
    last_stmt: int
    """Index of the field's last statement in the class body."""


# --- deciding the order ---


def descendant_tags(
    classes: list[type[XMLModel]],
) -> dict[type[XMLModel], set[str]]:
    """The tags of a class and of everything built on it, since a base class is ordered for all of them."""
    tags: dict[type[XMLModel], set[str]] = {}
    for cls in classes:
        found = {cls.tag} if cls.tag else set()
        stack: list[type[XMLModel]] = [cls]
        seen: set[type[XMLModel]] = set()
        while stack:
            for sub in stack.pop().__subclasses__():
                if sub not in seen:
                    seen.add(sub)
                    stack.append(sub)
                    if sub.tag:
                        found.add(sub.tag)
        tags[cls] = found
    return tags


def sorted_groups(names: list[str], ranks: dict[str, int]) -> list[int]:
    """The indexes of `names` in the reference's order. The names the reference lists trade places among themselves, and one it does not list stays in its own place."""
    listed = [index for index, name in enumerate(names) if name in ranks]
    order = list(range(len(names)))
    for slot, index in zip(
        listed, sorted(listed, key=lambda i: ranks[names[i]]), strict=True
    ):
        order[slot] = index
    return order


def plan_order(
    names: list[str], tags: set[str], spec: dict[str, SpecElement]
) -> tuple[list[int] | None, list[str], str | None]:
    """The new order as indexes, the names that move and, when the class has to stay as it is, why."""
    normalized = [normalize_field_name(n) for n in names]
    candidates = [_spec_ranks(spec[t]) for t in sorted(tags) if t in spec]
    if not candidates:
        return None, [], None
    ranks = max(candidates, key=lambda r: sum(n in r for n in normalized))
    order = sorted_groups(normalized, ranks)
    if order == list(range(len(names))):
        return None, [], None
    result = [normalized[i] for i in order]
    if any(_out_of_place(result, other)[0] for other in candidates):
        return None, [], "the elements that share this class disagree on the order"
    return order, _out_of_place(normalized, ranks)[0], None


# --- the attributes tuple ---


def _attributes_tuple(stmt: ast.stmt) -> ast.Tuple | None:
    target: ast.expr | None = None
    if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
        target = stmt.targets[0]
    elif isinstance(stmt, ast.AnnAssign):
        target = stmt.target
    if (
        isinstance(target, ast.Name)
        and target.id == "attributes"
        and isinstance(stmt, (ast.Assign, ast.AnnAssign))
        and isinstance(stmt.value, ast.Tuple)
    ):
        return stmt.value
    return None


def _is_text(node: ast.expr) -> bool:
    return isinstance(node, ast.Constant) and isinstance(node.value, str)


def _text_runs(elements: list[ast.expr]) -> list[list[int]]:
    """Indexes of the entries written as strings, in runs. An inherited entry ends a run."""
    runs: list[list[int]] = []
    for index, element in enumerate(elements):
        if not _is_text(element):
            continue
        if runs and runs[-1][-1] == index - 1:
            runs[-1].append(index)
        else:
            runs.append([index])
    return runs


def plan_tuple(
    lines: list[str],
    value: ast.Tuple,
    owner: str,
    tags: set[str],
    spec: dict[str, SpecElement],
) -> tuple[list[Edit], list[Note], list[Note]]:
    """Plans the reordering of an `attributes` tuple."""
    edits: list[Edit] = []
    moves: list[Note] = []
    skips: list[Note] = []
    elements = value.elts
    one_per_line = (
        value.lineno < elements[0].lineno
        and value.end_lineno is not None
        and value.end_lineno > (elements[-1].end_lineno or 0)
        and all(
            elements[i].lineno > (elements[i - 1].end_lineno or 0)
            for i in range(1, len(elements))
        )
    )
    for run in _text_runs(elements):
        if len(run) < 2:
            continue
        names = [str(getattr(elements[i], "value", "")) for i in run]
        order, moved, reason = plan_order(names, tags, spec)
        if reason:
            skips.append(Note(owner, "attributes", reason))
        if order is None:
            continue
        if one_per_line:
            chunks = []
            for i in run:
                start = (elements[i - 1].end_lineno or 0) + 1 if i else value.lineno + 1
                chunks.append(lines[start - 1 : elements[i].end_lineno])
            if not all(
                chunk and chunk[-1].split("#")[0].rstrip().endswith(",")
                for chunk in chunks
            ):
                skips.append(
                    Note(owner, "attributes", "an entry has no trailing comma")
                )
                continue
            first = (
                (elements[run[0] - 1].end_lineno or 0) + 1
                if run[0]
                else value.lineno + 1
            )
            edits.append(
                Edit(
                    first - 1,
                    elements[run[-1]].end_lineno or 0,
                    [line for i in order for line in chunks[i]],
                )
            )
        elif value.lineno == value.end_lineno:
            line = lines[value.lineno - 1]
            segments = [
                line[e.col_offset : e.end_col_offset or e.col_offset] for e in elements
            ]
            reordered = [segments[run[i]] for i in order]
            for slot, text in zip(run, reordered, strict=True):
                segments[slot] = text
            trailing = line[: (value.end_col_offset or 1) - 1].rstrip().endswith(",")
            edits.append(
                Edit(
                    value.lineno - 1,
                    value.lineno,
                    [
                        f"{line[: value.col_offset]}({', '.join(segments)}{',' if trailing else ''}){line[value.end_col_offset :]}"
                    ],
                )
            )
        else:
            skips.append(
                Note(owner, "attributes", "the tuple is not one entry per line")
            )
            continue
        moves.append(Note(owner, "attributes", ", ".join(moved)))
    return edits, moves, skips


# --- the field declarations ---


def field_runs(node: ast.ClassDef, lines: list[str]) -> list[list[Unit]]:
    """The fields a class declares, in runs of fields with nothing else between them."""
    runs: list[list[Unit]] = []
    body = node.body
    index = 0
    while index < len(body):
        stmt = body[index]
        if not (
            isinstance(stmt, ast.AnnAssign)
            and isinstance(stmt.target, ast.Name)
            and not stmt.target.id.startswith("_")
            and "ClassVar" not in ast.unparse(stmt.annotation)
        ):
            index += 1
            continue
        last = index
        end = stmt.end_lineno or stmt.lineno
        following = body[index + 1] if index + 1 < len(body) else None
        if (
            isinstance(following, ast.Expr)
            and isinstance(following.value, ast.Constant)
            and isinstance(following.value.value, str)
        ):
            last = index + 1
            end = following.end_lineno or following.lineno
        previous_end = (body[index - 1].end_lineno or 0) if index else node.lineno
        start = stmt.lineno
        while start - 1 > previous_end and lines[start - 2].lstrip().startswith("#"):
            start -= 1
        unit = Unit(stmt.target.id, start, end, index, last)
        if runs and runs[-1][-1].last_stmt == index - 1:
            runs[-1].append(unit)
        else:
            runs.append([unit])
        index = last + 1
    return runs


def plan_fields(
    lines: list[str],
    node: ast.ClassDef,
    tags: set[str],
    spec: dict[str, SpecElement],
) -> tuple[list[Edit], list[Note], list[Note]]:
    """Plans the reordering of a class's fields."""
    edits: list[Edit] = []
    moves: list[Note] = []
    skips: list[Note] = []
    for run in field_runs(node, lines):
        if len(run) < 2:
            continue
        order, moved, reason = plan_order([u.name for u in run], tags, spec)
        if reason:
            skips.append(Note(node.name, "fields", reason))
        if order is None:
            continue
        new: list[str] = []
        for slot, source in enumerate(order):
            unit = run[source]
            new.extend(lines[unit.start - 1 : unit.end])
            if slot < len(run) - 1:
                # the gaps stay where they were, so the spacing of the class does not change
                new.extend(lines[run[slot].end : run[slot + 1].start - 1])
        edits.append(Edit(run[0].start - 1, run[-1].end, new))
        moves.append(Note(node.name, "fields", ", ".join(moved)))
    return edits, moves, skips


# --- files ---


def apply(lines: list[str], edits: list[Edit]) -> list[str] | None:
    """The lines with every edit made, or `None` when two edits touch the same lines."""
    ordered = sorted(edits, key=lambda e: e.start)
    if any(a.end > b.start for a, b in pairwise(ordered)):
        return None
    result = list(lines)
    for edit in reversed(ordered):
        result[edit.start : edit.end] = edit.lines
    return result


def plan_file(
    path: Path,
    classes: dict[str, type[XMLModel]],
    tags: dict[type[XMLModel], set[str]],
    spec: dict[str, SpecElement],
) -> FileChange | None:
    """Plans the reordering of every class in a file, or None when nothing changes."""
    old = path.read_text(encoding="utf-8")
    lines = old.splitlines(keepends=True)
    change = FileChange(path, old, old)
    edits: list[Edit] = []
    for node in ast.walk(ast.parse(old)):
        if not isinstance(node, ast.ClassDef) or node.name not in classes:
            continue
        class_tags = tags[classes[node.name]]
        if not class_tags:
            continue
        for stmt in node.body:
            value = _attributes_tuple(stmt)
            if value is not None and value.elts:
                found = plan_tuple(lines, value, node.name, class_tags, spec)
                edits += found[0]
                change.moves += found[1]
                change.skips += found[2]
        found = plan_fields(lines, node, class_tags, spec)
        edits += found[0]
        change.moves += found[1]
        change.skips += found[2]
    if not edits:
        return change if change.skips else None
    result = apply(lines, edits)
    if result is None:
        change.skips.append(Note("", "", "two changes touch the same lines"))
        change.moves.clear()
        return change
    change.new = "".join(result)
    try:
        ast.parse(change.new)
    except SyntaxError as error:
        change.skips.append(Note("", "", f"the result does not parse ({error})"))
        change.new = old
        change.moves.clear()
    return change


def main() -> None:
    """Reorders the MJCF classes to match the XML reference, or checks that they do."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").strip().split("\n")[0])
    parser.add_argument(
        "--check",
        action="store_true",
        help="change nothing, and exit 1 when a file would change",
    )
    parser.add_argument(
        "--diff", action="store_true", help="show each change as a diff"
    )
    parser.add_argument("--reference", type=Path, default=REFERENCE)
    arguments = parser.parse_args()

    spec = merge_by_bare_name(
        parse_spec(arguments.reference.read_text(encoding="utf-8"))
    )
    classes = collect_xml_model_classes()
    tags = descendant_tags(classes)
    by_file: dict[Path, dict[str, type[XMLModel]]] = defaultdict(dict)
    for cls in classes:
        source = inspect.getsourcefile(cls)
        if source:
            by_file[Path(source).resolve()][cls.__name__] = cls

    changes = [
        change
        for path in sorted(by_file)
        if (change := plan_file(path, by_file[path], tags, spec))
    ]
    changed = [c for c in changes if c.new != c.old]
    for change in changes:
        relative = change.path.relative_to(ROOT).as_posix()
        console.rule(f"[bold]{escape(relative)}[/bold]", align="left")
        for note in change.moves:
            console.print(
                f"  [cyan]{escape(note.owner)}[/cyan] {note.kind}: moves [bold yellow]{escape(note.text)}[/bold yellow]"
            )
        for note in change.skips:
            where = f"{escape(note.owner)} {note.kind}: " if note.owner else ""
            console.print(f"  [dim]{where}left as it is, {escape(note.text)}[/dim]")
        if arguments.diff and change.new != change.old:
            diff = "".join(
                difflib.unified_diff(
                    change.old.splitlines(keepends=True),
                    change.new.splitlines(keepends=True),
                    relative,
                    relative,
                )
            )
            console.print(Syntax(diff, "diff", background_color="default"))

    moved = sum(len(c.moves) for c in changed)
    skipped = sum(len(c.skips) for c in changes)
    if arguments.check:
        console.print(
            f"\n{moved} orders in {len(changed)} files would change, and {skipped} are left as they are"
        )
        sys.exit(1 if changed else 0)
    for change in changed:
        change.path.write_text(change.new, encoding="utf-8")
    console.print(
        f"\n[green]Changed {moved} orders in {len(changed)} files[/green], and {skipped} are left as they are. Run the tests and `ruff format`."
    )


if __name__ == "__main__":
    main()
