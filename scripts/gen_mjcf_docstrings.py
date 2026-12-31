# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""Compares the docstrings of the XMLModel classes with MuJoCo's XML reference, as it ships inside the installed `mujoco` package. It only reports: no source file is changed.

Each reference entry is converted from reST to markdown, and a docstring matches when it has the same words in the same order, so markup, links, punctuation and the British spellings in `SPELLING` never count. Math is compared by the names it uses, so a formula written out as plain text can still be reported. A paragraph starting with `**Mojo:**`, and everything after it, is Mojo's own and is left out of the comparison.

Usage:
    python scripts/gen_mjcf_docstrings.py                       # list every docstring that differs
    python scripts/gen_mjcf_docstrings.py FlexContact.adhesion  # show the reference text and the word differences
    python scripts/gen_mjcf_docstrings.py FlexContact           # the same for every docstring of a class
    python scripts/gen_mjcf_docstrings.py --reference path/to/XMLreference.rst

Exits with 1 when any docstring differs or is missing.
"""

from __future__ import annotations

import argparse
import ast
import inspect
import re
import sys
import textwrap
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path
from typing import TYPE_CHECKING, Literal, get_args, get_origin

import mujoco
from check_mjcf_spec_coverage import (
    _extract_field_docstrings,
    collect_xml_model_classes,
    normalize_field_name,
)
from mjcf_python_tree import child_fields
from rich.console import Console
from rich.markup import escape

from mujoco_mojo.mjcf import Mujoco

if TYPE_CHECKING:
    from mujoco_mojo.mjcf.xml_model import XMLModel

console = Console(soft_wrap=True, highlight=False)

REFERENCE = Path(mujoco.__file__).parent / "doc" / "XMLreference.rst"
ONLINE = "https://mujoco.readthedocs.io/en/stable/XMLreference.html"
ROOT = Path(__file__).resolve().parent.parent

# the reference documents what is inside the worldbody under the body element
TAG_ALIASES = {"worldbody": "body"}
SPELLING = {
    "behaviour": "behavior",
    "metre": "meter",
    "millimetre": "millimeter",
    "modelled": "modeled",
    "neighbouring": "neighboring",
}
GREEK = {"Δ": "delta", "θ": "theta", "κ": "kappa", "μ": "mu", "ω": "omega"}
ADMONITIONS = ("admonition", "attention", "important", "note", "tip", "warning")

ANCHOR_RE = re.compile(r"^\.\. _([\w-]+):\s*$")
UNDERLINE_RE = re.compile(r"^([=\-^~'\"])\1{2,}\s*$")
LIST_ITEM_RE = re.compile(r"^(?:[-*]|\d+\.) ")


# --- reading the reference ---


def _described(group: list[str], block: str) -> list[str]:
    """Which of the anchors written one above another the text below them is about.

    The rest are only places to link to, such as the attributes an element shares with another one.

    Returns:
        The anchors the text is about.

    """
    lines = block.splitlines()
    if not lines:
        return group
    if lines[0].startswith(":at:`"):
        names = re.findall(r":at:`([\w-]+)`", lines[0].split(":at-val:")[0])
        named = [a for a in group if any(a.endswith(f"-{n}") for n in names)]
        return named or group[-1:]
    if len(lines) > 1 and UNDERLINE_RE.match(lines[1]):
        return [a for a in group if not any(a.startswith(f"{b}-") for b in group)]
    return group


def parse_reference(text: str) -> dict[str, str]:
    """The reST that describes each anchor, empty for one with no text of its own."""
    entries: dict[str, str] = {}
    group: list[str] = []
    body: list[str] = []

    def close() -> None:
        block = "\n".join(body).strip("\n")
        described = _described(group, block)
        for anchor in group:
            entries[anchor] = block if anchor in described else ""
        group.clear()
        body.clear()

    for line in text.splitlines():
        anchor = ANCHOR_RE.match(line)
        if anchor:
            if any(part.strip() for part in body):
                close()
            group.append(anchor[1])
        elif group:
            body.append(line)
    close()
    return entries


def _strip_headings(lines: list[str]) -> list[str]:
    """Without section titles, their underlines, and the lines naming the attribute being documented."""
    kept: list[str] = []
    for line in lines:
        if UNDERLINE_RE.match(line):
            if kept:
                kept.pop()
            continue
        if line.startswith(":at:`") or re.fullmatch(r"\|[^|]+ attrib list\|", line):
            continue
        kept.append(line)
    return kept


def _directives(lines: list[str]) -> list[str]:
    """Turns admonitions, math and code blocks into markdown and drops every other directive (videos, images, comments)."""
    out: list[str] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        stripped = line.lstrip()
        if stripped != ".." and not stripped.startswith(".. "):
            out.append(line)
            i += 1
            continue

        indent = len(line) - len(stripped)
        j = i + 1
        while j < len(lines) and (
            not lines[j].strip() or len(lines[j]) - len(lines[j].lstrip()) > indent
        ):
            j += 1
        content = textwrap.dedent("\n".join(lines[i + 1 : j])).strip("\n")
        name, separator, argument = stripped[3:].partition("::")
        # options such as `:class: note` configure the directive and are not text
        content = "\n".join(
            part
            for part in content.splitlines()
            if not re.match(r":[\w-]+:( |$)", part)
        ).strip("\n")
        pad = " " * indent
        if separator and name in ADMONITIONS:
            title = f' "{argument.strip()}"' if argument.strip() else ""
            kind = "note" if name == "admonition" else name
            out += [f"{pad}!!! {kind}{title}", ""]
            out += [f"{pad}    {part}" for part in content.splitlines()]
        elif separator and name in ("math", "code-block"):
            fence = "$$" if name == "math" else "```"
            out += [f"{pad}{fence}", *(pad + p for p in content.splitlines())]
            out.append(f"{pad}{fence}")
        out.append("")
        i = j
    return out


def _paragraphs(lines: list[str]) -> str:
    """Joins hard wrapped prose so each paragraph and list item is one line."""
    out: list[str] = []
    open_line = False
    fenced = False
    for line in lines:
        stripped = line.strip()
        if stripped in ("```", "$$"):
            fenced = not fenced
            out.append(line)
            open_line = False
        elif fenced:
            out.append(line)
        elif not stripped:
            out.append("")
            open_line = False
        elif open_line and not LIST_ITEM_RE.match(stripped):
            out[-1] += f" {stripped}"
        else:
            out.append(line.rstrip())
            open_line = not stripped.startswith("!!!")
    return re.sub(r"\n{3,}", "\n\n", "\n".join(out)).strip()


def _inline(text: str, anchors: set[str], links: dict[str, str]) -> str:
    """Converts reST roles, literals and links to markdown. A reference to an entry that Mojo has a docstring for links to its source, and any other to the reference online."""

    def reference(match: re.Match[str]) -> str:
        label: str | None = match["label"]
        target = match["target"]
        if label is None:
            return f"`{target}`"
        label = label.strip()
        if target in links:
            return f"[{label}]({links[target]})"
        return f"[{label}]({ONLINE}#{target})" if target in anchors else label

    text = re.sub(
        r":ref:`(?:(?P<label>[^`<]+)<)?(?P<target>[^`<>]+)>?`", reference, text
    )
    text = re.sub(r":math:`([^`]+)`", r"$\1$", text)
    text = re.sub(r":doc:`([^`<]++)(?:<[^`>]+>)?`", lambda m: m[1].rstrip(), text)
    text = re.sub(r":[\w-]+:`([^`]+)`", r"`\1`", text)
    text = re.sub(
        r"`([^`<]++)<([^`>]+)>`__?", lambda m: f"[{m[1].rstrip()}]({m[2]})", text
    )
    text = re.sub(r"``(.+?)``", r"`\1`", text)
    text = re.sub(r"\|[-*?!@]\||\|br\|", "", text)
    return text.replace("\\ ", "")


def to_markdown(block: str, anchors: set[str], links: dict[str, str]) -> str:
    """Converts a block of the reference's reST to markdown."""
    lines = _strip_headings(block.splitlines())
    # attribute text is indented under its heading line, element text is not
    text = textwrap.dedent("\n".join(_directives(lines))).strip("\n")
    return _inline(_paragraphs(text.splitlines()), anchors, links)


# --- comparing ---


def words(markdown: str) -> list[str]:
    """What is left of a text once everything that is only markup is gone."""
    text = re.split(r"^\s*\*\*Mojo:\*\*", markdown, maxsplit=1, flags=re.MULTILINE)[0]
    text = re.sub(r"\]\([^)]*\)", "]", text)
    text = re.sub(r"^\s*!!! .*$", "", text, flags=re.MULTILINE)
    text = re.sub(r"^```\w+", "```", text, flags=re.MULTILINE)
    text = re.sub(
        r"\\(?:textrm|text|mathrm|mathbf|frac|left|right|le|ge|widehat|hat)\b",
        " ",
        text,
    )
    # a docstring writes a hatted letter as `M_hat`, or as the letter and a combining mark
    text = re.sub(r"(?<=[A-Za-z])_hat\b", "", text).replace("\u0302", "")
    for letter, name in GREEK.items():
        text = text.replace(letter, f" {name} ")
    found = re.findall(r"[^\W_]+", text.lower())
    return [SPELLING.get(word, word) for word in found]


def _is_only_a_pointer(found: list[str]) -> bool:
    """An entry such as `See CSensor.` says nothing a docstring could be held to."""
    return not found or (found[0] == "see" and len(found) <= 4)


@dataclass
class Item:
    """One docstring, under the class that writes it, with every reference entry that could be its source."""

    name: str
    """The class or field that writes the docstring."""
    docstring: str | None
    """The docstring as written."""
    anchors: set[str]
    """The reference anchors it could come from."""
    location: str | None = None
    """Where the docstring is written, as `path/to/file.py#L12` from the repo root."""


def element_paths() -> dict[type[XMLModel], set[tuple[str, ...]]]:
    """The tags leading to each class from the root of a model."""
    paths: dict[type[XMLModel], set[tuple[str, ...]]] = {}
    seen: set[tuple[type[XMLModel], tuple[str, ...]]] = set()
    stack: list[tuple[type[XMLModel], tuple[str, ...]]] = [(Mujoco, ())]
    while stack:
        cls, path = stack.pop()
        # bodies and frames nest forever, so a path is only remembered by its end
        if (cls, path[-3:]) in seen:
            continue
        seen.add((cls, path[-3:]))
        if path:
            paths.setdefault(cls, set()).add(path[-3:])
        for _, children in child_fields(cls):
            for child in children:
                tag = TAG_ALIASES.get(child.tag, child.tag)
                stack.append((child, (*path, tag)))
    return paths


def find_anchors(
    paths: set[tuple[str, ...]], tag: str, name: str | None, anchors: set[str]
) -> set[str]:
    """The entries named for the end of a path to the element, or failing that any path ending in its tag."""
    suffix = [name] if name else []
    found: set[str] = set()
    for path in paths:
        for start in range(len(path)):
            anchor = "-".join([*path[start:], *suffix])
            if anchor in anchors:
                found.add(anchor)
                break
    if found:
        return found
    ending = "-".join([tag, *suffix])
    return {a for a in anchors if a == ending or a.endswith(f"-{ending}")}


def _is_variant(cls: type) -> bool:
    """Whether this is one of Mojo's subclasses for a single element, such as a geom of one shape."""
    tag = getattr(cls, "tag", "")
    return bool(tag) and any(getattr(b, "tag", "") == tag for b in cls.__mro__[1:])


def _location(cls: type, field_name: str | None = None) -> str | None:
    """The file and line of a class, or of one of its fields, in the form of a link to a line of the file."""
    try:
        file = inspect.getsourcefile(cls)
        lines, start = inspect.getsourcelines(cls)
        path = Path(file or "").resolve().relative_to(ROOT).as_posix()
    except (OSError, TypeError, ValueError):
        return None
    line = start
    if field_name:
        body = ast.parse(textwrap.dedent("".join(lines))).body[0]
        if isinstance(body, ast.ClassDef):
            for node in body.body:
                if (
                    isinstance(node, ast.AnnAssign)
                    and isinstance(node.target, ast.Name)
                    and node.target.id == field_name
                ):
                    line = start + node.lineno - 1
    return f"{path}#L{line}"


def link_targets(items: list[Item]) -> dict[str, str]:
    """The source of the docstring that each reference entry belongs to. An entry that could belong to more than one has no target."""
    owners: dict[str, set[str]] = {}
    for item in items:
        for anchor in item.anchors:
            owners.setdefault(anchor, set()).add(item.name)
    by_name = {item.name: item.location for item in items}
    return {
        anchor: location
        for anchor, names in owners.items()
        if len(names) == 1 and (location := by_name[next(iter(names))])
    }


def collect_items(anchors: set[str]) -> list[Item]:
    """Every docstring that has a reference entry to be compared with."""
    paths = element_paths()
    items: dict[str, Item] = {}

    def add(
        name: str, docstring: str | None, found: set[str], location: str | None
    ) -> None:
        item = items.setdefault(name, Item(name, docstring, set(), location))
        item.anchors |= found

    for cls in collect_xml_model_classes():
        # an abstract base such as `_DefaultEntry` declares no tag, and one given to it would hide its subclasses' tags
        declared = getattr(cls, "tag", "")
        tag = TAG_ALIASES.get(declared, declared)
        if not tag:
            continue
        own_paths = paths.get(cls, set())
        # the reference describes elements, so what Mojo says about one of its variants has nothing to match
        if not _is_variant(cls) and (own_docstring := cls.__dict__.get("__doc__")):
            add(
                cls.__name__,
                own_docstring,
                find_anchors(own_paths, tag, None, anchors),
                _location(cls),
            )

        for field_name in cls.attributes:
            field_info = cls.model_fields.get(field_name)
            # a field with one possible value only says which variant the class is
            if field_info is None or (
                get_origin(field_info.annotation) is Literal
                and len(get_args(field_info.annotation)) == 1
            ):
                continue
            owner = next(
                (c for c in cls.__mro__ if field_name in _extract_field_docstrings(c)),
                None,
            )
            if owner and _is_variant(owner):
                continue
            docstring = _extract_field_docstrings(owner)[field_name] if owner else None
            found = find_anchors(
                own_paths, tag, normalize_field_name(field_name), anchors
            )
            add(
                f"{(owner or cls).__name__}.{field_name}",
                docstring,
                found,
                _location(owner or cls, field_name),
            )

    return sorted(items.values(), key=lambda item: item.name)


@dataclass
class Result:
    """A docstring and the reference entry closest to it."""

    item: Item
    """The docstring."""
    anchor: str
    """The reference anchor it was closest to."""
    reference: str
    """The reference text as markdown."""
    ratio: float
    """How alike the two are, from 0 to 1."""


def compare(
    item: Item, entries: dict[str, str], links: dict[str, str]
) -> Result | None:
    """The closest reference entry for a docstring, or `None` when the reference has no text for it."""
    docstring = words(textwrap.dedent(item.docstring or ""))
    best: Result | None = None
    for anchor in sorted(item.anchors):
        reference = to_markdown(entries[anchor], set(entries), links)
        expected = words(reference)
        if _is_only_a_pointer(expected):
            continue
        ratio = SequenceMatcher(None, expected, docstring, autojunk=False).ratio()
        if best is None or ratio > best.ratio:
            best = Result(item, anchor, reference, ratio)
    return best


def word_differences(reference: str, docstring: str) -> list[str]:
    """Describes the words that differ between the reference and the docstring."""
    expected, actual = words(reference), words(docstring)
    matcher = SequenceMatcher(None, expected, actual, autojunk=False)
    out: list[str] = []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            continue
        where = " ".join(expected[max(i1 - 5, 0) : i1]) or "the start"
        out.append(f"[dim]after {escape(where)}[/dim]")
        if i2 > i1:
            out.append(f"  [red]reference: {escape(' '.join(expected[i1:i2]))}[/red]")
        if j2 > j1:
            out.append(f"  [green]docstring: {escape(' '.join(actual[j1:j2]))}[/green]")
    return out


def show(result: Result) -> None:
    """Prints the reference text and the differences."""
    console.rule(f"{result.item.name}  ({result.anchor}, {result.ratio:.0%})")
    console.print(result.reference, markup=False)
    console.print()
    for line in word_differences(
        result.reference, textwrap.dedent(result.item.docstring or "")
    ):
        console.print(line)


def main() -> None:
    """Reports the docstrings that differ from the XML reference."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").strip().split("\n")[0])
    parser.add_argument("names", nargs="*", help="`Class` or `Class.field` to show")
    parser.add_argument("--reference", type=Path, default=REFERENCE)
    arguments = parser.parse_args()

    entries = parse_reference(arguments.reference.read_text(encoding="utf-8"))
    items = collect_items(set(entries))
    links = link_targets(items)
    if arguments.names:
        wanted = set(arguments.names)
        items = [i for i in items if wanted & {i.name, i.name.partition(".")[0]}]
        if not items:
            parser.error(f"no docstring is named {', '.join(arguments.names)}")

    results = [(item, compare(item, entries, links)) for item in items]
    compared = [result for _, result in results if result]
    missing = [r for r in compared if not r.item.docstring]
    differing = [r for r in compared if r.item.docstring and r.ratio < 1]

    if arguments.names:
        for result in missing + differing:
            show(result)
    else:
        for result in missing:
            console.print(f"[red]missing[/red]  {result.item.name}  ({result.anchor})")
        for result in sorted(differing, key=lambda r: (r.ratio, r.item.name)):
            # rounded down, so a difference of one word never reads as 100%
            console.print(
                f"{int(result.ratio * 100):>5}%   {result.item.name}  [dim]({result.anchor})[/dim]"
            )

    console.print(
        f"\n{len(compared) - len(missing) - len(differing)} match, {len(differing)} differ, {len(missing)} are missing, and {len(results) - len(compared)} have no reference text"
    )
    sys.exit(1 if missing or differing else 0)


if __name__ == "__main__":
    main()
