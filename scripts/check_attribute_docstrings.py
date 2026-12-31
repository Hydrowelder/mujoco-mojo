# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""Fails when a public class attribute has no docstring, which Ruff has no rule for.

An attribute's docstring is the string on the line after it, which is what Pydantic reads with `use_attribute_docstrings` and what the API reference shows.

Usage:
    python scripts/check_attribute_docstrings.py                 # check the package and the scripts
    python scripts/check_attribute_docstrings.py path/to/file.py  # check these files only

Exits with 1 when any attribute has no docstring.
"""

from __future__ import annotations

import ast
import sys
from collections.abc import Iterator
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CHECKED = ("src/mujoco_mojo", "scripts")
# configuration that Pydantic reads, not data of the class
EXEMPT = {"model_config"}
# what each XMLModel subclass sets for the XML writer, documented on XMLModel
EXEMPT_OVERRIDES = {"tag", "attributes"}
# enums whose member names say all there is to say
EXEMPT_CLASSES = {"Color"}


def _names(node: ast.stmt) -> list[str]:
    """The public names an assignment in a class body creates."""
    if isinstance(node, ast.AnnAssign):
        targets, exempt = [node.target], EXEMPT
    elif isinstance(node, ast.Assign):
        targets, exempt = node.targets, EXEMPT | EXEMPT_OVERRIDES
    else:
        return []
    return [
        target.id
        for target in targets
        if isinstance(target, ast.Name)
        and not target.id.startswith("_")
        and target.id not in exempt
    ]


def _has_description(node: ast.stmt) -> bool:
    """Whether a Pydantic `Field` in the statement already describes the attribute."""
    return any(
        isinstance(call, ast.Call)
        and getattr(call.func, "id", getattr(call.func, "attr", None)) == "Field"
        and any(keyword.arg == "description" for keyword in call.keywords)
        for call in ast.walk(node)
    )


def _is_docstring(node: ast.stmt | None) -> bool:
    """Whether a statement is a bare string."""
    return (
        isinstance(node, ast.Expr)
        and isinstance(node.value, ast.Constant)
        and isinstance(node.value.value, str)
    )


def undocumented(tree: ast.Module) -> Iterator[tuple[int, str]]:
    """The line and `Class.attribute` of each public attribute without a docstring."""
    for cls in ast.walk(tree):
        if (
            not isinstance(cls, ast.ClassDef)
            or cls.name.startswith("_")
            or cls.name in EXEMPT_CLASSES
        ):
            continue
        for node, following in zip(cls.body, [*cls.body[1:], None], strict=True):
            if _is_docstring(following) or _has_description(node):
                continue
            for name in _names(node):
                yield node.lineno, f"{cls.name}.{name}"


def main(argv: list[str]) -> int:
    """Prints every attribute without a docstring and returns the exit code."""
    paths = [Path(arg) for arg in argv] or [
        path for folder in CHECKED for path in sorted((ROOT / folder).rglob("*.py"))
    ]
    missing = 0
    for path in paths:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for line, name in undocumented(tree):
            print(f"{path}:{line}: {name} has no docstring")
            missing += 1
    if missing:
        print(f"{missing} attributes without a docstring")
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
