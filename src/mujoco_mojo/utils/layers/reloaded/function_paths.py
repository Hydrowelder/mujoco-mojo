# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""Reads the import path of a function as it is typed, to say whether the file and the function are there and what could come next, without importing anything: the path is followed through the folders and the source of the files, since importing runs the user's code, which a keystroke must not do."""

from __future__ import annotations

import ast
import os
import sys
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

__all__ = [
    "FunctionCheck",
    "check_function",
    "function_candidates",
    "path_candidates",
]

MAX_CANDIDATES = 8
"""The most completions that are worked out for a path."""

_SKIPPED_FOLDERS = frozenset(
    {"__pycache__", "node_modules", "site-packages", "venv", "env"}
)
"""Folders that never hold the user's own functions, so they are not offered."""

Kind = Literal["function", "class", "data", "import", "value"]


class FunctionCheck(BaseModel):
    """What reading a function's import path found."""

    model_config = ConfigDict(frozen=True)

    ok: bool
    """Whether the file and the function are there."""
    message: str
    """What was found, or what is missing, in a few words."""


class Entry(BaseModel):
    """A name a module defines at its top level, or a class defines in its body."""

    kind: Kind
    """What it is: a function, a class, a literal value (`data`), an imported name, or anything else assigned (`value`)."""
    members: dict[str, Entry] = Field(default_factory=dict)
    """The names a class defines."""


Entry.model_rebuild()


class Module(BaseModel):
    """Where a module is on disk."""

    file: Path | None
    """Its source, or `None` for a namespace package, which is only a folder."""
    folder: Path | None
    """The folder of a package, or `None` for a module that is a single file."""


# what each file defined when it was last read, with the size and time of the file it was read from
_READ: dict[Path, tuple[tuple[int, int], dict[str, Entry]]] = {}


def _target_names(target: ast.expr) -> list[str]:
    """The names an assignment target binds."""
    if isinstance(target, ast.Name):
        return [target.id]
    if isinstance(target, ast.Tuple | ast.List):
        return [name for item in target.elts for name in _target_names(item)]
    return []


def _collect(body: list[ast.stmt]) -> dict[str, Entry]:
    """The names a block of statements defines, including those under an `if`, `try` or `with`, which is where a module puts what depends on how it runs."""
    names: dict[str, Entry] = {}
    for node in body:
        match node:
            case ast.FunctionDef() | ast.AsyncFunctionDef():
                names[node.name] = Entry(kind="function")
            case ast.ClassDef():
                names[node.name] = Entry(kind="class", members=_collect(node.body))
            case ast.Assign():
                kind: Kind = (
                    "data"
                    if isinstance(
                        node.value,
                        ast.Constant | ast.List | ast.Dict | ast.Tuple | ast.Set,
                    )
                    else "value"
                )
                for target in node.targets:
                    for name in _target_names(target):
                        names[name] = Entry(kind=kind)
            case ast.AnnAssign() if node.value is not None:
                for name in _target_names(node.target):
                    names[name] = Entry(kind="value")
            case ast.Import():
                for alias in node.names:
                    names[alias.asname or alias.name.partition(".")[0]] = Entry(
                        kind="import"
                    )
            case ast.ImportFrom():
                for alias in node.names:
                    if alias.name != "*":
                        names[alias.asname or alias.name] = Entry(kind="import")
            case ast.With() | ast.AsyncWith():
                names.update(_collect(node.body))
            case ast.If() | ast.For() | ast.While():
                names.update(_collect(node.body))
                names.update(_collect(node.orelse))
            case ast.Try() | ast.TryStar():
                names.update(_collect(node.body))
                for handler in node.handlers:
                    names.update(_collect(handler.body))
                names.update(_collect(node.orelse))
                names.update(_collect(node.finalbody))
    return names


def read_names(file: Path) -> dict[str, Entry]:
    """The names the Python file defines at its top level, read from its source and not by importing it. Raises `OSError` when it cannot be read and `SyntaxError` when it is not Python."""
    stat = file.stat()
    stamp = (stat.st_size, stat.st_mtime_ns)
    read = _READ.get(file)
    if read is not None and read[0] == stamp:
        return read[1]
    names = _collect(ast.parse(file.read_text(encoding="utf-8"), str(file)).body)
    _READ[file] = (stamp, names)
    return names


def search_roots(root: Path) -> list[Path]:
    """The folders a module is looked for in: `root` first, which is where Reloaded was started, then the rest of `sys.path`, as importing does."""
    roots = [root]
    for entry in sys.path:
        folder = Path(entry or ".")
        folder = folder if folder.is_absolute() else root / folder
        if folder.is_dir() and folder not in roots:
            roots.append(folder)
    return roots


def find_module(parts: list[str], roots: list[Path]) -> Module | None:
    """Where the module with the dotted name `parts` is, or `None`. A module or a package with an `__init__.py` wins over a folder alone, which is a namespace package, as it does for importing."""
    namespace: Module | None = None
    for root in roots:
        folder = root.joinpath(*parts[:-1])
        file = folder / f"{parts[-1]}.py"
        package = folder / parts[-1]
        if file.is_file():
            return Module(file=file, folder=None)
        if (package / "__init__.py").is_file():
            return Module(file=package / "__init__.py", folder=package)
        if package.is_dir() and namespace is None:
            namespace = Module(file=None, folder=package)
    return namespace


def _entries(folder: Path) -> list[os.DirEntry[str]]:
    """What a folder holds, or nothing when it cannot be read."""
    try:
        with os.scandir(folder) as scan:
            return list(scan)
    except OSError:
        return []


def _visible(name: str, partial: str) -> bool:
    """Whether a file or folder is one to offer for `partial`: it starts with it, and a hidden one only when `partial` starts with a dot, a private one only when it starts with an underscore."""
    if not name.startswith(partial):
        return False
    if name.startswith(".") and not partial.startswith("."):
        return False
    return not (name.startswith("_") and not partial.startswith("_"))


def path_candidates(
    text: str,
    root: Path,
    suffixes: tuple[str, ...] | None = None,
    *,
    after_file: str = "",
) -> list[str]:
    """What `text` could be completed to as the path of a file: its folder's files that start with the end of it, and folders (with a slash). Only a file that ends in one of `suffixes` is offered when they are given, and `after_file` is added to the name of a file, such as the colon that comes before the function. Each completion is the whole of `text` with the rest added, so `~` and a relative start are kept as they were typed."""
    cut = max(text.rfind("/"), text.rfind(os.sep))
    prefix, partial = text[: cut + 1], text[cut + 1 :]
    folder = Path(prefix).expanduser() if prefix else Path()
    folder = folder if folder.is_absolute() else root / folder
    found: list[tuple[bool, str]] = []
    for entry in _entries(folder):
        name = entry.name
        # a function file is not offered by its private name, which any file may be
        if name in _SKIPPED_FOLDERS or not (
            _visible(name, partial)
            if suffixes
            else name.startswith(partial) and (partial or not name.startswith("."))
        ):
            continue
        if entry.is_dir():
            found.append((False, f"{prefix}{name}/"))
        elif suffixes is None or name.endswith(suffixes):
            found.append((True, f"{prefix}{name}{after_file}"))
    # folders first, each kind in order of name
    found.sort(key=lambda item: (item[0], item[1]))
    return [text_ for _, text_ in found if text_ != text][:MAX_CANDIDATES]


def _is_file_reference(target: str) -> bool:
    """Whether `target` names a Python file and not a module, as the loader decides it: it ends in `.py` or holds a path separator."""
    return target.lower().endswith(".py") or "/" in target or os.sep in target


def _file_in(target: str, root: Path) -> Path:
    """The file a path names, which is read from `root` when it is relative."""
    path = Path(target).expanduser()
    return path if path.is_absolute() else root / path


def _walk(names: dict[str, Entry], attribute: list[str], where: str) -> FunctionCheck:
    """Follows an attribute path (`Class.method`) through the names a module defines."""
    here = names
    for place, part in enumerate(attribute):
        entry = here.get(part)
        if entry is None:
            return FunctionCheck(ok=False, message=f"no `{part}` in {where}")
        last = place == len(attribute) - 1
        if last:
            if entry.kind == "data":
                return FunctionCheck(
                    ok=False, message=f"`{part}` is a value, not a function"
                )
            return FunctionCheck(
                ok=True,
                message={
                    "class": "found (a class)",
                    "import": "found (imported)",
                }.get(entry.kind, "found"),
            )
        if entry.kind == "class":
            here, where = entry.members, f"class {part}"
        elif entry.kind in ("import", "value"):
            # a name that comes from somewhere else cannot be followed without importing it
            return FunctionCheck(ok=True, message="found")
        else:
            return FunctionCheck(
                ok=False,
                message=f"`{part}` has no `{attribute[place + 1]}`",
            )
    return FunctionCheck(ok=False, message="name the function")


def _read(file: Path) -> dict[str, Entry] | FunctionCheck:
    """The names a file defines, or why they could not be read."""
    try:
        return read_names(file)
    except SyntaxError as e:
        return FunctionCheck(ok=False, message=f"syntax error on line {e.lineno}")
    except (OSError, UnicodeDecodeError):
        return FunctionCheck(ok=False, message="file cannot be read")


def _split_colon(text: str) -> tuple[str, list[str]]:
    """A path split at its last colon into the module or file and the attribute path. An attribute path holds no colon, so the last one splits, which leaves a Windows drive letter in the file."""
    target, _, attribute = text.rpartition(":")
    return target, attribute.split(".")


def check_function(text: str, root: Path) -> FunctionCheck:
    """Whether the function the import path `text` names is there, by reading the file it is in. `text` is a dotted path (`pkg.module.function`), a module and function split by a colon (`pkg.module:function`), or a file and function (`path/to/file.py:function`), as the loader takes them, and relative paths are read from `root`."""
    text = text.strip()
    if not text:
        return FunctionCheck(ok=False, message="type a path")
    roots = search_roots(root)

    if ":" in text:
        target, attribute = _split_colon(text)
        if not target or "" in attribute:
            return FunctionCheck(ok=False, message="name the function after the colon")
        if _is_file_reference(target):
            file = _file_in(target, root)
            if file.is_dir():
                return FunctionCheck(ok=False, message="a folder, not a file")
            if not file.is_file():
                return FunctionCheck(ok=False, message="file not found")
            where = file.name
        else:
            module = find_module(target.split("."), roots)
            if module is None:
                return FunctionCheck(ok=False, message="module not found")
            if module.file is None:
                return FunctionCheck(
                    ok=False, message="a folder of modules, not a module"
                )
            file, where = module.file, target
        names = _read(file)
        if isinstance(names, FunctionCheck):
            return names
        return _walk(names, attribute, where)

    if _is_file_reference(text):
        return (
            FunctionCheck(ok=False, message="add a colon and the function")
            if _file_in(text, root).is_file()
            else FunctionCheck(ok=False, message="file not found")
        )

    parts = text.split(".")
    if len(parts) == 1:
        found = find_module(parts, roots) is not None
        return FunctionCheck(
            ok=False,
            message="add a dot and the function" if found else "module not found",
        )
    for cut in range(len(parts) - 1, 0, -1):
        module = find_module(parts[:cut], roots)
        if module is None:
            continue
        if module.file is None:
            return FunctionCheck(ok=False, message="a folder of modules, not a module")
        names = _read(module.file)
        if isinstance(names, FunctionCheck):
            return names
        return _walk(names, parts[cut:], ".".join(parts[:cut]))
    return FunctionCheck(ok=False, message="module not found")


def _names_matching(names: dict[str, Entry], partial: str, head: str) -> list[str]:
    """The functions and classes among `names` that start with `partial`, written after `head`."""
    return [
        f"{head}{name}"
        for name, entry in names.items()
        if entry.kind in ("function", "class") and _visible(name, partial)
    ]


def _attribute_candidates(
    names: dict[str, Entry], attribute: list[str], head: str
) -> list[str]:
    """The names that could end an attribute path being typed: those of the class it has got to, or of the module."""
    here = names
    for part in attribute[:-1]:
        entry = here.get(part)
        if entry is None or entry.kind != "class":
            return []
        here = entry.members
    prefix = "".join(f"{part}." for part in attribute[:-1])
    return _names_matching(here, attribute[-1], f"{head}{prefix}")


def function_candidates(text: str, root: Path) -> list[str]:
    """What the import path `text` could be completed to, best first, each the whole of `text` with the rest added: the files and folders for a file path, then the functions and classes of a file after a colon, and for a dotted path the modules, the submodules and the functions. Nothing is imported."""
    roots = search_roots(root)

    if ":" in text:
        target, attribute = _split_colon(text)
        if not target:
            return []
        head = text[: len(text) - len(".".join(attribute))]
        if _is_file_reference(target):
            file: Path | None = _file_in(target, root)
        else:
            module = find_module(target.split("."), roots)
            file = module.file if module is not None else None
        if file is None or not file.is_file():
            return []
        names = _read(file)
        if isinstance(names, FunctionCheck):
            return []
        found = _attribute_candidates(names, attribute, head)
        return [item for item in found if item != text][:MAX_CANDIDATES]

    if _is_file_reference(text) or text.startswith(("~", ".")):
        return path_candidates(text, root, (".py",), after_file=":") or (
            [f"{text}:"]
            if text.endswith(".py") and _file_in(text, root).is_file()
            else []
        )

    parts = text.split(".")
    partial, parent = parts[-1], parts[:-1]
    head = text[: len(text) - len(partial)]
    found: list[str] = []
    if not parent:
        # the first part is only looked for where Reloaded was started, not in every installed package
        for entry in sorted(_entries(root), key=lambda e: (e.is_dir(), e.name)):
            stem = entry.name.removesuffix(".py")
            if entry.name in _SKIPPED_FOLDERS or not _visible(stem, partial):
                continue
            if entry.is_dir() or entry.name.endswith(".py"):
                found.append(f"{stem}.")
        return [item for item in found if item != text][:MAX_CANDIDATES]

    # the longest start of the path that is a module, and what follows it is the names inside
    for cut in range(len(parent), 0, -1):
        module = find_module(parent[:cut], roots)
        if module is None:
            continue
        inside = parent[cut:]
        if not inside and module.folder is not None:
            for entry in sorted(
                _entries(module.folder), key=lambda e: (e.is_dir(), e.name)
            ):
                stem = entry.name.removesuffix(".py")
                if entry.name in _SKIPPED_FOLDERS or not _visible(stem, partial):
                    continue
                if entry.is_dir() or (
                    entry.name.endswith(".py") and entry.name != "__init__.py"
                ):
                    found.append(f"{head}{stem}.")
        if module.file is not None:
            names = _read(module.file)
            if not isinstance(names, FunctionCheck):
                module_head = ".".join(parent[:cut]) + "."
                found = [
                    *_attribute_candidates(names, [*inside, partial], module_head),
                    *found,
                ]
        break
    return [item for item in found if item != text][:MAX_CANDIDATES]
