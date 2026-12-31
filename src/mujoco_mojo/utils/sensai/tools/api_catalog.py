# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""Finding the Python classes and functions of the installed `mujoco_mojo`, and of the `stochas` names it re-exports, for the docs agent SensAI answers "how do I use Mojo" with.

Nothing extra ships for this. The installed source and its docstrings are what the docs site's API reference is written from, and griffe, which mkdocstrings reads them with and pydantic-ai depends on, reads them here without running them. So SensAI reads the version that is installed, including what no guide covers, such as the `mjcf` model elements the site's reference leaves out.
"""

from __future__ import annotations

import difflib
import re
from collections.abc import Iterator, Sequence
from functools import cache
from pathlib import Path
from typing import Literal

import griffe
import stochas
from pydantic import BaseModel, ConfigDict

import mujoco_mojo
import mujoco_mojo.runtime
import mujoco_mojo.utils
from mujoco_mojo.__about__ import __url__, __version__
from mujoco_mojo.typing import SearchModel
from mujoco_mojo.utils.docs_site import github_ref
from mujoco_mojo.utils.docs_text import clean

from .docs_catalog import SITE_URL, Ranking, search_terms
from .semantic_search import Progress, build_index, is_indexed, similarities

__all__ = [
    "ApiEntry",
    "api_entries",
    "api_indexed",
    "index_api",
    "listed",
    "read_api",
    "search_api",
]

# the packages whose exports are how code writes a name, the first that has it winning
_SHORT_IMPORTS = (
    (mujoco_mojo, "mojo", "import mujoco_mojo as mojo"),
    (mujoco_mojo.utils, "mojo.utils", "import mujoco_mojo as mojo"),
    (mujoco_mojo.runtime, "rt", "import mujoco_mojo.runtime as rt"),
)
_SKIPPED_MODULES = (
    "mujoco_mojo.examples",
    "mujoco_mojo.templates",
    # a re-export, whose names are listed as `mojo.X`
    "mujoco_mojo.stochas",
    # the insides of the command line, the Dojo, Reloaded and SensAI
    "mujoco_mojo.utils.layers",
    "mujoco_mojo.utils.sensai",
)
# left out of the site's API reference (`exclude` under api-autonav in `mkdocs.yml`), so linked to their source
_UNRENDERED_MODULES = "mujoco_mojo.mjcf"
_STOCHAS_REFERENCE = "https://hydrowelder.github.io/stochas/reference/stochas/"

_ENUM_BASES = frozenset({"Enum", "StrEnum", "IntEnum", "Flag", "IntFlag"})
_HOOK = re.compile(r"validator|serializer")
_CAMEL = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
_IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_.]*")
_PREFIX = re.compile(r"^(?:mujoco_mojo|mojo\.utils|mojo|rt)\.")
_SENTENCE_END = re.compile(r"(?<=[.!?])\s")

_MAX_HITS = 8
_READ_LIMIT = 9000
_SUMMARY_LENGTH = 200
_VALUE_LENGTH = 120
_LONG_VALUE_LENGTH = 800
_MAX_SUBCLASSES = 60
# a name the question spells out outranks any score from words
_NAMED_BOOST = 100.0


class ApiEntry(BaseModel):
    """A module, class, function, method or value of the Python API that can be looked up."""

    model_config = ConfigDict(
        frozen=True, arbitrary_types_allowed=True, use_attribute_docstrings=True
    )

    name: str
    """How code writes it, such as `mojo.Body`, `rt.RuntimeManager.step` or `mujoco_mojo.utils.slurm.SlurmConfig`."""

    path: str
    """Its dotted path where it is defined (a method's is under the class it is listed with), which is also its anchor in the API reference."""

    module: str
    """The module whose reference page it is on."""

    kind: Literal["module", "class", "function", "method", "value"]
    """What sort of object it is."""

    import_line: str
    """The import that makes `name` work."""

    target: griffe.Object
    """What griffe read."""

    @property
    def summary(self) -> str:
        """The first sentence of its docstring."""
        return _summary(self.target)

    @property
    def link(self) -> str:
        """Where to read about it online."""
        if self.module.startswith("stochas"):
            return _STOCHAS_REFERENCE
        if self.module.startswith(_UNRENDERED_MODULES):
            file = self.target.relative_package_filepath.as_posix()
            source = f"{__url__}/blob/{github_ref(__version__)}/src/{file}"
            line = self.target.lineno
            return source if line is None else f"{source}#L{line}"
        page = f"{SITE_URL}reference/{self.module.replace('.', '/')}/"
        # the reference gives an anchor only to what has a docstring
        return page if self.target.docstring is None else f"{page}#{self.path}"


def _target(member: griffe.Object | griffe.Alias) -> griffe.Object | None:
    """What a member is, following an alias to where it is defined, or None for one that points outside what was loaded."""
    if not isinstance(member, griffe.Alias):
        return member
    try:
        return member.final_target
    except (griffe.AliasResolutionError, griffe.CyclicAliasError):
        return None


def _load() -> griffe.Module:
    """The installed `mujoco_mojo` as griffe reads it, with `stochas` loaded so its re-exports resolve."""
    search = [Path(str(p.__file__)).parents[1] for p in (mujoco_mojo, stochas)]
    loader = griffe.GriffeLoader(search_paths=search, allow_inspection=False)
    package = loader.load(mujoco_mojo.__name__)
    loader.load(stochas.__name__)
    if not isinstance(package, griffe.Module):
        raise TypeError(f"{mujoco_mojo.__name__} was not read as a module.")
    return package


def _modules(module: griffe.Module) -> Iterator[griffe.Module]:
    """A module and the public modules under it."""
    yield module
    for name, member in module.members.items():
        if (
            isinstance(member, griffe.Module)
            and not name.startswith("_")
            and not member.path.startswith(_SKIPPED_MODULES)
        ):
            yield from _modules(member)


def _methods(cls: griffe.Object) -> Iterator[tuple[str, griffe.Function]]:
    """The public methods of a class, its own and inherited, leaving out pydantic's validators and serializers."""
    for name, member in cls.all_members.items():
        target = _target(member)
        if not isinstance(target, griffe.Function):
            continue
        if name.startswith("_") and name != "__call__":
            continue
        if any(_HOOK.search(str(d.value)) for d in target.decorators):
            continue
        yield name, target


def _attributes(cls: griffe.Object) -> Iterator[tuple[str, griffe.Attribute]]:
    """The public annotated attributes of a class, its own first, leaving out class variables."""
    members = sorted(
        cls.all_members.items(), key=lambda item: item[0] not in cls.members
    )
    for name, member in members:
        target = _target(member)
        if not isinstance(target, griffe.Attribute):
            continue
        if name.startswith("_") or name == "model_config" or target.annotation is None:
            continue
        # a `ClassVar` is only ever a class attribute, a field is also an instance one
        if {"class-attribute", "instance-attribute"} & target.labels == {
            "class-attribute"
        }:
            continue
        yield name, target


def _entry(
    name: str, target: griffe.Object, import_line: str, path: str = ""
) -> ApiEntry:
    kind: Literal["module", "class", "function", "value"] = "value"
    if isinstance(target, griffe.Module):
        kind = "module"
    elif isinstance(target, griffe.Class):
        kind = "class"
    elif isinstance(target, griffe.Function):
        kind = "function"
    module = target.path if kind == "module" else target.module.path
    return ApiEntry(
        name=name,
        path=path or target.path,
        module=module,
        kind=kind,
        import_line=import_line,
        target=target,
    )


def _member_entry(owner: ApiEntry, name: str, target: griffe.Object) -> ApiEntry:
    """A member of the class `owner`, listed under it even when a base class defines it."""
    return ApiEntry(
        name=f"{owner.name}.{name}",
        path=f"{owner.path}.{name}",
        module=owner.module,
        kind="method" if isinstance(target, griffe.Function) else "value",
        import_line=owner.import_line,
        target=target,
    )


@cache
def api_entries() -> tuple[ApiEntry, ...]:
    """Everything of the Python API that can be looked up: what `mojo`, `mojo.utils` and `rt` export, then every public module, class and function of the package, then their methods."""
    package = _load()
    found: dict[str, ApiEntry] = {}

    for exporter, short, import_line in _SHORT_IMPORTS:
        inside = exporter.__name__.removeprefix(package.name).lstrip(".")
        module = package[inside] if inside else package
        for name in exporter.__all__:
            member = module.members.get(name)
            target = None if member is None else _target(member)
            if target is None or isinstance(target, griffe.Module):
                continue
            if target.path not in found:
                found[target.path] = _entry(f"{short}.{name}", target, import_line)

    for module in _modules(package):
        found.setdefault(
            module.path, _entry(module.path, module, f"import {module.path}")
        )
        for name, member in module.members.items():
            if name.startswith("_") or member.path in found:
                continue
            if isinstance(member, griffe.Class | griffe.Function):
                found[member.path] = _entry(
                    member.path, member, f"from {module.path} import {name}"
                )

    # a method is listed once: with the class that defines it, else with the first that inherits it
    classes = sorted(
        (e for e in found.values() if e.kind == "class"),
        key=lambda e: (len(e.name), e.name),
    )
    methods: dict[str, ApiEntry] = {}
    for own in (True, False):
        for owner in classes:
            for name, target in _methods(owner.target):
                if (name in owner.target.members) == own and name != "__call__":
                    methods.setdefault(target.path, _member_entry(owner, name, target))
    return (*found.values(), *methods.values())


def _doc(obj: griffe.Object) -> str:
    """The docstring as plain markdown, empty when there is none."""
    return "" if obj.docstring is None else clean(obj.docstring.value).strip()


def _cut(text: str, limit: int) -> str:
    return text if len(text) <= limit else f"{text[:limit].rstrip()}..."


def _summary(obj: griffe.Object) -> str:
    paragraph = " ".join(_doc(obj).split("\n\n")[0].split())
    return _cut(_SENTENCE_END.split(paragraph)[0], _SUMMARY_LENGTH)


def _spoken(name: str) -> str:
    """A name and the words its capitals join, so `SensorAccelerometer` is found by `accelerometer`."""
    return f"{name} {_CAMEL.sub(' ', name)}"


def _searched(entry: ApiEntry) -> tuple[str, str]:
    """The heading and text a search reads for an entry."""
    *owners, own = entry.path.split(".")
    target = entry.target
    body = [_doc(target)]
    # a method's class counts only as text, so that a class outranks its methods
    if entry.kind == "method":
        body.append(_spoken(owners[-1]))
    if isinstance(target, griffe.Class):
        body += [_spoken(n) for n, _ in _attributes(target) if n in target.members]
    if isinstance(target, griffe.Function):
        body += [p.name for p in target.parameters if p.name not in ("self", "cls")]
    return _spoken(own), "\n".join(body)


@cache
def _ranking() -> Ranking:
    return Ranking(_searched(entry) for entry in api_entries())


def _bare(name: str) -> str:
    """A name without the `mojo.`, `rt.` or `mujoco_mojo.` it starts with."""
    return _PREFIX.sub("", name)


def _spelled_out(query: str) -> set[str]:
    """The words of a question that are names in code (one with `_`, `.` or an inner capital), or the whole question when it is one word."""
    words = [w.strip(".") for w in _IDENTIFIER.findall(query)]
    if len(words) > 1:
        words = [w for w in words if "_" in w or "." in w or w[1:] != w[1:].lower()]
    return {_bare(w) for w in words if w}


def _boost(entry: ApiEntry, named: set[str]) -> float:
    parts = entry.path.split(".")
    own = {parts[-1], ".".join(parts[-2:])} if entry.kind == "method" else {parts[-1]}
    if own & named:
        return _NAMED_BOOST
    if {n.lower() for n in own} & {n.lower() for n in named}:
        return _NAMED_BOOST / 2
    return 0.0


def _embedded() -> list[list[tuple[str, str]]]:
    """Each entry as a search by meaning reads it: what a search by words reads, and for a class a piece for each documented field it declares."""
    found = []
    for entry in api_entries():
        heading, body = _searched(entry)
        pieces = [(f"{entry.name} {heading}", body)]
        if isinstance(entry.target, griffe.Class):
            pieces += [
                (_spoken(name), doc)
                for name, attribute in _attributes(entry.target)
                if name in entry.target.members and (doc := _doc(attribute))
            ]
        found.append(pieces)
    return found


def api_indexed(model: SearchModel) -> bool:
    """Whether the API is ready to be searched by meaning."""
    return is_indexed(model, "api", _embedded)


def index_api(model: SearchModel, on_progress: Progress | None = None) -> None:
    """Gets the API ready to be searched by meaning now, not on the first search."""
    build_index(model, "api", _embedded, on_progress)


def search_api(query: str, limit: int = _MAX_HITS) -> list[ApiEntry]:
    """The entries that best match a name or some words, best first. A name the query spells out comes first. The rest are ranked by meaning with `sensai.search_model`, and by words without it."""
    wanted = set(search_terms(query))
    named = _spelled_out(query)
    if not wanted and not named:
        return []
    ranking = _ranking()
    near = similarities("api", _embedded, query)
    scored: list[tuple[bool, float, ApiEntry]] = []
    for i, entry in enumerate(api_entries()):
        # a module with no more than a line about it only repeats a name
        if entry.kind == "module" and "\n" not in _doc(entry.target):
            continue
        boost = _boost(entry, named)
        # meaning and words are not on one scale, so the first of each pair keeps them apart, with a spelled out name ahead
        if near is not None and not boost:
            scored.append((True, near[i], entry))
        elif (score := ranking.score(i, wanted) + boost) > 0:
            scored.append((False, score, entry))
    scored.sort(
        key=lambda p: (p[0], -p[1], p[2].kind == "module", len(p[2].name), p[2].name)
    )
    return [entry for _, _, entry in scored[:limit]]


def listed(entries: Sequence[ApiEntry]) -> str:
    """Entries as a numbered list of names with what each is."""
    return "\n".join(
        f"{n}. {e.name} ({e.kind}){f': {e.summary}' if e.summary else ''}"
        for n, e in enumerate(entries, start=1)
    )


def _signature(function: griffe.Function, name: str) -> str:
    parts: list[str] = []
    starred = False
    variadic = (griffe.ParameterKind.var_positional, griffe.ParameterKind.var_keyword)
    for i, parameter in enumerate(function.parameters):
        if i == 0 and parameter.name in ("self", "cls"):
            continue
        text = parameter.name
        if parameter.kind is griffe.ParameterKind.var_positional:
            text, starred = f"*{text}", True
        elif parameter.kind is griffe.ParameterKind.var_keyword:
            text = f"**{text}"
        elif parameter.kind is griffe.ParameterKind.keyword_only and not starred:
            parts.append("*")
            starred = True
        if parameter.annotation is not None:
            text += f": {parameter.annotation}"
        if parameter.default is not None and parameter.kind not in variadic:
            text += f" = {_cut(str(parameter.default), _VALUE_LENGTH)}"
        parts.append(text)
    returns = "" if function.returns is None else f" -> {function.returns}"
    return f"def {name}({', '.join(parts)}){returns}"


def _indented(text: str) -> str:
    return "\n".join(f"    {line}" if line else "" for line in text.splitlines())


def _default(value: str | griffe.Expr | None) -> str | None:
    """The default an attribute's value gives, looking inside pydantic's `Field` and a dataclass's `field`, or None when there is none."""
    if value is None:
        return None
    if not isinstance(value, griffe.ExprCall) or str(value.function).lower() != "field":
        return str(value)
    named = {
        a.name: str(a.value)
        for a in value.arguments
        if isinstance(a, griffe.ExprKeyword)
    }
    if "default" in named:
        return named["default"]
    if factory := named.get("default_factory"):
        return (
            factory.partition(":")[2].strip()
            if factory.startswith("lambda")
            else f"{factory}()"
        )
    positional = [
        str(a) for a in value.arguments if not isinstance(a, griffe.ExprKeyword)
    ]
    return positional[0] if positional and positional[0] != "..." else None


def _attribute_text(
    name: str, attribute: griffe.Attribute, argument: bool, full: bool
) -> str:
    """An attribute as `name: type = default` with its docstring under it. `argument` marks one without a default as required."""
    text = f"- {name}: {attribute.annotation}"
    if (default := _default(attribute.value)) is not None:
        text += f" = {_cut(default, _VALUE_LENGTH)}"
    elif argument:
        text += " (required)"
    doc = _doc(attribute) if full else _summary(attribute)
    return f"{text}\n{_indented(doc)}" if doc else text


def _is_enum(cls: griffe.Class) -> bool:
    return any(
        str(base).rsplit(".", 1)[-1] in _ENUM_BASES
        for each in (cls, *cls.mro())
        for base in each.bases
    )


def _enum_members(cls: griffe.Class) -> Iterator[str]:
    for name, member in cls.members.items():
        if (
            isinstance(member, griffe.Attribute)
            and not name.startswith("_")
            and member.annotation is None
            and member.value is not None
        ):
            doc = _summary(member)
            yield f"- {name} = {member.value}{f': {doc}' if doc else ''}"


@cache
def _subclasses() -> dict[str, list[str]]:
    """The names of the classes that inherit from each class, by that class's path."""
    found: dict[str, list[str]] = {}
    for entry in api_entries():
        if isinstance(entry.target, griffe.Class):
            for base in entry.target.mro():
                found.setdefault(base.path, []).append(entry.name)
    return found


def _inheritors(cls: griffe.Class) -> str:
    """What to say about the subclasses of a class, empty when there is nothing worth saying."""
    names = sorted(_subclasses().get(cls.path, []))
    # the classes nearly everything inherits from would list nearly everything
    if not names or len(names) > _MAX_SUBCLASSES:
        return ""
    abstract = any(str(base).rsplit(".", 1)[-1] == "ABC" for base in cls.bases)
    lead = (
        "A base class, not one to create. Create one of these instead"
        if abstract
        else "Subclasses, which have what is here too"
    )
    return f"{lead}: {', '.join(names)}"


def _class_text(cls: griffe.Class, full: bool) -> str:
    """A class written out: its docstring, what to construct it with and its methods. Without `full`, each attribute gets only the first sentence of its docstring."""
    bases = ", ".join(str(base) for base in cls.bases)
    parts = [f"class {cls.name}({bases})" if bases else f"class {cls.name}"]
    # ahead of the docstring, so that cutting a long class short keeps it
    if inheritors := _inheritors(cls):
        parts.append(inheritors)
    tag = cls.all_members.get("tag")
    element = None if tag is None else _target(tag)
    if isinstance(element, griffe.Attribute) and element.value is not None:
        if written := str(element.value).strip("'\""):
            parts.append(f"Writes the MJCF element <{written}>.")
    if doc := _doc(cls):
        parts.append(doc)

    if _is_enum(cls):
        parts.append("Members:\n" + "\n".join(_enum_members(cls)))
    else:
        # griffe writes a dataclass an `__init__` of its fields, which the list of them already says
        init = None if "dataclass" in cls.labels else cls.all_members.get("__init__")
        constructor = None if init is None else _target(init)
        if isinstance(constructor, griffe.Function):
            text = _signature(constructor, cls.name)
            parts.append(f"Constructor: {text}\n{_doc(constructor)}".rstrip())
        argument = not isinstance(constructor, griffe.Function)
        attributes = list(_attributes(cls))
        fields = [
            _attribute_text(n, a, argument, full)
            for n, a in attributes
            if "property" not in a.labels
        ]
        if fields:
            heading = "Arguments, all passed by name:" if argument else "Attributes:"
            parts.append(f"{heading}\n" + "\n".join(fields))
        if properties := [
            f"- {n}: {a.annotation}{f': {_summary(a)}' if a.docstring else ''}"
            for n, a in attributes
            if "property" in a.labels
        ]:
            parts.append("Properties:\n" + "\n".join(properties))

    own: list[str] = []
    inherited: list[str] = []
    for name, method in _methods(cls):
        if name in cls.members:
            doc = _summary(method)
            own.append(f"- {_signature(method, name)}{f': {doc}' if doc else ''}")
        else:
            inherited.append(name)
    if own:
        parts.append("Methods:\n" + "\n".join(own))
    if inherited:
        parts.append(f"Inherited methods: {', '.join(inherited)}")
    return "\n\n".join(parts)


def _module_text(entry: ApiEntry) -> str:
    inside = [
        e
        for e in api_entries()
        if e.kind != "method" and e.target.parent is not None
        if e.target.parent.path == entry.path
    ]
    parts = [_doc(entry.target)] if entry.target.docstring else []
    if inside:
        parts.append(listed(inside))
    return "\n\n".join(parts) or "Nothing public is defined here."


def _body(entry: ApiEntry, limit: int) -> str:
    target = entry.target
    if isinstance(target, griffe.Class):
        text = _class_text(target, full=True)
        return text if len(text) <= limit else _class_text(target, full=False)
    if isinstance(target, griffe.Function):
        text = _signature(target, target.name)
    elif isinstance(target, griffe.Module):
        return _module_text(entry)
    else:
        annotation = getattr(target, "annotation", None)
        value = getattr(target, "value", None)
        text = target.name if annotation is None else f"{target.name}: {annotation}"
        if value is not None:
            text += f" = {_cut(str(value), _LONG_VALUE_LENGTH)}"
    return f"{text}\n\n{_doc(target)}".rstrip()


def _written(entry: ApiEntry, limit: int) -> str:
    """An entry written out, with how to import it and its link on top."""
    top = f"{entry.name} ({entry.kind})\n{entry.import_line}\nLink: {entry.link}\n\n"
    text = _body(entry, limit)
    if len(text) <= limit:
        return top + text
    cut = text[:limit].rsplit("\n", 1)[0]
    return f'{top}{cut}\n\n[Cut here. Ask for one member by name, such as read_api(name="{entry.name}.member").]'


def _matching(wanted: str) -> list[ApiEntry]:
    """The entries a name means. A model rarely writes one exactly, so a name without its prefix, the end of a path and another case are all accepted, the closest reading first."""
    for fold in (str, str.lower):
        name = fold(wanted)
        bare = fold(_bare(wanted))
        for test in (
            lambda e: name in (fold(e.name), fold(e.path)),
            lambda e: bare in (fold(_bare(e.name)), fold(_bare(e.path))),
            lambda e: (
                fold(e.name).endswith(f".{bare}") or fold(e.path).endswith(f".{bare}")
            ),
        ):
            if hits := [e for e in api_entries() if test(e)]:
                return hits
    return []


def _member_text(owner: ApiEntry, member: str, limit: int) -> str:
    """A member of a class that has no entry of its own: an attribute, or a method listed with a base class."""
    found = owner.target.all_members.get(member)
    target = None if found is None else _target(found)
    if target is not None:
        return _written(_member_entry(owner, member, target), limit)
    text = f"{owner.name} has no `{member}`."
    if elsewhere := [e.name for e in api_entries() if e.path.endswith(f".{member}")]:
        return f"{text} It is on: {', '.join(elsewhere[:5])}. Read it by that name."
    has = [n for n, _ in (*_attributes(owner.target), *_methods(owner.target))]
    return f"{text} It has: {', '.join(has)}."


def read_api(name: str, limit: int = _READ_LIMIT) -> str:
    """One module, class, function, method, attribute or value written out, with how to import it and a link.

    A name that several things have is answered with their full names, and one that is not there with what is close, not an error.

    Returns:
        The text.

    """
    wanted = name.strip().strip("`").split("(")[0].strip().strip(".")
    if not wanted:
        return "Give a name, such as mojo.Body."
    hits = _matching(wanted)
    if len(hits) == 1:
        return _written(hits[0], limit)
    if hits:
        return f"'{name}' could be any of these. Ask for one by its full name.\n{listed(hits[:_MAX_HITS])}"
    owner, _, member = wanted.rpartition(".")
    if owner:
        owners = [e for e in _matching(owner) if e.kind == "class"]
        if len(owners) == 1:
            return _member_text(owners[0], member, limit)
    names = {_bare(e.name): e.name for e in api_entries()}
    close = difflib.get_close_matches(_bare(wanted), names, n=5, cutoff=0.5)
    hint = f" Closest: {', '.join(names[c] for c in close)}." if close else ""
    return f"There is nothing called '{name}' in the Python API.{hint} Try search_api."
