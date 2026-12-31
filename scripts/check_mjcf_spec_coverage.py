# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""One-off script that cross-references the MJCF XML reference against the XMLModel subclasses implemented in mujoco_mojo.

By default it fetches the latest reference directly from the MuJoCo docs; pass a local path to check against a specific copy instead (e.g. a pinned XMLreference.rst.txt).

For every MJCF element it reports:
- whether mujoco_mojo implements a class for it (matched by `tag`)
- attributes documented in the spec but not listed in the `attributes` of any matching class (likely a missed field)
- attributes documented in the spec that a class lists in `non_xml_fields`, which is for what the spec does not have
- child elements documented in the spec that no class of the parent has a field for
- attributes whose spec default doesn't match the Python field's default value
- attributes whose order in `attributes`, or in the field declarations, differs from the order the spec lists them (names the spec does not list are left out of the comparison)
- attributes with no per-field docstring, or one that has drifted from the spec
- a class-level docstring similarity score, to flag descriptions that may have
  drifted from the spec

This is advisory, not a hard gate: false positives are expected (the spec groups
several distinct elements, e.g. body/joint vs tendon/fixed/joint, under the same bare
tag name) and docstrings are deliberately reworded in places, so review the output
rather than treating it as pass/fail.

Reviewed, accepted findings can be silenced by adding them to `mjcf_ignore.txt`
(next to this script) -- see that file's header for the format. This only applies to
the "Spec elements with no matching implemented tag", "Implemented tags with no
matching spec element", "Attribute coverage gaps", "Attributes kept out of the XML",
"Child element gaps", "Default value mismatches", "Attribute order mismatches", and
"Docstring similarity warnings" sections; "Attribute docstring warnings" always shows
everything, since per-field docstrings are easy to add and shouldn't be silenced.

Usage:
    python scripts/check_mjcf_spec_coverage.py                       # fetch the spec live
    python scripts/check_mjcf_spec_coverage.py path/to/XMLreference.rst.txt  # use a local copy
"""

from __future__ import annotations

import ast
import functools
import importlib
import inspect
import math
import re
import sys
import textwrap
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, get_args, get_origin

import requests
from pydantic_core import PydanticUndefined
from rich.console import Console
from rich.markup import escape

if TYPE_CHECKING:
    from mujoco_mojo.mjcf.xml_model import XMLModel

SPEC_URL = "https://mujoco.readthedocs.io/en/stable/_sources/XMLreference.rst.txt"

IGNORE_FILE = Path(__file__).with_name("mjcf_ignore.txt")

# below this difflib ratio, a description is flagged as likely drifted from the spec
DOCSTRING_SIMILARITY_THRESHOLD = 0.2

# what's left of a spec attribute description after `_clean` strips a bare
# `:ref:`Something`` cross-reference with no other content (e.g. most sensors'
# shared name/noise/cutoff/... attributes just say "See CSensor."); comparing this
# placeholder against a real python docstring would always read as drift, so it's
# treated the same as having no spec description to compare against
SPEC_DESC_PLACEHOLDER = "See ."

# soft_wrap avoids breaking long file-path lines mid-string, which would make
# them harder to click through to from a terminal or IDE
console = Console(soft_wrap=True)

HEADER_RE = re.compile(
    r"^(?:\:el-prefix:`(?P<prefix>\w+)/`\s*\|-\|\s*)?\*\*(?P<name>.+?)\*\*\s*\|[!@?*-]\|\s*$"
)
ANCHOR_RE = re.compile(r"^\.\. _[\w-]+:\s*$")
# plain RST subsection titles (e.g. "collision sensors") use the same `^^^^`/`~~~~` underline
# convention as real element headers but don't match HEADER_RE; without detecting them, `current`
# stays pinned to whatever element preceded them, and any shared `:at:` blocks inside get
# misattributed to that element instead of being ignored
GENERIC_UNDERLINE_RE = re.compile(r"^[\^~]{3,}\s*$")
ATTR_LINE_RE = re.compile(r"^:at:`(?P<rest>.+)`\s*$")
# only match names immediately preceded by the `:at:` role marker, so prose lines that
# happen to start with `:at:`something`` but reference other roles later (e.g. `:el:`general``)
# don't get misread as also declaring an attribute named "general"
AT_NAME_RE = re.compile(r":at:`(\w+)`")
RST_NOISE_RE = re.compile(
    r":(?:ref|el|at|at-val|el-prefix|math):`[^`]*`|``|\|br\||\.\. .*"
)

# attribute names that get merged into a single python field via PoseBase/OrientationBase: `pose`
# (position + orientation) on most elements, or a bare `orientation` field where pos is separate
# (e.g. Inertial, which has its own `pos` field alongside `orientation`)
ORIENTATION_GROUP = {"pos", "quat", "axisangle", "xyaxes", "zaxis", "euler"}
ORIENTATION_COVERING_FIELDS = {"pose", "orientation"}


@dataclass
class SpecAttr:
    """One attribute as the XML reference describes it."""

    description: str = ""
    """The reference's description of the attribute."""
    # raw text trailing the first top-level comma in the `:at-val:` body, e.g.
    # '"0 0 1"', "optional", "required", or unparsed prose for the rare multi-clause cases
    default_raw: str = ""
    """The default as the reference writes it, unparsed."""


@dataclass
class SpecElement:
    """One element of the XML reference and its attributes."""

    name: str
    """The element's XML tag."""
    description: str = ""
    """The reference's description of the element."""
    attrs: dict[str, SpecAttr] = field(default_factory=dict)
    """The element's attributes by name."""


def _clean(text: str) -> str:
    text = RST_NOISE_RE.sub(" ", text)
    return re.sub(r"\s+", " ", text).strip()


def _expand_names(raw_name: str) -> list[str]:
    m = re.match(r"\((\w+)\)(\w+)$", raw_name)
    if m:
        return [m.group(2), m.group(1) + m.group(2)]
    return [raw_name]


def _parse_attr_default(val_text: str) -> str:
    """Splits an `:at-val:` body like `[false, true], "false"` or `real(3), "0 0 0"` into its trailing default-value text, by finding the first top-level comma (ignoring commas nested inside the type spec's brackets/parens, e.g. `[false, true]`).

    Returns:
        The default's text, or "" if no top-level comma is found (e.g. shared `:at:` lines whose `:at-val:` is empty or absent).

    """
    depth = 0
    for i, ch in enumerate(val_text):
        if ch in "[(":
            depth += 1
        elif ch in "])":
            depth -= 1
        elif ch == "," and depth == 0:
            return val_text[i + 1 :].strip()
    return ""


def parse_spec(text: str) -> list[SpecElement]:
    """Reads the elements and attributes out of the XML reference's text."""
    lines = text.splitlines()
    elements: list[SpecElement] = []
    # a header can expand to more than one name (e.g. "(world)body" -> "body" and
    # "worldbody"); every name in the group shares the same attrs/description, since
    # they're documenting the same element under different aliases
    current_group: list[SpecElement] = []
    pending_attr_names: list[str] = []
    pending_default_raw = ""
    buffer: list[str] = []

    def flush_attr() -> None:
        if current_group and pending_attr_names:
            desc = _clean(" ".join(buffer))
            for el in current_group:
                for name in pending_attr_names:
                    el.attrs[name] = SpecAttr(
                        description=desc, default_raw=pending_default_raw
                    )

    def flush_description() -> None:
        # first non-empty buffer wins; later prose between attribute blocks (e.g. trailing
        # notes before the next anchor) shouldn't clobber the element's intro description
        if current_group and not pending_attr_names and buffer:
            desc = _clean(" ".join(buffer))
            for el in current_group:
                if not el.description:
                    el.description = desc

    i = 0
    while i < len(lines):
        line = lines[i]
        header = HEADER_RE.match(line)
        if header:
            flush_attr()
            flush_description()
            pending_attr_names = []
            pending_default_raw = ""
            buffer = []

            current_group = []
            for name in _expand_names(header.group("name")):
                el = SpecElement(name=name)
                elements.append(el)
                current_group.append(el)
            i += 1
            continue

        if (
            line.strip()
            and i + 1 < len(lines)
            and GENERIC_UNDERLINE_RE.match(lines[i + 1])
            and not ANCHOR_RE.match(line)
            and not ATTR_LINE_RE.match(line)
        ):
            flush_attr()
            flush_description()
            current_group = []
            pending_attr_names = []
            pending_default_raw = ""
            buffer = []
            i += 2
            continue

        if ANCHOR_RE.match(line):
            flush_attr()
            flush_description()
            pending_attr_names = []
            pending_default_raw = ""
            buffer = []
            i += 1
            continue

        attr_match = ATTR_LINE_RE.match(line)
        if attr_match:
            flush_attr()
            # only look for `name` tokens before ":at-val:" so type/default values
            # (e.g. :at-val:`string`) aren't mistaken for additional attribute names
            name_part, _, val_part = line.partition(":at-val:")
            pending_attr_names = AT_NAME_RE.findall(name_part)
            # val_part looks like "`real(3), "0 0 1"`" when an :at-val: is present,
            # or "" when this line only lists attribute names with no value of its own
            # (e.g. a line that just cross-references attributes documented elsewhere)
            val_text = val_part.strip()
            if val_text.startswith("`") and val_text.endswith("`"):
                val_text = val_text[1:-1]
            pending_default_raw = _parse_attr_default(val_text)
            buffer = []
            i += 1
            continue

        buffer.append(line)
        i += 1

    flush_attr()
    flush_description()
    # keep every real header match, even ones with zero attributes of their own (e.g.
    # pure container elements like <actuator>/<asset>, or elements like actuator/motor
    # whose attributes are documented by reference under a shared element instead of
    # being restated) -- dropping them caused them to be falsely reported as unimplemented
    return elements


def merge_by_bare_name(elements: list[SpecElement]) -> dict[str, SpecElement]:
    """Merges elements that share a tag into one entry per tag."""
    merged: dict[str, SpecElement] = {}
    for el in elements:
        bucket = merged.setdefault(el.name, SpecElement(name=el.name))
        bucket.attrs.update(el.attrs)
        if not bucket.description:
            bucket.description = el.description
    return merged


def normalize_field_name(name: str) -> str:
    """The XML name of a field, without the trailing underscore that avoids a Python keyword."""
    if name.endswith("_") and len(name) > 1:
        return name[:-1]
    return name


class IgnoreSet(set[str]):
    """The keys of one ignore category, which remembers the ones that were asked about and found, so an entry that never suppressed anything can be reported."""

    def __init__(self, keys: Iterable[str] = ()) -> None:
        """Holds the ignored keys and tracks which of them were used."""
        super().__init__(keys)
        self.used: set[str] = set()

    def __contains__(self, key: object) -> bool:
        """Whether a key is ignored, marking it as used when it is."""
        found = super().__contains__(key)
        if found and isinstance(key, str):
            self.used.add(key)
        return found


def load_ignore_file(path: Path = IGNORE_FILE) -> dict[str, IgnoreSet]:
    """Parses `mjcf_ignore.txt`-style lines of the form `<category>:<key>` into {category: {key, ...}}.

    Blank lines and lines starting with `#` are skipped. Missing file just means nothing is ignored.

    Returns:
        The ignored keys by category.

    """
    ignored: dict[str, IgnoreSet] = {}
    if not path.exists():
        return ignored
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        category, _, key = line.partition(":")
        ignored.setdefault(category, IgnoreSet()).add(key)
    return ignored


def unused_ignores(
    ignored: Mapping[str, IgnoreSet], categories: Iterable[str] | None = None
) -> list[str]:
    """The `<category>:<key>` entries that never suppressed a finding, so they can be deleted.

    Only categories whose checks have run mean anything, so pass those as `categories`.

    Returns:
        The entries, sorted.

    """
    wanted = set(categories) if categories is not None else None
    return sorted(
        f"{category}:{key}"
        for category, keys in ignored.items()
        if wanted is None or category in wanted
        for key in keys - keys.used
    )


@functools.cache
def _extract_field_docstrings(cls: type) -> dict[str, str]:
    """Parses the class's source to recover the bare string-literal "docstrings" this project writes directly after each field assignment.

    These are a convention for human/doc-tool readers only -- the interpreter discards them as statement expressions, so they aren't reachable via normal runtime introspection.

    Only looks at `cls`'s own body; fields inherited from a base class (e.g. the
    `name`/`noise`/`cutoff`/... fields most sensor subclasses get from `SensorBase`)
    are not found here -- see `_field_docstrings_for_class` for the MRO-aware version.

    Returns:
        Each field's docstring by name, empty when the source cannot be read.

    """
    try:
        source = inspect.getsource(cls)
    except (OSError, TypeError):
        return {}
    try:
        tree = ast.parse(textwrap.dedent(source))
    except SyntaxError:
        return {}
    if not tree.body or not isinstance(tree.body[0], ast.ClassDef):
        return {}

    body = tree.body[0].body
    docs: dict[str, str] = {}
    for i, node in enumerate(body):
        name = None
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            name = node.target.id
        elif (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
        ):
            name = node.targets[0].id
        if name is None or i + 1 >= len(body):
            continue
        following = body[i + 1]
        if (
            isinstance(following, ast.Expr)
            and isinstance(following.value, ast.Constant)
            and isinstance(following.value.value, str)
        ):
            docs[name] = following.value.value
    return docs


def _field_docstrings_for_class(cls: type) -> dict[str, str]:
    """Merges `_extract_field_docstrings` across the whole MRO, so fields defined on a base class (e.g. `SensorBase.name`) are attributed to every concrete subclass that inherits them.

    Walking base-to-derived means a subclass's own docstring for a field wins over an inherited one of the same name, if it redefines it.

    Returns:
        Each field's docstring by name.

    """
    docs: dict[str, str] = {}
    for base in reversed(cls.__mro__):
        docs.update(_extract_field_docstrings(base))
    return docs


def collect_xml_model_classes() -> list[type[XMLModel]]:
    """Every subclass of XMLModel that the package defines."""
    # every class has to be defined before its subclasses can be listed
    importlib.import_module("mujoco_mojo")
    from mujoco_mojo.mjcf.xml_model import XMLModel

    seen: set[type[XMLModel]] = set()
    stack: list[type[XMLModel]] = [XMLModel]
    classes: list[type[XMLModel]] = []
    while stack:
        cls = stack.pop()
        for sub in cls.__subclasses__():
            if sub not in seen:
                seen.add(sub)
                # a class defined elsewhere, such as a stand-in in a test, is not one of the library's
                if sub.__module__.startswith("mujoco_mojo."):
                    classes.append(sub)
                stack.append(sub)
    return classes


def _class_location(cls: type) -> str:
    try:
        file = inspect.getsourcefile(cls)
        _, line = inspect.getsourcelines(cls)
    except (OSError, TypeError):
        return "<unknown location>"
    if not file:
        return "<unknown location>"
    # show a path relative to the cwd when the file is underneath it, so the
    # output stays clickable/short when run from within the repo
    path = Path(file)
    try:
        path = path.relative_to(Path.cwd())
    except ValueError:
        pass
    return f"{path}:{line}"


def build_python_registry() -> dict[str, dict[str, Any]]:
    """The attributes each XML tag has in Python."""
    registry: dict[str, dict[str, Any]] = {}
    for cls in collect_xml_model_classes():
        tag = getattr(cls, "tag", "")
        if not tag:
            continue
        bucket = registry.setdefault(
            tag,
            {
                "classes": [],
                # the names a class writes to XML, which is what the spec's attributes have to match
                "covered": set(),
                # the names a class keeps out of its XML
                "non_xml": set(),
                "docstrings": [],
                # field name -> list of per-class docstrings (collected even for
                # fields outside `attributes`/`non_xml_fields`; harmless since
                # only the ones matching a spec attribute name are ever read)
                "field_docs": {},
                # fields any class declares as a single-value `Literal[...]`
                # discriminator (e.g. MeshSphere.builtin = Literal["sphere"]); these
                # are fixed tag values, not documentable XML attributes, so they're
                # exempt from the missing-docstring check below. A multi-value Literal
                # (e.g. `condim: Literal[1, 3, 4, 6]`) is a real constrained attribute
                # and still needs a docstring, so it doesn't count here
                "literal_fields": set(),
            },
        )
        bucket["classes"].append((cls.__name__, _class_location(cls), cls))
        bucket["covered"] |= {normalize_field_name(n) for n in cls.attributes}
        bucket["non_xml"] |= {normalize_field_name(n) for n in cls.non_xml_fields}
        if cls.__doc__:
            bucket["docstrings"].append(cls.__doc__)
        for raw_name, doc in _field_docstrings_for_class(cls).items():
            bucket["field_docs"].setdefault(normalize_field_name(raw_name), []).append(
                doc
            )
        for raw_name, field_info in cls.model_fields.items():
            annotation = field_info.annotation
            if get_origin(annotation) is Literal and len(get_args(annotation)) == 1:
                bucket["literal_fields"].add(normalize_field_name(raw_name))
    return registry


def _python_field_default(
    cls: type[XMLModel], field_name: str
) -> tuple[str, str | None]:
    """Classifies a Python field's default into ("required", None) when no default is set, ("optional", None) when the default is None, ("composite", None) when the default is a nested XMLModel (e.g. `pos: Pos = Pos(...)`, flattened into XML attributes by a separate code path that's out of scope for this comparison), ("discriminator", formatted_value) when the field is a single-value `Literal[...]` (e.g. `type: Literal[GeomType.SPHERE]` on a discriminated geom subclass -- its fixed value isn't meant to match the spec's generic default for the merged element), or ("literal", formatted_value) otherwise, formatted the same way `XMLModel.to_xml` formats it for the real XML output.

    A name in `attributes` that is not a model field at all is a property that assembles its value from other fields (a mesh shape's `params`, for example). It has no default of its own to compare, so it is classified as ("property", None).

    Returns:
        `(kind, value)`, as described above.

    """
    from mujoco_mojo.mjcf.xml_model import XMLModel, _format_value

    field_info = cls.model_fields.get(field_name)
    if field_info is None:
        return "property", None
    default = field_info.get_default(call_default_factory=True)
    if default is PydanticUndefined:
        return "required", None
    if default is None:
        return "optional", None
    if isinstance(default, XMLModel):
        return "composite", None
    formatted = _format_value(default)
    annotation = field_info.annotation
    if get_origin(annotation) is Literal and len(get_args(annotation)) == 1:
        return "discriminator", formatted
    return "literal", formatted


def _spec_attr_default(spec_attr: SpecAttr) -> tuple[str, str | None]:
    """Mirrors `_python_field_default`'s (kind, value) shape for the spec side."""
    stripped = spec_attr.default_raw.strip()
    if stripped == "required":
        return "required", None
    if stripped == "optional":
        return "optional", None
    match = re.match(r'^"([^"]*)"', stripped)
    if match:
        return "literal", str(match.group(1))
    # no `:at-val:` at all, or prose too irregular to parse as a literal/optional/required
    return "unparsed", None


def _parse_float_list(text: str) -> list[float] | None:
    try:
        return [float(tok) for tok in text.split()]
    except ValueError:
        return None


def _literals_match(spec_value: str, python_value: str) -> bool:
    if spec_value == python_value:
        return True
    # numeric defaults can be formatted differently (e.g. spec "1" vs python "1.0")
    # while still being the same value; compare as numbers when both sides parse
    spec_floats = _parse_float_list(spec_value)
    python_floats = _parse_float_list(python_value)
    if spec_floats is None or python_floats is None:
        return False
    return len(spec_floats) == len(python_floats) and all(
        math.isclose(a, b, abs_tol=1e-9) for a, b in zip(spec_floats, python_floats)
    )


def _default_mismatch(
    spec_attr: SpecAttr, cls: type[XMLModel], field_name: str
) -> str | None:
    """Returns a human-readable mismatch description, or None if the default checks out."""
    spec_kind, spec_value = _spec_attr_default(spec_attr)
    if spec_kind == "unparsed":
        return None

    python_kind, python_value = _python_field_default(cls, field_name)
    if python_kind in ("composite", "discriminator", "property"):
        return None

    if spec_kind == python_kind == "required":
        return None
    if spec_kind == python_kind == "optional":
        return None
    if spec_kind == "literal" and python_kind == "literal":
        if spec_value is None or python_value is None:
            raise ValueError("Both defaults are needed to compare them")
        if _literals_match(spec_value, python_value):
            return None
        return f'spec default "{spec_value}" != python default "{python_value}"'

    python_desc = f' ("{python_value}")' if python_value is not None else ""
    return f"spec marks attribute as {spec_kind} but python default is {python_kind}{python_desc}"


def _spec_ranks(spec_el: SpecElement) -> dict[str, int]:
    """Where each attribute sits in the reference, by name. The `pose` and `orientation` fields stand for the group of position and orientation attributes, so they take the place of the first of those the element lists."""
    ranks = {name: index for index, name in enumerate(spec_el.attrs)}
    group = {n: ranks[n] for n in ORIENTATION_GROUP if n in ranks}
    if group:
        ranks["pose"] = min(group.values())
        # `orientation` sits beside a `pos` field of its own, so it starts after it
        ranks["orientation"] = min(
            (r for n, r in group.items() if n != "pos"), default=ranks["pose"]
        )
    return ranks


def _out_of_place(
    names: list[str], ranks: dict[str, int]
) -> tuple[list[str], list[str]]:
    """Compares the order of the names the reference also lists with the reference's own order. Returns the names that would have to move, which is as few as it takes to put the rest in order, and the names the reference lists in its order. Both are empty when nothing is out of place."""
    shared = [n for n in names if n in ranks]
    # the longest run of names already in the reference's order stays where it is
    best: list[list[int]] = []
    for i, name in enumerate(shared):
        before = max(
            (best[j] for j in range(i) if ranks[shared[j]] <= ranks[name]),
            key=len,
            default=[],
        )
        best.append([*before, i])
    keep = set(max(best, key=len, default=[]))
    moved = [n for i, n in enumerate(shared) if i not in keep]
    if not moved:
        return [], []
    return moved, sorted(shared, key=lambda n: ranks[n])


def _print_classes(classes: list[tuple[str, str, type[XMLModel]]]) -> None:
    for name, location, *_ in classes:
        console.print(
            f"      [bold cyan]{escape(name)}[/bold cyan] [dim]{escape(location)}[/dim]"
        )


def find_unimplemented(
    spec_names: set[str], python_tags: set[str], ignored: Mapping[str, set[str]]
) -> list[str]:
    """The spec elements no class implements, minus the reviewed ones."""
    return sorted(
        n
        for n in (spec_names - python_tags)
        if n not in ignored.get("unimplemented", ())
    )


def find_untagged(
    spec_names: set[str], python_tags: set[str], ignored: Mapping[str, set[str]]
) -> list[str]:
    """The tags a class implements that the spec does not have, minus the reviewed ones."""
    return sorted(
        n for n in (python_tags - spec_names) if n not in ignored.get("untagged", ())
    )


def find_coverage_gaps(
    spec_by_name: dict[str, SpecElement],
    python_registry: dict[str, dict[str, Any]],
    ignored: Mapping[str, set[str]],
) -> dict[str, set[str]]:
    """The spec attributes of each implemented element that no class lists in `attributes`, minus the reviewed ones."""
    gaps: dict[str, set[str]] = {}
    for name in sorted(set(spec_by_name) & set(python_registry)):
        if name in ignored.get("no_attributes", ()):
            continue
        covered = python_registry[name]["covered"]
        missing = {
            attr
            for attr in spec_by_name[name].attrs
            if attr not in covered
            and not (
                attr in ORIENTATION_GROUP and covered & ORIENTATION_COVERING_FIELDS
            )
            and f"{name}.{attr}" not in ignored.get("coverage_gap", ())
        }
        if missing:
            gaps[name] = missing
    return gaps


def find_hidden_attributes(
    spec_by_name: dict[str, SpecElement],
    python_registry: dict[str, dict[str, Any]],
    ignored: Mapping[str, set[str]],
) -> dict[str, set[str]]:
    """The spec attributes that a class lists in `non_xml_fields`. Those are for what the reference does not have, so an attribute of the reference there is never written to the model."""
    hidden: dict[str, set[str]] = {}
    for name in sorted(set(spec_by_name) & set(python_registry)):
        if name in ignored.get("no_attributes", ()):
            continue
        found = python_registry[name]["non_xml"] & set(spec_by_name[name].attrs)
        found -= {a for a in found if f"{name}.{a}" in ignored.get("non_xml_field", ())}
        if found:
            hidden[name] = found
    return hidden


def spec_children(text: str) -> dict[str, list[str]]:
    """The child elements of each parent in the reference, in its order, from the headers that name a parent (`body/geom`). The root `mujoco` element has no such headers."""
    found: dict[str, list[str]] = {}
    for line in text.splitlines():
        header = HEADER_RE.match(line)
        if header and header["prefix"]:
            names = found.setdefault(header["prefix"], [])
            for name in _expand_names(header["name"]):
                if name not in names:
                    names.append(name)
    return found


def _annotation_tags(annotation: Any) -> set[str]:
    """The tags of every element class a field's annotation allows, with the subclasses of a base class."""
    from mujoco_mojo.mjcf.xml_model import XMLModel

    tags: set[str] = set()
    if isinstance(annotation, type) and issubclass(annotation, XMLModel):
        # grows while it is walked, so subclasses of subclasses are reached
        classes: list[type[XMLModel]] = [annotation]
        for cls in classes:
            classes.extend(cls.__subclasses__())
        tags |= {t for cls in classes if (t := getattr(cls, "tag", ""))}
    for arg in get_args(annotation):
        tags |= _annotation_tags(arg)
    return tags


def find_child_gaps(
    children: dict[str, list[str]],
    python_registry: dict[str, dict[str, Any]],
    ignored: Mapping[str, set[str]],
) -> dict[str, list[str]]:
    """The child elements of the reference that no class of the parent has a field for, minus the reviewed ones. A parent with no class at all is reported as an unimplemented element instead."""
    gaps: dict[str, list[str]] = {}
    for parent, names in sorted(children.items()):
        if parent not in python_registry or parent in ignored.get("unimplemented", ()):
            continue
        have = {
            tag
            for _, _, cls in python_registry[parent]["classes"]
            for field_name in cls.children
            for tag in _annotation_tags(cls.model_fields[field_name].annotation)
        }
        missing = [
            n
            for n in names
            if n not in have and f"{parent}.{n}" not in ignored.get("child_gap", ())
        ]
        if missing:
            gaps[parent] = missing
    return gaps


def main() -> None:
    """Compares the package with the XML reference and prints what differs."""
    if len(sys.argv) > 1:
        text = Path(sys.argv[1]).read_text(encoding="utf-8")
    else:
        response = requests.get(SPEC_URL, timeout=30)
        response.raise_for_status()
        text = response.text

    spec_elements = parse_spec(text)
    spec_by_name = merge_by_bare_name(spec_elements)
    python_registry = build_python_registry()
    ignored = load_ignore_file()

    spec_names = set(spec_by_name)
    python_tags = set(python_registry)

    unimplemented = find_unimplemented(spec_names, python_tags, ignored)
    untagged = find_untagged(spec_names, python_tags, ignored)

    console.rule(
        f"[bold]Spec elements with no matching implemented tag[/bold] ({len(unimplemented)})"
    )
    for name in unimplemented:
        console.print(f"  [yellow]{escape(name)}[/yellow]")

    console.print()
    console.rule(
        f"[bold]Implemented tags with no matching spec element[/bold] ({len(untagged)})"
    )
    for name in untagged:
        console.print(f"  [yellow]{escape(name)}[/yellow]:")
        _print_classes(python_registry[name]["classes"])

    console.print()
    console.rule(
        "[bold]Attribute coverage gaps[/bold] (spec attributes not covered by attributes/non_xml_fields)"
    )
    for name, missing in find_coverage_gaps(
        spec_by_name, python_registry, ignored
    ).items():
        console.print(
            f"  [red]{escape(name)}[/red]: missing [bold yellow]{escape(str(sorted(missing)))}[/bold yellow]"
        )
        _print_classes(python_registry[name]["classes"])

    console.print()
    console.rule(
        "[bold]Attributes kept out of the XML[/bold] (spec attributes a class lists in non_xml_fields)"
    )
    for name, hidden in find_hidden_attributes(
        spec_by_name, python_registry, ignored
    ).items():
        console.print(
            f"  [red]{escape(name)}[/red]: [bold yellow]{escape(str(sorted(hidden)))}[/bold yellow]"
        )
        _print_classes(python_registry[name]["classes"])

    console.print()
    console.rule(
        "[bold]Child element gaps[/bold] (spec children no class of the parent has a field for)"
    )
    for parent, missing in find_child_gaps(
        spec_children(text), python_registry, ignored
    ).items():
        console.print(
            f"  [red]{escape(parent)}[/red]: missing [bold yellow]{escape(str(missing))}[/bold yellow]"
        )
        _print_classes(python_registry[parent]["classes"])

    console.print()
    console.rule(
        "[bold]Default value mismatches[/bold] (spec default doesn't match the Python field default)"
    )
    for name in sorted(spec_names & python_tags):
        spec_el = spec_by_name[name]
        for _, location, cls in python_registry[name]["classes"]:
            for field_name in cls.attributes:
                attr_name = normalize_field_name(field_name)
                spec_attr = spec_el.attrs.get(attr_name)
                if spec_attr is None:
                    continue
                mismatch = _default_mismatch(spec_attr, cls, field_name)
                if not mismatch:
                    continue
                if f"{name}.{attr_name}" in ignored.get("default_mismatch", ()):
                    continue
                console.print(
                    f"  [red]{escape(name)}.{escape(attr_name)}[/red]: {escape(mismatch)}"
                )
                console.print(
                    f"      [bold cyan]{escape(cls.__name__)}[/bold cyan] [dim]{escape(location)}[/dim]"
                )

    console.print()
    console.rule(
        "[bold]Attribute order mismatches[/bold] (`attributes` or the field declarations are not in the spec's order)"
    )
    for name in sorted(spec_names & python_tags):
        ranks = _spec_ranks(spec_by_name[name])
        # a subclass that inherits its order from a base is reported once, with the base
        reported: set[tuple[str, tuple[str, ...]]] = set()
        for _, location, cls in python_registry[name]["classes"]:
            declared = [n for n in cls.model_fields if n in cls.attributes]
            for kind, order in (("attributes", cls.attributes), ("fields", declared)):
                names = [normalize_field_name(n) for n in order]
                if (kind, tuple(names)) in reported:
                    continue
                moved, expected = _out_of_place(names, ranks)
                if moved and cls.__name__ in ignored.get("attribute_order", ()):
                    continue
                reported.add((kind, tuple(names)))
                if not moved:
                    continue
                console.print(
                    f"  [red]{escape(name)}[/red] {kind}: out of place [bold yellow]{escape(', '.join(moved))}[/bold yellow]"
                )
                console.print(
                    f"      [dim]spec order: {escape(', '.join(expected))}[/dim]"
                )
                console.print(
                    f"      [bold cyan]{escape(cls.__name__)}[/bold cyan] [dim]{escape(location)}[/dim]"
                )

    console.print()
    console.rule(
        "[bold]Attribute docstring warnings[/bold] (missing per-field docstring, or drifted from the spec)"
    )
    for name in sorted(spec_names & python_tags):
        spec_el = spec_by_name[name]
        covered = python_registry[name]["covered"]
        field_docs = python_registry[name]["field_docs"]
        literal_fields = python_registry[name]["literal_fields"]
        for attr_name, spec_attr in spec_el.attrs.items():
            if attr_name not in covered:
                continue  # already reported as a coverage gap above
            if attr_name in ORIENTATION_GROUP and covered & ORIENTATION_COVERING_FIELDS:
                continue  # merged into a `pose`/`orientation` field with no 1:1 docstring
            if attr_name in literal_fields:
                continue  # fixed discriminator value, not a documentable attribute
            # dedupe before joining: a field defined once on a shared base class (e.g.
            # GeomBase.name) is re-collected for every subclass sharing this tag, and
            # comparing a short spec description against N copies of the same text
            # would deflate the similarity ratio for no real reason
            py_doc = _clean(" ".join(dict.fromkeys(field_docs.get(attr_name, []))))
            if not py_doc:
                console.print(
                    f"  [magenta]{escape(name)}.{escape(attr_name)}[/magenta]: no docstring found"
                )
                continue
            if spec_attr.description in ("", SPEC_DESC_PLACEHOLDER):
                continue
            ratio = SequenceMatcher(None, spec_attr.description, py_doc).ratio()
            if ratio < DOCSTRING_SIMILARITY_THRESHOLD:
                console.print(
                    f"  [magenta]{escape(name)}.{escape(attr_name)}[/magenta]: similarity=[bold]{ratio:.2f}[/bold]"
                )

    console.print()
    console.rule(
        "[bold]Docstring similarity warnings[/bold] (ratio < 0.2, review for drift)"
    )
    for name in sorted(spec_names & python_tags):
        spec_desc = spec_by_name[name].description
        py_desc = _clean(" ".join(dict.fromkeys(python_registry[name]["docstrings"])))
        if not spec_desc or not py_desc:
            continue
        ratio = SequenceMatcher(None, spec_desc, py_desc).ratio()
        if ratio < DOCSTRING_SIMILARITY_THRESHOLD:
            if name in ignored.get("docstring_class", ()):
                continue
            console.print(
                f"  [magenta]{escape(name)}[/magenta]: similarity=[bold]{ratio:.2f}[/bold]"
            )
            _print_classes(python_registry[name]["classes"])

    report_unused_ignores(ignored)


def report_unused_ignores(ignored: Mapping[str, IgnoreSet]) -> None:
    """Prints the ignore entries that suppressed nothing, since a fixed finding leaves its entry behind."""
    unused = unused_ignores(ignored)
    console.print()
    console.rule(
        f"[bold]Unused ignore entries[/bold] ({len(unused)}, delete them from the ignore file)"
    )
    for entry in unused:
        console.print(f"  [yellow]{escape(entry)}[/yellow]")


if __name__ == "__main__":
    main()
