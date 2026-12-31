# SPDX-FileCopyrightText: 2021 DeepMind Technologies Limited
# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0
# SPDX-License-Identifier: CC-BY-4.0

"""Reading MJCF XML back into the model classes."""

from __future__ import annotations

import types
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from functools import cache
from typing import (
    Annotated,
    Any,
    Literal,
    Union,
    get_args,
    get_origin,
)
from xml.etree.ElementTree import Element

import numpy as np
from numpydantic import NDArray
from pydantic.fields import FieldInfo

from mujoco_mojo.mjcf.defaults import DEFAULT_ANGLE, DEFAULT_EULERSEQ
from mujoco_mojo.mjcf.dependency_path import DepPath
from mujoco_mojo.mjcf.orientation import OrientationBase
from mujoco_mojo.mjcf.xml_model import ORDER_MATTERS, KinematicContainer, XMLModel
from mujoco_mojo.typing import Angle, EulerSeq
from mujoco_mojo.utils.log import get_logger

logger = get_logger(__name__)

__all__ = ["read_xml"]

# these can hold an element of any kind, so moving one renumbers
_HOLDERS = frozenset({"attaches", "frames", "replicates"})


@dataclass
class _Context:
    """What reading one document carries along."""

    angle: Angle
    eulerseq: EulerSeq
    problems: list[str] = field(default_factory=list)
    classes: dict[str, dict[str, dict[str, str]]] = field(default_factory=dict)
    """What each default class gives each tag, inherited values included."""
    childclass: str = "main"
    """The class of an element that names none, where the one being read is."""


@dataclass(frozen=True)
class _Child:
    """The model field that a child element of some tag is stored in."""

    field: str
    members: tuple[type[XMLModel], ...]
    discriminator: str | None
    many: bool


def _leaves(annotation: Any) -> list[Any]:
    """The types an annotation allows, with `Annotated`, unions and `None` removed. Lists and tuples are kept whole."""
    origin = get_origin(annotation)
    if origin is Annotated:
        return _leaves(get_args(annotation)[0])
    if origin in (Union, types.UnionType):
        return [leaf for arg in get_args(annotation) for leaf in _leaves(arg)]
    if annotation is type(None):
        return []
    return [annotation]


def _models(annotation: Any) -> tuple[type[XMLModel], ...]:
    """The `XMLModel` classes an annotation allows."""
    return tuple(
        leaf
        for leaf in _leaves(annotation)
        if isinstance(leaf, type) and issubclass(leaf, XMLModel)
    )


def _discriminator(annotation: Any) -> str | None:
    """The discriminator that the `Field` of an `Annotated` anywhere in the annotation names."""
    origin = get_origin(annotation)
    if origin is Annotated:
        inner, *metadata = get_args(annotation)
        for item in metadata:
            if isinstance(item, FieldInfo) and isinstance(item.discriminator, str):
                return item.discriminator
        return _discriminator(inner)
    if origin in (Union, types.UnionType, list):
        for arg in get_args(annotation):
            found = _discriminator(arg)
            if found is not None:
                return found
    return None


def _field_discriminator(info: FieldInfo) -> str | None:
    """The discriminator of the union a field holds, whether the field or a type inside its annotation names it."""
    found = _discriminator(info.annotation)
    if found is None and isinstance(info.discriminator, str):
        return info.discriminator
    return found


@cache
def _children(cls: type[XMLModel]) -> dict[str, _Child]:
    """The child elements `cls` accepts, by tag."""
    table: dict[str, _Child] = {}
    for name in cls.children:
        info = cls.model_fields[name]
        many = get_origin(info.annotation) is list
        members = _models(get_args(info.annotation)[0] if many else info.annotation)
        # one field can hold several tags (a tendon's path), each with its own members
        for tag in dict.fromkeys(member.tag for member in members):
            table[tag] = _Child(
                field=name,
                members=tuple(member for member in members if member.tag == tag),
                discriminator=_field_discriminator(info),
                many=many,
            )
    return table


def _variant(
    members: tuple[type[XMLModel], ...],
    discriminator: str | None,
    attrs: dict[str, str],
) -> type[XMLModel]:
    """The member of a union that an element with these XML attributes is."""
    if len(members) == 1:
        return members[0]
    if discriminator is None:
        msg = f"{members[0].__name__} is in a union with no discriminator. Please contact a MuJoCo Mojo developer."
        logger.error(msg)
        raise TypeError(msg)
    wanted = members[0]._xml_variant(attrs)
    for member in members:
        if member.model_fields[discriminator].default == wanted:
            return member
    allowed = ", ".join(
        str(member.model_fields[discriminator].default) for member in members
    )
    msg = f"{discriminator} {wanted!r} is not one of: {allowed}"
    raise ValueError(msg)


def _convert(annotation: Any, text: str) -> Any:
    """An attribute's text as the value its field expects: the text itself for a scalar, a list of the words for a sequence, which pydantic then coerces."""
    leaves = _leaves(annotation)
    words = text.split()
    sequences = [leaf for leaf in leaves if _is_sequence(leaf)]
    if not sequences or (len(words) == 1 and len(sequences) < len(leaves)):
        for leaf in leaves:
            # pydantic would make a plain `Path` of the text, which asset bundling does not treat as a file the model depends on
            if isinstance(leaf, type) and issubclass(leaf, DepPath):
                return DepPath(text)
            # pydantic does not read "3" as an int for `Literal[1, 3]`
            if get_origin(leaf) is Literal and all(
                isinstance(value, int) for value in get_args(leaf)
            ):
                return int(text)
        return text
    sequence = sequences[0]
    if _is_array(sequence):
        number = int if _is_int_array(sequence) else float
        return [number(word) for word in words]
    if get_origin(sequence) is tuple:
        args = get_args(sequence)
        # a variable length tuple of fixed length tuples is one flat list in XML
        if len(args) == 2 and args[1] is Ellipsis and get_origin(args[0]) is tuple:
            size = len(get_args(args[0]))
            return [words[i : i + size] for i in range(0, len(words), size)]
    return words


def _is_int_array(leaf: Any) -> bool:
    # an integer array lists its allowed dtypes, where the others are `float | int`
    dtypes = leaf.__args__[1]
    return isinstance(dtypes, tuple) and np.int64 in dtypes


def _is_array(leaf: Any) -> bool:
    # `NDArray` is a protocol, which `issubclass` refuses, and its shaped versions (`Vec3`) are told by their metaclass
    return isinstance(leaf, type(NDArray))


def _is_sequence(leaf: Any) -> bool:
    return _is_array(leaf) or get_origin(leaf) in (list, tuple, set)


def _attributes(
    cls: type[XMLModel],
    attrs: dict[str, str],
    ctx: _Context,
    path: str,
    used: set[str],
) -> dict[str, Any]:
    """The fields of `cls` that the XML attributes give, with the names of the attributes read added to `used`."""
    out: dict[str, Any] = {}
    for name in cls.attributes:
        key = name.rstrip("_")
        info = cls.model_fields.get(name)
        try:
            if info is None:
                if key in attrs:
                    used.add(key)
                    out.update(cls._xml_unpack(key, attrs[key]))
            elif _models(info.annotation):
                nested = _flattened(info, attrs, ctx, path, used)
                if nested is not None:
                    out[name] = nested
            elif key in attrs:
                used.add(key)
                out[name] = _convert(info.annotation, attrs[key])
        except ValueError as error:
            ctx.problems.append(f"{path}: attribute '{key}': {error}")
    return out


def _flattened(
    info: FieldInfo,
    attrs: dict[str, str],
    ctx: _Context,
    path: str,
    used: set[str],
) -> dict[str, Any] | None:
    """A field holding a model whose attributes are written on the element that holds it (a pose), or `None` when the element has none of them, which leaves the field its default."""
    members = _models(info.annotation)
    if not {a.rstrip("_") for m in members for a in m.attributes} & attrs.keys():
        return None
    discriminator = _field_discriminator(info)
    member = _variant(members, discriminator, attrs)
    out = _attributes(member, attrs, ctx, path, used)
    if discriminator is not None:
        out[discriminator] = member.model_fields[discriminator].default
    # the orientation classes hold the compiler's settings for the angle and Euler sequence the XML is written in
    if issubclass(member, OrientationBase):
        for name, value in (("angle", ctx.angle), ("eulerseq", ctx.eulerseq)):
            if name in member.model_fields:
                out[name] = value
    return out


def _label(element: Element, index: int) -> str:
    name = element.get("name")
    return f"{element.tag} '{name}'" if name else f"{element.tag}[{index}]"


def _runs(cls: type[XMLModel], element: Element) -> list[Element]:
    """`element` split wherever writing it as one `cls` would move a child ahead of an earlier one."""
    # `cls` writes its children field by field, so a run ends where a child's field comes before the last one's
    ranks = {tag: cls.children.index(c.field) for tag, c in _children(cls).items()}
    runs = [Element(element.tag, element.attrib)]
    last = 0
    for child in element:
        # a child with no field stays in its run, where it is reported
        rank = ranks.get(child.tag, last)
        if rank < last:
            runs.append(Element(element.tag, element.attrib))
        runs[-1].append(child)
        last = rank
    return runs


def _add_classes(
    element: Element, parent: dict[str, dict[str, str]], ctx: _Context
) -> None:
    """Records what a `<default>` element and the ones nested in it give."""
    given = {tag: dict(attrs) for tag, attrs in parent.items()}
    for child in element:
        if child.tag != "default":
            given.setdefault(child.tag, {}).update(child.attrib)
    ctx.classes[element.get("class", "main")] = given
    for child in element.iterfind("default"):
        _add_classes(child, given, ctx)


def _with_class(cls: type[XMLModel], element: Element, ctx: _Context) -> Element:
    """`element` with what reading it needs from its default class."""
    name = element.get("class", ctx.childclass)
    given = ctx.classes.get(name, {}).get(element.tag)
    if cls._in_default or not given:
        return element

    attrs = dict(element.attrib)
    variant = cls.xml_variant_attribute
    if variant is not None and variant in given:
        attrs.setdefault(variant, given[variant])
    # a value the element cannot be without stays with the class, which it then has to name
    if any(
        len(given[key].split()) > len(attrs.get(key, "").split())
        for key in cls.xml_class_supplied
        if key in given
    ):
        attrs.setdefault("class", name)

    if attrs == element.attrib:
        return element
    out = Element(element.tag, attrs)
    out.extend(element)
    return out


def _read(
    cls: type[XMLModel],
    element: Element,
    ctx: _Context,
    path: str,
    seen: Counter[str] | None = None,
) -> dict[str, Any]:
    """The dict that `cls.model_validate` takes for `element`, with what could not be read added to `ctx.problems`. Runs of one element share `seen`, so a path counts from the start of the element."""
    used: set[str] = set()
    out = _attributes(cls, element.attrib, ctx, path, used)
    for key in element.attrib:
        if key not in used and key not in cls.xml_ignored_attributes:
            ctx.problems.append(f"{path}: unsupported attribute '{key}'")
    text = (element.text or "").strip()
    if cls.xml_text_attribute is not None and text:
        out.setdefault(cls.xml_text_attribute, text)

    table = _children(cls)
    seen = Counter() if seen is None else seen
    for child in element:
        child_path = f"{path}/{_label(child, seen[child.tag])}"
        seen[child.tag] += 1
        slot = table.get(child.tag)
        if slot is None:
            ctx.problems.append(f"{child_path}: unsupported element")
            continue
        # the members of a union say the same about what they take from a class
        child = _with_class(slot.members[0], child, ctx)
        try:
            member = _variant(slot.members, slot.discriminator, child.attrib)
        except ValueError as error:
            ctx.problems.append(f"{child_path}: {error}")
            continue
        # a section that mixes kinds is read as several, so that ids match the XML's
        runs = (
            _runs(member, child)
            if slot.many and child.tag in ORDER_MATTERS
            else [child]
        )
        counts: Counter[str] = Counter()
        outer = ctx.childclass
        ctx.childclass = child.get("childclass", outer)
        for run in runs:
            value = _read(member, run, ctx, child_path, counts)
            if slot.discriminator is not None:
                value[slot.discriminator] = member.model_fields[
                    slot.discriminator
                ].default
            if slot.many:
                out.setdefault(slot.field, []).append(value)
            elif slot.field not in out:
                out[slot.field] = value
            elif child.tag == "worldbody":
                _merge(out[slot.field], value, ctx, child_path)
                continue
            else:
                ctx.problems.append(f"{child_path}: only one is allowed")
                continue
            if issubclass(cls, KinematicContainer):
                out.setdefault("child_order", []).append(slot.field)
        ctx.childclass = outer

    # only now, since a repeated worldbody adds to the one before it
    for slot in table.values():
        if slot.field in out:
            for value in out[slot.field] if slot.many else [out[slot.field]]:
                _drop_needless_order(slot.members[0], value)
    return out


def _renumbers(grouped: Sequence[str], order: Sequence[str]) -> bool:
    """Whether writing the children grouped as `grouped`, instead of in `order`, changes an id."""
    rank = {name: i for i, name in enumerate(grouped)}
    seen: set[str] = set()
    for name in order:
        for earlier in seen:
            pair = {earlier, name}
            if rank[earlier] > rank[name] and (
                pair & _HOLDERS or pair == {"bodies", "flexcomps"}
            ):
                return True
        seen.add(name)
    return False


def _drop_needless_order(cls: type[XMLModel], data: dict[str, Any]) -> None:
    """Removes a `child_order` that writing by group would match in every id."""
    if "child_order" in data and not _renumbers(cls.children, data["child_order"]):
        del data["child_order"]


def _merge(
    into: dict[str, Any], more: dict[str, Any], ctx: _Context, path: str
) -> None:
    """Adds a repeated element to the one read before it, as MuJoCo does for `worldbody`."""
    for key, value in more.items():
        if key not in into:
            into[key] = value
        elif isinstance(value, list):
            into[key] += value
        elif into[key] != value:
            ctx.problems.append(f"{path}: '{key}' differs from an earlier one")


def read_xml[T: XMLModel](
    cls: type[T],
    root: Element,
    *,
    angle: Angle = DEFAULT_ANGLE,
    eulerseq: EulerSeq = DEFAULT_EULERSEQ,
    strict: bool = True,
) -> T:
    """Builds a model from an XML element, the inverse of `XMLModel.to_xml`.

    Args:
        cls: The model for the element, whose `tag` the root has to carry.
        root: The element to read.
        angle: The unit of the angles in the XML, which is the compiler's `angle`.
        eulerseq: The Euler sequence of the angles in the XML, which is the compiler's `eulerseq`.
        strict: Whether an element or attribute that no model holds (a misspelled one, say) raises. Left as it is, `strict=False` drops it and logs a warning.

    Returns:
        The model.

    Raises:
        ValueError: If the root has the wrong tag, or in strict mode something in the XML could not be read. The message lists everything.

    """
    if root.tag != cls.tag:
        msg = f"Expected a <{cls.tag}> element but found <{root.tag}>."
        logger.error(msg)
        raise ValueError(msg)

    ctx = _Context(angle=angle, eulerseq=eulerseq)
    # MuJoCo reads every class first, wherever its `<default>` is
    for element in root.iterfind("default"):
        _add_classes(element, ctx.classes.get("main", {}), ctx)
    data = _read(cls, root, ctx, root.tag)
    _drop_needless_order(cls, data)
    if ctx.problems:
        if strict:
            lines = "\n".join(f"- {problem}" for problem in ctx.problems)
            msg = f"Could not read the XML as {cls.__name__}:\n{lines}\nPass strict=False to drop what cannot be read."
            logger.error(msg)
            raise ValueError(msg)
        for problem in ctx.problems:
            logger.warning(f"Dropped from the XML: {problem}")
    return cls.model_validate(data)
