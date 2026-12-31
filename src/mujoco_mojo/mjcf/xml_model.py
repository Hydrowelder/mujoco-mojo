# SPDX-FileCopyrightText: 2021 DeepMind Technologies Limited
# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0
# SPDX-License-Identifier: CC-BY-4.0

"""The base of every MJCF element and how one is written as XML."""

from __future__ import annotations

import warnings
from abc import ABC
from collections.abc import Iterable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Any,
    ClassVar,
    Literal,
    Protocol,
    Self,
    get_args,
    get_origin,
    runtime_checkable,
)
from xml.etree.ElementTree import Element

import mujoco
import numpy as np
from pydantic import Field, PrivateAttr, model_validator

from mujoco_mojo.base import MojoBaseModel
from mujoco_mojo.mjcf.dependency_path import (
    apply_asset_destinations,
    collect_asset_slots,
    compute_asset_destinations,
    copy_asset,
)
from mujoco_mojo.mjcf.reference_order import ATTRIBUTE_ORDER, CHILD_ORDER
from mujoco_mojo.settings import MujocoMojoSettings
from mujoco_mojo.typing import Angle, EulerSeq, KinematicChild
from mujoco_mojo.utils.log import get_logger
from mujoco_mojo.utils.utils import is_empty_list

logger = get_logger(__name__)

# a deprecated field warns each time it is read, and writing a model to XML or bundling its assets reads every attribute it has, so without this every run of a model with a `Light` or a `Compiler` would warn about fields nobody set. Only warnings attributed to the modules that walk attributes this way are hidden: a user reading a deprecated field in their own code still warns, and so does passing one (see `XMLModel.warn_deprecated`). A module that starts walking attributes has to be added here and to the pytest `filterwarnings` in `pyproject.toml`
warnings.filterwarnings(
    "ignore",
    category=DeprecationWarning,
    module=r"mujoco_mojo\.mjcf\.(xml_model|dependency_path|mujoco)\Z",
)

__all__ = ["KinematicContainer", "XMLModel"]


# the order of these parents' children means something across their tags (ids, the sensor data layout, or the path of a spatial tendon), so they stay in the order the classes write them. The reference lists the tags in an order that has no such meaning, and a release that adds one in the middle would renumber a model
ORDER_MATTERS = frozenset({"actuator", "sensor", "equality", "tendon", "spatial"})


def _reference_order(names: Sequence[str], order: Sequence[str]) -> list[int]:
    """The indexes of `names` in the order of `order`.

    A name `order` does not list stays in its own place while the others trade places around it.

    Returns:
        Indexes into `names`.

    """
    rank = {name: i for i, name in enumerate(order)}
    listed = [i for i, name in enumerate(names) if name in rank]
    result = list(range(len(names)))
    for slot, i in zip(
        listed, sorted(listed, key=lambda i: rank[names[i]]), strict=True
    ):
        result[slot] = i
    return result


def _in_reference_order(tag: str, attributes: Mapping[str, str]) -> dict[str, str]:
    """The attributes in the order MuJoCo's XML reference lists them for this element."""
    names = list(attributes)
    order = _reference_order(names, ATTRIBUTE_ORDER.get(tag, ()))
    return {names[i]: attributes[names[i]] for i in order}


def _children_in_reference_order(
    tag: str, children: Sequence[Element]
) -> list[Element]:
    """The child elements in the order MuJoCo's XML reference lists them under this parent. Children with the same tag keep the order they were given."""
    if tag in ORDER_MATTERS:
        return list(children)
    order = _reference_order([c.tag for c in children], CHILD_ORDER.get(tag, ()))
    return [children[i] for i in order]


def _tuple_string(v: Iterable[Any]) -> str:
    """Convert a sequence or array of numbers into a space-separated string.

    Works with list, tuple, or NumPy ndarray.

    Returns:
        The joined string, with nested sequences flattened.

    """

    def flatten(items: Iterable[Any]) -> Iterator[str]:
        for item in items:
            if isinstance(item, (list, tuple, np.ndarray)):
                yield from flatten(item)
            else:
                yield str(item)

    return " ".join(flatten(v))


def _format_value(value: object) -> str:
    """Convert a Python value into a string suitable for XML attributes.

    - Booleans become "true"/"false"
    - Sequences (list, tuple, np.ndarray) become space-separated strings
    - Everything else is cast to str

    Returns:
        The attribute's text.

    """
    if isinstance(value, bool):
        return "true" if value else "false"

    if isinstance(value, set):
        return _tuple_string(sorted(value))

    if isinstance(value, (Sequence, np.ndarray)) and not isinstance(value, str):
        return _tuple_string(value)

    return str(value)


def _concrete_subclasses(cls: type) -> set[str]:
    """The names of the public classes under `cls` that can be created."""
    names: set[str] = set()
    for sub in cls.__subclasses__():
        if ABC not in sub.__bases__ and not sub.__name__.startswith("_"):
            names.add(sub.__name__)
        names |= _concrete_subclasses(sub)
    return names


@runtime_checkable
class NamedXMLObject(Protocol):
    """A protocol that matches any object with a name and an mjt_obj."""

    name: str | None
    """The object's name in the model."""
    mjt_obj: ClassVar[mujoco.mjtObj | None]
    """The MuJoCo object type it is looked up as."""


class XMLModel(MojoBaseModel):
    """Base class for most MuJoCo Mojo MJCF objects."""

    tag: ClassVar[str]
    """Tag name of the XML tag."""

    attributes: ClassVar[tuple[str, ...]] = ()
    """Attributes of the XML tag."""

    children: ClassVar[tuple[str, ...]] = ()
    """Children of the XML tag."""

    compiler_asset_dir: ClassVar[Literal["meshdir", "texturedir"] | None] = None
    """Which `compiler` directory MuJoCo puts in front of this element's relative file paths: `meshdir` for meshes, height fields, skins, and flexcomps, `texturedir` for textures, and `None` for elements that use neither (sub-models, includes). `Mujoco.bundle_assets` uses it to find the files the way MuJoCo would."""

    non_xml_fields: ClassVar[tuple[str, ...]] = ()
    """Fields that exist on this model but are intentionally not written to XML as an attribute or child (e.g. an attribute documented as never being saved to XML). Every field not covered by `attributes`, `children`, or this tuple is treated as a missed schema entry. Each entry should be accompanied by a comment explaining why it is exempt."""

    xml_ignored_attributes: ClassVar[tuple[str, ...]] = ()
    """Attributes that are valid MJCF for this element but that no field holds, which reading XML skips without complaint (a file texture's `builtin="none"`, which is the default anyway)."""

    xml_text_attribute: ClassVar[str | None] = None
    """An attribute that reading XML may also take from the element's text, which is how a CDATA section arrives."""

    __exclusive_groups__: ClassVar[tuple[tuple[str, ...], ...]] = ()
    """Attributes which if defined simultaneously will result in an error."""

    xml_variant_attribute: ClassVar[str | None] = None
    """The attribute that decides which member of a union an element is, when a default class may give it."""

    xml_class_supplied: ClassVar[tuple[str, ...]] = ()
    """Attributes a default class may give that the element cannot be validated without."""

    _in_default: ClassVar[bool] = False
    """Whether this is an entry of a `<default>` class, which holds settings and is no element of the model."""

    _mjt_obj: ClassVar[mujoco.mjtObj | None] = None
    """Attribute used to perform MjModel ID lookups."""

    _id_cache: int = PrivateAttr(-1)
    """MuJoCo runtime ID."""

    _deprecation_warned: bool = PrivateAttr(False)
    """Whether `warn_deprecated` has already warned about this object. Pydantic runs `after` validators again on an object that is passed into another model, which would otherwise warn again at every model that holds it."""

    def _private(self) -> dict[str, Any]:
        """The private attributes by name. Reading one as `self._name` goes through pydantic's `__getattr__`, about twenty times slower than this dictionary, so a runtime accessor that runs every timestep reads them here."""
        private = self.__pydantic_private__
        if private is None:
            raise TypeError(f"{type(self).__name__} has no private attributes")
        return private

    # kept from type checkers, which would read it as how every subclass is constructed
    if not TYPE_CHECKING:

        def __new__(cls, *args: Any, **kwargs: Any) -> Self:
            """Refuses a class that lists `ABC` among its own bases, which Python only does for one with an abstract method."""
            if ABC in cls.__bases__:
                names = ", ".join(sorted(_concrete_subclasses(cls)))
                msg = f"{cls.__name__} is a base class and cannot be created. Use one of its subclasses: {names}."
                logger.error(msg)
                raise TypeError(msg)
            return super().__new__(cls)

    @property
    def _inherits(self) -> bool:
        """Whether a default class may supply what this leaves out."""
        return self._in_default or getattr(self, "class_", None) is not None

    def _require(self, name: str) -> None:
        """Refuses a missing `name` that no default class can supply.

        Raises:
            ValueError: If `name` is unset and there is no class to give it.

        """
        if getattr(self, name) is None and not self._inherits:
            msg = (
                f"A {type(self).__name__} needs a {name}, or a `class_` that gives one."
            )
            logger.error(msg)
            raise ValueError(msg)

    def _is_unset(self, name: str) -> bool:
        """Whether the field was left alone, so that a default class still decides it. A nested model, a list, and a `Literal` of one value, which tells the variants of a union apart, never are."""
        info = type(self).model_fields.get(name)
        if info is None or name in self.model_fields_set:
            return False
        if (
            get_origin(info.annotation) is Literal
            and len(get_args(info.annotation)) == 1
        ):
            return False
        value = self.__dict__[name]
        if isinstance(value, (XMLModel, list)):
            return False
        # an array changed in place is not in `model_fields_set`
        return np.array_equal(value, info.get_default(call_default_factory=True))

    @model_validator(mode="after")
    def warn_rgba(self) -> Self:
        """Warns about color values above 1."""
        rgba = getattr(self, "rgba", None)
        # `Visual.rgba` is a `VisualRGBA` holding several colors, not one array of four values
        if isinstance(rgba, np.ndarray):
            if max(rgba) > 1:
                logger.warning(
                    f"{self.__class__.__name__} {getattr(self, 'name', 'unnamed')}: MuJoCo rgba values range from 0 to 1, not 0 to 255. You entered {rgba=}."
                )
        return self

    @model_validator(mode="after")
    def validate_name(self) -> Self:
        """Rejects names with `:` or `/`, which are reserved for database columns."""
        name = getattr(self, "name", None)
        if isinstance(name, str):
            if ":" in name or "/" in name:
                msg = f"Invalid name for {name}. Characters ':' and '/' are reserved for database output organization."
                logger.error(msg)
                raise ValueError(msg)
        return self

    @model_validator(mode="after")
    def warn_deprecated(self) -> Self:
        """Warns, at the line that built the model, for each deprecated field the caller set to something other than its default. Pydantic only warns when a deprecated field is read, which `to_xml` does for every attribute, so the warning for those reads is hidden above and this one takes its place. A value equal to the default is skipped because a saved model config holds every field, defaults included, and reloading one should not warn about fields nobody set."""
        if self._deprecation_warned:
            return self
        for name in self.model_fields_set:
            info = type(self).model_fields.get(name)
            if info is None or not info.deprecated:
                continue
            # read from `__dict__` so this check does not trigger pydantic's own warning for the read
            if np.array_equal(
                self.__dict__[name], info.get_default(call_default_factory=True)
            ):
                continue
            message = info.deprecated
            if not isinstance(message, str):
                message = getattr(message, "message", "") or (
                    f"{type(self).__name__}.{name} is deprecated."
                )
            # one frame for this method and one for pydantic's `__init__`, which puts both of these on the caller's line
            warnings.warn(message, DeprecationWarning, stacklevel=3)
            # Python hides a `DeprecationWarning` unless it comes from `__main__`, which a model built in an imported module (the usual case, and always Reloaded's) never does, so it is logged as well, where Reloaded, `mojo.log` and the Dojo show it
            logger.warning(message, stacklevel=3)
            self._deprecation_warned = True
        return self

    def to_xml(
        self,
        compiler_degrees: Angle,
        compiler_eulerseq: EulerSeq,
        exclude_default: bool = True,
        keep_set: bool = False,
    ) -> Element:
        """The element and its children as an XML element.

        `keep_set` is for a model with default classes: a value is written only if it was set, and then even if it is MuJoCo's own default, whatever `exclude_default` says.

        Returns:
            The element.

        Raises:
            TypeError: If a child is not an `XMLModel`.
            ValueError: If a model written as attributes has children, or two give the same attribute.

        """
        el = Element(self.tag)

        # attributes (deterministic)
        for field in self.attributes:
            value = getattr(self, field, None)

            if value is None:
                continue

            # `field` is usually a real pydantic field, but it can also be a plain `@property`
            # that assembles its value from other fields (e.g. a mesh shape's `params`, packed
            # from friendlier per-shape fields like `radius`/`nvert`). Properties have no entry
            # in `model_fields` and no sensible "default" to exclude against, so they're always
            # written once non-None.
            field_info = type(self).model_fields.get(field)
            is_literal = (
                field_info is not None and get_origin(field_info.annotation) is Literal
            )
            if keep_set and self._is_unset(field):
                continue

            if (
                not keep_set
                and field_info is not None
                and exclude_default
                and not is_literal
                and not isinstance(value, XMLModel)
            ):
                # determine default value
                default = field_info.default

                # determine if its equal to value
                if isinstance(value, np.ndarray) or isinstance(default, np.ndarray):
                    # either side of a `float | Vec` field may be the array
                    if np.array_equal(value, default):
                        continue
                else:
                    if value == default:
                        continue

            field_name = field.rstrip("_")

            # attribute is an XMLModel (to be flattened)
            if isinstance(value, XMLModel):
                # safety checks
                if value.children:
                    msg = f"{value.__class__.__name__} cannot be used as an attribute because it defines children"
                    logger.error(msg)
                    raise ValueError(msg)

                # recursively extract attributes
                sub_attrs = value._collect_xml_attributes(
                    compiler_degrees=compiler_degrees,
                    compiler_eulerseq=compiler_eulerseq,
                    keep_set=keep_set,
                )

                # collision detection
                for k in sub_attrs:
                    if k in el.attrib:
                        msg = f"Attribute collision while flattening {value.__class__.__name__}: '{k}' already exists"
                        logger.error(msg)
                        raise ValueError(msg)

                el.attrib.update(sub_attrs)
                continue

            # normal attribute
            el.set(field_name, _format_value(value))

        ordered = _in_reference_order(self.tag, el.attrib)
        el.attrib.clear()
        el.attrib.update(ordered)

        # children
        by_field: dict[str, list[Element]] = {}
        for field in self.children:
            value = getattr(self, field, None)

            if value is None:
                continue

            # turn single items into a list so we only write the logic once
            items = value if isinstance(value, list) else [value]
            for item in items:
                if isinstance(item, XMLModel):
                    by_field.setdefault(field, []).append(
                        item.to_xml(
                            exclude_default=exclude_default,
                            compiler_degrees=compiler_degrees,
                            compiler_eulerseq=compiler_eulerseq,
                            keep_set=keep_set,
                        )
                    )
                else:
                    msg = f"Field '{field}' in {self.__class__.__name__} contains an object of type {type(item).__name__} which is not an XMLModel (missing to_xml)."
                    logger.error(msg)
                    raise TypeError(msg)

        el[:] = self._ordered_children(by_field)

        return el

    def _ordered_children(self, by_field: Mapping[str, list[Element]]) -> list[Element]:
        """The child elements, given by the field each came from, in the order they are written."""
        children = [child for group in by_field.values() for child in group]
        return _children_in_reference_order(self.tag, children)

    @classmethod
    def _xml_variant(cls, attrs: Mapping[str, str]) -> object:
        """The value of the discriminator field that tells which member of a union an element with these XML attributes is. Every member of a union that appears in a model's children or flattened attributes implements this on a base class they share."""
        msg = f"{cls.__name__} is a member of a union but does not say how to tell its variants apart in XML. Please contact a MuJoCo Mojo developer."
        logger.error(msg)
        raise NotImplementedError(msg)

    @classmethod
    def _xml_unpack(cls, name: str, text: str) -> dict[str, Any]:
        """The fields that the XML attribute `name` packs together, for an attribute in `attributes` that is a property and not a field (a builtin mesh's `params`)."""
        msg = f"{cls.__name__}: attribute '{name}' is a property and does not say how to be read back into fields. Please contact a MuJoCo Mojo developer."
        logger.error(msg)
        raise NotImplementedError(msg)

    def _collect_xml_attributes(
        self,
        compiler_degrees: Angle,
        compiler_eulerseq: EulerSeq,
        keep_set: bool = False,
    ) -> dict[str, str]:
        """Recursively collect attributes for XML flattening.

        Only valid for XMLModels that define attributes but no children.

        Returns:
            The values by XML attribute name.

        Raises:
            ValueError: If the model has children, or two nested models give the same attribute.

        """
        if self.children:
            msg = f"{self.__class__.__name__} has children and cannot be flattened"
            logger.error(msg)
            raise ValueError(msg)

        attrs: dict[str, str] = {}
        # to prevent circular import since OrientationBase is an XMLModel
        from mujoco_mojo.mjcf.orientation import OrientationBase

        for field in self.attributes:
            value = getattr(self, field, None)

            if value is None or (keep_set and self._is_unset(field)):
                continue

            key = field.rstrip("_")

            if isinstance(self, OrientationBase) and field == self._rotation_attr:
                xml_val = self.get_xml_value(
                    target_degrees=compiler_degrees,
                    target_eulerseq=compiler_eulerseq,
                )
                attrs[key] = _format_value(xml_val)
                continue

            if isinstance(value, XMLModel):
                nested = value._collect_xml_attributes(
                    compiler_degrees=compiler_degrees,
                    compiler_eulerseq=compiler_eulerseq,
                    keep_set=keep_set,
                )

                for k in nested:
                    if k in attrs:
                        msg = f"Attribute collision while flattening nested XMLModel: '{k}'"
                        logger.error(msg)
                        raise ValueError(msg)

                attrs.update(nested)
                continue

            attrs[key] = _format_value(value)

        return attrs

    @classmethod
    def __pydantic_init_subclass__(cls, **kwargs: Any) -> None:
        """Validates that XML attribute and child names exist on the model.

        This runs after Pydantic has finished building model fields and ensures that all entries in `attributes` and `children` reference actual fields or class variables. Errors are raised at class definition time to prevent invalid XML schemas from being created.

        Raises:
            TypeError: If the class's XML schema does not match its fields.

        """
        super().__pydantic_init_subclass__(**kwargs)

        # Pydantic fields (includes inherited)
        model_fields = set(cls.model_fields.keys())

        # class-level names (ClassVars, constants, properties), including those inherited from a base class
        class_vars = set(dir(cls))

        valid_names = model_fields | class_vars

        # Validate attributes
        for name in cls.attributes:
            if name not in valid_names:
                msg = f"{cls.__name__}: attribute '{name}' is not defined as a field or class variable. Please contact a MuJoCo Mojo developer."
                logger.error(msg)
                raise TypeError(msg)

        # Validate children
        for name in cls.children:
            if name not in valid_names:
                msg = f"{cls.__name__}: child '{name}' is not defined as a field or class variable. Please contact a MuJoCo Mojo developer."
                logger.error(msg)
                raise TypeError(msg)

        # Validate non_xml_fields
        for name in cls.non_xml_fields:
            if name not in valid_names:
                msg = f"{cls.__name__}: non_xml_fields entry '{name}' is not defined as a field or class variable. Please contact a MuJoCo Mojo developer."
                logger.error(msg)
                raise TypeError(msg)

        # Every class must explicitly define its own tag (an empty string is fine for
        # classes that only ever get flattened into a parent's attributes via
        # `_collect_xml_attributes`), so that `to_xml` never fails with a confusing
        # AttributeError deep in serialization.
        # the base of the default entries takes its tag from the element class each one also derives from
        if not hasattr(cls, "tag") and not cls._in_default:
            msg = f"{cls.__name__}: must define 'tag' (use an empty string if this class is never rendered as its own XML element). Please contact a MuJoCo Mojo developer."
            logger.error(msg)
            raise TypeError(msg)

        # Classes that exist purely to be inherited from (never directly serialized)
        # opt out of the field-coverage check below by directly subclassing ABC.
        # a default entry holds only the settings of its element's fields, which it checks itself
        if ABC not in cls.__bases__ and not cls._in_default:
            accounted = (
                set(cls.attributes) | set(cls.children) | set(cls.non_xml_fields)
            )
            for name, field_info in cls.model_fields.items():
                if name in accounted:
                    continue
                if get_origin(field_info.annotation) is Literal:
                    # discriminator fields are never real XML attributes
                    continue
                msg = f"{cls.__name__}: field '{name}' is not listed in attributes, children, or non_xml_fields. Please contact a MuJoCo Mojo developer."
                logger.error(msg)
                raise TypeError(msg)

        if (
            "name" in cls.model_fields
            and cls._mjt_obj is None
            and cls.tag != "worldbody"
        ):
            # only warning if some named objects truly don't have a MuJoCo counterpart
            msg = f"{cls.__name__}: class has a name attribute but no mjtObj definition. This may be an error on behalf of the MuJoCo Mojo developer."
            logger.error(msg)
            raise TypeError(msg)

    @model_validator(mode="after")
    def enforce_exclusive_groups(self) -> XMLModel:
        """Ensures that only one attribute in each exclusive group is set."""
        for group in self.__exclusive_groups__:
            count = sum(getattr(self, field) is not None for field in group)
            if count > 1:
                msg = f"{type(self).__name__}: Only one of {group} may be specified"
                logger.error(msg)
                raise ValueError(msg)
        return self

    def get_id(self, mj_model: mujoco.MjModel) -> int:
        """Generic ID lookup that works for any subclass defining mjt_obj and name."""
        # early exit if the ID has already been found. this runs for every runtime accessor on every
        # timestep, and reading a private attribute goes through pydantic's slow `__getattr__`, so the
        # dict that holds it is read directly
        private = self.__pydantic_private__
        cached = int(private["_id_cache"] if private is not None else self._id_cache)
        if cached != -1:
            return cached

        # 1. Check if this specific class supports ID lookup
        if self._mjt_obj is None:
            msg = f"Class '{self.__class__.__name__}' does not map to a MuJoCo runtime object."
            logger.error(msg)
            raise TypeError(msg)

        # 2. Get the name (supporting your custom TypeHints)
        name = getattr(self, "name", None)

        if name is None:
            # Special case for 'worldbody' which MuJoCo implicitly calls "world"
            if self.tag == "worldbody":
                name = "world"
            else:
                msg = f"Instance of {self.__class__.__name__} has no name defined."
                logger.error(msg)
                raise ValueError(msg)

        # 3. Perform the MuJoCo lookup
        obj_id = mujoco.mj_name2id(mj_model, self._mjt_obj, name)

        if obj_id == -1:
            msg = f"Could not find {self._mjt_obj.name} '{name}' in MjModel."
            logger.error(msg)
            raise ValueError(msg)

        self._id_cache = obj_id
        return obj_id

    def cache_ids(self, mj_model: mujoco.MjModel) -> None:
        """Looks up the runtime ID of every named object in this tree in `mj_model` and keeps it, so that `get_id` is a read from then on.

        An object that `mj_model` has no object of that name for is left unresolved, and `get_id` raises for it as before. An ID kept from compiling the same object into another model is replaced, which `get_id` alone would not do.

        Args:
            mj_model: The compiled model the tree was written to.

        """
        for node in self._iter_tree():
            if node._mjt_obj is None:
                continue
            name = getattr(node, "name", None)
            if name is None and node.tag == "worldbody":
                name = "world"
            if name is not None:
                node._id_cache = mujoco.mj_name2id(mj_model, node._mjt_obj, name)

    def _iter_tree(self) -> Iterator[XMLModel]:
        """Yields this model and all its XMLModel children recursively."""
        yield self

        for field in self.attributes:
            value = getattr(self, field, None)
            if isinstance(value, XMLModel):
                yield from value._iter_tree()

        for field in self.children:
            value = getattr(self, field, None)
            if value is None:
                continue
            items = value if isinstance(value, list) else [value]
            for item in items:
                if isinstance(item, XMLModel):
                    yield from item._iter_tree()

    def bundle_assets(self, target_dir: Path, rel_to_xml: Path) -> bool:
        """Crawls the entire XMLModel tree. Any attribute that is a Path object is copied to target_dir/assets and the model is updated to a relative path.

        Returns:
            Whether any asset was bundled.

        Two different source files sharing a basename (e.g. textures/wood/texture.png and textures/steel/texture.png) are disambiguated by nesting them under real parent directory names; byte-identical files sharing a basename are treated as duplicates and collapse to one destination/one copy. A file already in target_dir with other content, such as one from an earlier call or another trial, is left as it is, and this model's file goes to a folder of its own beside it.

        """
        target_dir.mkdir(parents=True, exist_ok=True)

        slots = collect_asset_slots(self)
        if not slots:
            return False

        plan = compute_asset_destinations(slots)
        prefer_symlinks = MujocoMojoSettings().general.symlink

        # copy once per unique destination, not once per source - true duplicates
        # (same content, same basename) share one destination and should only be
        # locked/hashed/copied once
        first_source_for_dest: dict[Path, Path] = {}
        for source, dest in plan.destinations.items():
            first_source_for_dest.setdefault(dest, source)

        # where each one ended up, which is not where it was planned when that holds something else
        landed: dict[Path, Path] = {}
        for dest, source in first_source_for_dest.items():
            copied = copy_asset(
                source,
                target_dir / dest,
                known_checksum=plan.source_checksums.get(source),
                prefer_symlinks=prefer_symlinks,
            )
            landed[dest] = copied.relative_to(target_dir)

        apply_asset_destinations(
            slots,
            {source: landed[dest] for source, dest in plan.destinations.items()},
            rel_to_xml,
        )
        return True


class KinematicContainer(XMLModel, ABC):
    """An element of the kinematic tree that holds others, whose order in the XML sets their ids."""

    tag = ""

    non_xml_fields = ("child_order",)
    """The fields that are not written to the XML."""

    child_order: list[KinematicChild] = Field(
        default_factory=list, exclude_if=is_empty_list
    )
    """The field each child comes from, in the order to write them: `["bodies", "frames"]` writes the first of `bodies`, then the first of `frames`. Children it does not name follow. Left empty, children are written grouped by field, which `Mujoco.from_xml` keeps unless the grouping would change an id."""

    def _ordered_children(self, by_field: Mapping[str, list[Element]]) -> list[Element]:
        """The child elements in the order of `child_order`."""
        if not self.child_order:
            return super()._ordered_children(by_field)
        queues = {field: iter(group) for field, group in by_field.items()}
        named = [
            child
            for field in self.child_order
            if field in queues and (child := next(queues[field], None)) is not None
        ]
        return named + [child for queue in queues.values() for child in queue]
