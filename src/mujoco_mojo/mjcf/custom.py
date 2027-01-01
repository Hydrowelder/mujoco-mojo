# SPDX-FileCopyrightText: 2021 DeepMind Technologies Limited
# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0
# SPDX-License-Identifier: CC-BY-4.0

"""The `<custom>` element and the numbers, texts, and lists of elements it holds."""

from __future__ import annotations

from typing import ClassVar, Self

import mujoco
import numpy as np
from pydantic import Field, PositiveInt, field_validator, model_validator

from mujoco_mojo.mjcf.xml_model import XMLModel
from mujoco_mojo.typing import NumericName, TextName, TupleName, VecN
from mujoco_mojo.utils.log import get_logger
from mujoco_mojo.utils.utils import is_empty_list

logger = get_logger(__name__)

__all__ = [
    "Custom",
    "CustomNumeric",
    "CustomText",
    "CustomTuple",
    "CustomTupleElement",
]


class CustomNumeric(XMLModel):
    """This element creates a custom numeric array in mjModel."""

    tag = "numeric"

    attributes = ("name", "size", "data")

    _mjt_obj: ClassVar[mujoco.mjtObj | None] = mujoco.mjtObj.mjOBJ_NUMERIC

    name: NumericName = Field(strict=True)
    """The name of the array. This attribute is required because the only way to find a custom element of interest at runtime is through its name."""

    size: PositiveInt | None = None
    """If specified this attribute sets the size of the data array, in doubles. If this attribute is not specified, the size will be inferred from the actual data array below."""

    data: VecN | None = None
    """Numeric data to be copied into mjModel. If size is specified, the length of the array given here cannot exceed the specified size. If the length of the array is smaller, the missing components are set to 0. Note that custom arrays can be created for storing information at runtime - which is why data initialization is optional. It becomes required only when the array size is omitted."""

    @model_validator(mode="after")
    def validate_length(self) -> Self:
        """Requires a size or some data, and no more data than the size."""
        given = 0 if self.data is None else np.size(self.data)
        if self.size is None and not given:
            msg = "A custom numeric needs data or a size."
            logger.error(msg)
            raise ValueError(msg)
        if self.size is not None and given > self.size:
            msg = f"A custom numeric of size {self.size} was given {given} values."
            logger.error(msg)
            raise ValueError(msg)
        return self


class CustomText(XMLModel):
    """This element creates a custom text field in mjModel. It could be used to store keyword commands for user callbacks and other custom computations."""

    tag = "text"

    attributes = ("name", "data")

    xml_text_attribute = "data"
    """The field that a CDATA section fills."""

    _mjt_obj: ClassVar[mujoco.mjtObj | None] = mujoco.mjtObj.mjOBJ_TEXT

    name: TextName = Field(strict=True)
    """Name of the custom text field."""

    data: str = Field(min_length=1)
    """Custom text to be copied into mjModel. Alternatively, the text can be provided in a CDATA section of the form `<![CDATA[ ... ]]>` in the `<text>` element."""


class CustomTupleElement(XMLModel):
    """This adds an element to the tuple."""

    tag = "element"

    attributes = ("objtype", "objname", "prm")

    objtype: str
    """Type of the object being added."""

    objname: str
    """Name of the object being added. The type and name must reference a named MuJoCo element defined somewhere in the model. Tuples can also be referenced (including self-references)."""

    prm: float = 0
    """Real-valued parameter associated with this element of the tuple. Its use is up to the user."""

    @field_validator("objtype")
    @classmethod
    def validate_objtype(cls, value: str) -> str:
        """Requires a type of object that MuJoCo knows."""
        if mujoco.mju_str2Type(value) == mujoco.mjtObj.mjOBJ_UNKNOWN:
            msg = f"{value!r} is not a type of MuJoCo object."
            logger.error(msg)
            raise ValueError(msg)
        return value


class CustomTuple(XMLModel):
    """This element creates a custom tuple, which is a list of MuJoCo objects. The list is created by referencing the desired objects by name."""

    tag = "tuple"

    attributes = ("name",)
    children = ("elements",)
    """The fields written as child elements."""

    _mjt_obj: ClassVar[mujoco.mjtObj | None] = mujoco.mjtObj.mjOBJ_TUPLE

    name: TupleName = Field(strict=True)
    """Name of the custom tuple."""

    elements: list[CustomTupleElement] = Field(
        default_factory=list, exclude_if=is_empty_list
    )
    """The objects in the tuple, in order."""


class Custom(XMLModel):
    """This is a grouping element for custom numeric and text elements. It does not have attributes."""

    tag = "custom"

    children = ("numerics", "texts", "tuples")
    """The fields written as child elements."""

    numerics: list[CustomNumeric] = Field(
        default_factory=list, exclude_if=is_empty_list
    )
    """Custom numeric arrays."""

    texts: list[CustomText] = Field(default_factory=list, exclude_if=is_empty_list)
    """Custom text fields."""

    tuples: list[CustomTuple] = Field(default_factory=list, exclude_if=is_empty_list)
    """Custom lists of objects."""
