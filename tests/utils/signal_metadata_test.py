# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

import json
from enum import Enum, IntEnum

import pint
import pytest

from mujoco_mojo.utils.filters.filters import ureg
from mujoco_mojo.utils.signal_metadata import (
    ColumnMetadata,
    Dimension,
    TransformType,
    angle_metadata,
    angular_rate_metadata,
    dim,
    dimensionless_metadata,
    force_or_torque,
    merge_signal_metadata,
    torque_metadata,
    unit,
)


def test_torque_and_energy_are_not_aliased_but_are_dimensionally_equal() -> None:
    """TORQUE and ENERGY must stay distinct enum members (not collapsed by Python's enum aliasing), while still being the same Pint dimensionality so Pint accepts either as valid."""
    assert Dimension.TORQUE is not Dimension.ENERGY
    assert ureg.get_dimensionality(Dimension.TORQUE.value) == ureg.get_dimensionality(
        Dimension.ENERGY.value
    )


def test_dim_and_unit_build_expected_metadata() -> None:
    assert dim(Dimension.LENGTH).model_dump() == {"dimension": "[length]"}
    assert unit("meter").model_dump() == {"unit": "meter"}


def test_torque_metadata_includes_quantity_hint() -> None:
    assert torque_metadata().model_dump() == {
        "dimension": Dimension.TORQUE.value,
        "quantity": "torque",
    }


def test_angle_and_angular_rate_metadata_use_radian_unit() -> None:
    assert angle_metadata().model_dump() == {"unit": "radian"}
    assert angular_rate_metadata().model_dump() == {"unit": "radian / second"}
    assert angular_rate_metadata(per="second ** 2").model_dump() == {
        "unit": "radian / second ** 2"
    }


def test_dimensionless_metadata() -> None:
    assert dimensionless_metadata().model_dump() == {"dimension": "[]"}


def test_force_or_torque_dispatches_on_joint_type() -> None:
    import mujoco

    assert force_or_torque(int(mujoco.mjtJoint.mjJNT_SLIDE)) == dim(Dimension.FORCE)
    assert force_or_torque(int(mujoco.mjtJoint.mjJNT_HINGE)) == torque_metadata()
    assert force_or_torque(int(mujoco.mjtJoint.mjJNT_BALL)) == torque_metadata()
    assert force_or_torque(int(mujoco.mjtJoint.mjJNT_FREE)) == torque_metadata()


def test_merge_signal_metadata_with_no_builtin_or_user() -> None:
    assert not merge_signal_metadata(None, "xpos", None)
    assert not merge_signal_metadata(None, "xpos", {})
    assert not merge_signal_metadata(None, "xpos", {"other": {"a": "b"}})


def test_merge_signal_metadata_user_only() -> None:
    merged = merge_signal_metadata(None, "xpos", {"xpos": {"display_name": "X"}})
    assert merged.model_dump() == {"display_name": "X"}


def test_merge_signal_metadata_builtin_only() -> None:
    merged = merge_signal_metadata(dim(Dimension.LENGTH), "xpos", None)
    assert merged.model_dump() == {"dimension": "[length]"}


def test_merge_signal_metadata_user_overrides_builtin_keys() -> None:
    merged = merge_signal_metadata(
        dim(Dimension.LENGTH),
        "xpos",
        {"xpos": {"dimension": "[time]", "display_name": "X"}},
    )
    assert merged.model_dump() == {"dimension": "[time]", "display_name": "X"}


def test_transform_type_metadata_builds_expected_metadata() -> None:
    assert TransformType.POINT.metadata.model_dump() == {"transform_type": "point"}
    assert TransformType.VECTOR.metadata.model_dump() == {"transform_type": "vector"}
    assert TransformType.QUATERNION.metadata.model_dump() == {
        "transform_type": "quaternion"
    }
    assert TransformType.SCALAR.metadata.model_dump() == {"transform_type": "scalar"}
    assert ColumnMetadata.validated({"transform_type": "scalar"}).transform_type == (
        TransformType.SCALAR
    )


# --- ColumnMetadata ---


def test_column_metadata_omits_unset_fields() -> None:
    """Unset fields are left out of every dump, so the footer JSON only carries what was tagged."""
    meta = ColumnMetadata(dimension="[length]")
    assert meta.model_dump() == {"dimension": "[length]"}
    assert meta.model_dump(mode="json") == {"dimension": "[length]"}
    assert ColumnMetadata().model_dump() == {}


def test_column_metadata_keeps_extra_fields() -> None:
    meta = ColumnMetadata.model_validate({"unit": "meter", "display_name": "Length"})
    assert meta.model_dump() == {"unit": "meter", "display_name": "Length"}
    assert (meta.model_extra or {})["display_name"] == "Length"


def test_column_metadata_serializes_transform_type_as_a_plain_string() -> None:
    dumped = ColumnMetadata(transform_type=TransformType.POINT).model_dump(mode="json")
    assert dumped == {"transform_type": "point"}
    assert isinstance(dumped["transform_type"], str)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"dimension": "not_a_dimension"}, "Invalid signal metadata dimension"),
        ({"unit": "not_a_unit"}, "Invalid signal metadata unit"),
        ({"dimension": "[length]", "unit": "newton"}, "do not"),
        ({"transform_type": "diagonal"}, "Invalid signal metadata transform_type"),
    ],
)
def test_column_metadata_rejects_invalid_values(
    kwargs: dict[str, str], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        ColumnMetadata.model_validate(kwargs)


def test_column_metadata_accepts_matching_unit_and_dimension() -> None:
    meta = ColumnMetadata(dimension="[length] / [time]", unit="meter / second")
    assert meta.unit == "meter / second"


def test_column_metadata_merge_right_side_wins_and_keeps_extras() -> None:
    left = ColumnMetadata.model_validate(
        {"dimension": "[length]", "note": "a", "quantity": "x"}
    )
    right = ColumnMetadata.model_validate({"dimension": "[time]", "extra": "b"})
    merged = left | right
    assert merged.model_dump() == {
        "dimension": "[time]",
        "quantity": "x",
        "note": "a",
        "extra": "b",
    }
    # neither operand is mutated
    assert left.dimension == "[length]"


def test_column_metadata_merge_does_not_erase_with_unset_fields() -> None:
    assert (dim(Dimension.LENGTH) | ColumnMetadata()).dimension == "[length]"


def test_column_metadata_truthiness_follows_whether_anything_is_set() -> None:
    assert not ColumnMetadata()
    assert ColumnMetadata(unit="meter")


def test_column_metadata_validated_checks_unchecked_merges() -> None:
    """Per-timestep merges skip validation, so registration must still catch a bad value."""
    unchecked = ColumnMetadata.unchecked({"unit": "not_a_unit"})
    with pytest.raises(ValueError, match="Invalid signal metadata unit"):
        ColumnMetadata.validated(unchecked)


def test_column_metadata_lenient_keeps_an_invalid_entry() -> None:
    meta = ColumnMetadata.lenient({"unit": "not_a_unit", "label": "x"})
    assert meta.unit == "not_a_unit"
    assert meta.model_dump() == {"unit": "not_a_unit", "label": "x"}


# --- description ---


def test_empty_description_is_unset() -> None:
    """The default is an empty string, which is left out of a dump and does not make the metadata truthy."""
    meta = ColumnMetadata()
    assert not meta
    assert meta.model_dump() == {}
    assert ColumnMetadata(description="x").model_dump() == {"description": "x"}


def test_description_changes_the_hash() -> None:
    """Unlike `enumeration_map`, a string is hashable, so the hash sees it."""
    a = ColumnMetadata(description="a")
    b = ColumnMetadata(description="b")
    assert hash(a) != hash(b)
    assert a != b
    assert hash(a) == hash(ColumnMetadata(description="a"))


def test_description_merge_right_side_wins_and_unset_does_not_erase() -> None:
    builtin = dim(Dimension.FORCE) | ColumnMetadata(description="builtin text")
    assert (builtin | ColumnMetadata(description="user text")).description == (
        "user text"
    )
    assert (builtin | ColumnMetadata(unit="newton")).description == "builtin text"


def test_merge_signal_metadata_puts_the_builtin_description_under_the_override() -> (
    None
):
    builtin = dim(Dimension.FORCE)
    assert merge_signal_metadata(
        builtin, "f", None, description="builtin text"
    ) == builtin | ColumnMetadata(description="builtin text")
    user = {"f": {"description": "user text"}}
    merged = merge_signal_metadata(builtin, "f", user, description="builtin text")
    assert merged.description == "user text"
    # a column with no other built-in metadata still gets the description
    assert merge_signal_metadata(None, "f", None, description="text").model_dump() == {
        "description": "text"
    }
    assert merge_signal_metadata(builtin, "f", None) == builtin


# --- enumeration_map ---


class _Mode(IntEnum):
    IDLE = 0
    RUNNING = 1
    FAULT = 7
    # an alias of RUNNING: iterating the class skips it
    ACTIVE = 1


def test_enumeration_map_round_trips_through_json() -> None:
    """The map is stored in the parquet footer as JSON, so label keys must survive a round trip."""
    meta = ColumnMetadata(enumeration_map={"IDLE": 0, "FAULT": 7})
    dumped = json.loads(json.dumps(meta.model_dump(mode="json")))
    assert dumped == {"enumeration_map": {"IDLE": 0, "FAULT": 7}}
    assert ColumnMetadata.validated(dumped) == meta


def test_enumeration_map_rejects_two_labels_for_one_code() -> None:
    with pytest.raises(ValueError, match="code 1 to both 'A' and 'B'"):
        ColumnMetadata(enumeration_map={"A": 1, "B": 1})


def test_enumeration_map_rejects_an_empty_label() -> None:
    with pytest.raises(ValueError, match="empty label"):
        ColumnMetadata(enumeration_map={"": 0})


def test_enumeration_map_empty_means_unset() -> None:
    meta = ColumnMetadata(enumeration_map={})
    assert meta.enumeration_map is None
    assert not meta
    assert meta.model_dump() == {}


def test_enumeration_map_accepts_a_json_object_string() -> None:
    """The Signal Lab's Signal Out node edits the map as free text."""
    meta = ColumnMetadata.model_validate({"enumeration_map": '{"IDLE": 0, "RUN": 2}'})
    assert meta.enumeration_map == {"IDLE": 0, "RUN": 2}


def test_enumeration_map_rejects_text_that_is_not_json() -> None:
    with pytest.raises(ValueError, match="expected a JSON object"):
        ColumnMetadata.model_validate({"enumeration_map": "IDLE=0"})


def test_enumeration_map_does_not_change_the_hash() -> None:
    """A dict is not hashable, so the hash covers the scalar fields only; equality still sees the map."""
    a = ColumnMetadata(enumeration_map={"A": 0})
    b = ColumnMetadata(enumeration_map={"A": 1})
    assert hash(a) == hash(b)
    assert a != b
    assert a == ColumnMetadata(enumeration_map={"A": 0})


def test_enumeration_map_merge_replaces_the_whole_map() -> None:
    merged = ColumnMetadata(enumeration_map={"A": 0, "B": 1}) | ColumnMetadata(
        enumeration_map={"Z": 9}
    )
    assert merged.enumeration_map == {"Z": 9}


def test_from_enum_maps_each_member_name_to_its_value() -> None:
    meta = ColumnMetadata.from_enum(_Mode)
    # the ACTIVE alias is skipped, and the code gap (no 2..6) is kept
    assert meta.enumeration_map == {"IDLE": 0, "RUNNING": 1, "FAULT": 7}


def test_from_enum_tags_the_column_dimensionless() -> None:
    assert ColumnMetadata.from_enum(_Mode).dimension == "[]"


def test_from_enum_rejects_non_integer_values() -> None:
    class Color(Enum):
        RED = "red"

    with pytest.raises(TypeError, match=r"Color\.RED"):
        ColumnMetadata.from_enum(Color)


def test_from_enum_rejects_bool_values() -> None:
    class Flag(Enum):
        ON = True

    with pytest.raises(TypeError, match=r"Flag\.ON"):
        ColumnMetadata.from_enum(Flag)


def test_from_enum_rejects_an_empty_enum() -> None:
    class Empty(Enum):
        pass

    with pytest.raises(ValueError, match="no members"):
        ColumnMetadata.from_enum(Empty)


def test_column_metadata_json_schema_lists_the_declared_fields() -> None:
    """The Lab's Signal Out node is generated from this schema, so it must cover every declared field."""
    schema = ColumnMetadata.model_json_schema()
    assert set(schema["properties"]) == set(ColumnMetadata.model_fields)
    assert {
        "unit",
        "dimension",
        "quantity",
        "transform_type",
        "enumeration_map",
        "description",
    } <= set(schema["properties"])
    assert all(p.get("description") for p in schema["properties"].values())


def test_all_dimension_expressions_are_valid_pint_dimensions() -> None:
    """Every Dimension member must parse as a valid Pint dimension expression."""
    for member in Dimension:
        try:
            ureg.get_dimensionality(member.value)
        except (pint.UndefinedUnitError, pint.DefinitionSyntaxError) as e:
            pytest.fail(f"Dimension.{member.name} ({member.value!r}) is invalid: {e}")
