# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

from typing import Any

import pytest

from mujoco_mojo.utils.dataframe import origin_for_positions_only
from mujoco_mojo.utils.filters import RotationFilter, ScaleFilter
from mujoco_mojo.utils.layers.dojo.lab_graph import editor_catalog
from mujoco_mojo.utils.layers.dojo.routers.mosaic import _is_enum_column
from mujoco_mojo.utils.signal_metadata import ColumnMetadata


def _frame_filter() -> RotationFilter:
    return RotationFilter(
        quat_col="Bodies/B/quat", origin_col="Bodies/B/xpos", invert=True
    )


def test_origin_is_kept_for_position_columns() -> None:
    f = _frame_filter()
    assert origin_for_positions_only(f, "point") is f


@pytest.mark.parametrize("transform_type", ["vector", "quaternion", None])
def test_origin_is_dropped_for_everything_else(transform_type: str | None) -> None:
    """Free vectors, and columns with no tag (older runs, custom signals, lab outputs), are only rotated."""
    f = _frame_filter()
    result = origin_for_positions_only(f, transform_type)
    assert isinstance(result, RotationFilter)
    assert result.origin_col is None
    assert result.quat_col == "Bodies/B/quat"
    assert f.origin_col == "Bodies/B/xpos"  # the original filter is not mutated


def test_other_filters_are_untouched() -> None:
    f = ScaleFilter(factor=2.0, offset=0.0)
    assert origin_for_positions_only(f, None) is f


def test_a_column_with_an_enumeration_map_is_an_enum_column() -> None:
    assert _is_enum_column(ColumnMetadata(enumeration_map={"A": 0}))
    assert not _is_enum_column(ColumnMetadata(unit="meter"))
    assert not _is_enum_column(ColumnMetadata())
    assert not _is_enum_column(None)


def _signal_out_settings() -> dict[str, dict[str, Any]]:
    """The settings the Lab draws on a Signal Out node, by name."""
    [node] = [n for n in editor_catalog() if n["type"] == "Signal/signal_out"]
    return {setting["name"]: setting for setting in node["settings"]}


def test_signal_out_enumeration_map_is_free_text() -> None:
    """A dict-valued field has no fixed choices, so the Lab offers a text box (JSON, parsed by the model)."""
    setting = _signal_out_settings()["enumeration_map"]
    assert (setting["widget"], setting["choices"]) == ("text", [])


def test_signal_out_fields_cover_every_column_metadata_field() -> None:
    """The Lab's Signal Out node is generated from ColumnMetadata, so it cannot lag behind the model."""
    settings = _signal_out_settings()
    assert list(settings) == ["label", *ColumnMetadata.model_fields]
    assert all(s["description"] for s in settings.values())


def test_signal_out_fields_offer_a_combo_only_for_fixed_choices() -> None:
    settings = _signal_out_settings()
    assert settings["transform_type"]["choices"] == [
        "point",
        "vector",
        "quaternion",
        "scalar",
    ]
    for free_text in ("unit", "dimension", "quantity"):
        assert settings[free_text]["choices"] == []
