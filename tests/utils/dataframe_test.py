# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

import numpy as np
import polars as pl
import pytest

from mujoco_mojo.stochas import UnitSystem
from mujoco_mojo.typing import BodyName, SignalCategory
from mujoco_mojo.utils.column import Column
from mujoco_mojo.utils.dataframe import MojoDataFrame, unit_conversion
from mujoco_mojo.utils.defaults import TIME_COLUMN_NAME
from mujoco_mojo.utils.filters import AnyFilter, RotationFilter, ScaleFilter
from mujoco_mojo.utils.signal_metadata import ColumnMetadata, TransformType


@pytest.fixture
def sample_data() -> pl.DataFrame:
    """Generates a representative telemetry dataset for testing."""
    data = {
        TIME_COLUMN_NAME: [0.0, 0.1, 0.2],
        "Bodies/racket/xpos:x": [1.0, 1.1, 1.2],
        "Bodies/racket/xpos:y": [0.0, 0.1, 0.2],
        "Bodies/racket/xpos:z": [0.0, 0.0, 0.0],
        "Bodies/racket/xiquat:x": [0.0, 0.0, 0.0],  # Triplet
        "Bodies/racket/xiquat:y": [0.0, 0.0, 0.0],
        "Bodies/racket/xiquat:z": [0.0, 0.0, 0.0],
        "Bodies/racket/xiquat:w": [1.0, 1.0, 1.0],
        "Joints/hinge_1/qpos": [0.5, 0.6, 0.7],
        "Bodies/racket/nutation_deg": [10.0, 11.0, 12.0],
        "Sensors/gyro/data:x": [0.1, 0.2, 0.3],  # Another triplet
        "Sensors/gyro/data:y": [0.1, 0.2, 0.3],
        "Sensors/gyro/data:z": [0.1, 0.2, 0.3],
    }
    return pl.DataFrame(data)


# --- IO & Initialization Tests ---


def test_read_parquet_with_no_rows_reads_the_schema(
    tmp_path: Path, sample_data: MojoDataFrame
) -> None:
    """`n_rows=0` gives a frame with no rows that still has every column and its type, for finding out what a file holds without reading it."""
    path = tmp_path / "test.parquet"
    sample_data.write_parquet(path)

    schema_df = MojoDataFrame.read_parquet(path, n_rows=0)
    assert isinstance(schema_df, pl.DataFrame)
    assert schema_df.height == 0
    assert schema_df.schema == sample_data.schema
    # the namespace works on it, which is what the Dojo builds its signal lists from
    assert schema_df.mojo.columns == sample_data.mojo.columns


def test_from_columns(tmp_path: Path, sample_data: MojoDataFrame) -> None:
    """Verifies that only specific columns are loaded."""
    path = tmp_path / "test.parquet"
    sample_data.write_parquet(path)

    cols = [TIME_COLUMN_NAME, "Bodies/racket/xpos:x"]
    col_df = MojoDataFrame.read_parquet(path, columns=cols)
    assert col_df.columns == cols
    assert col_df.height == 3


def test_read_column_metadata_returns_models(tmp_path: Path) -> None:
    import json

    path = tmp_path / "meta.parquet"
    pl.DataFrame({"a": [1.0]}).write_parquet(
        path,
        metadata={
            "column_metadata": json.dumps(
                {"a": {"unit": "meter", "transform_type": "point", "note": "x"}}
            )
        },
    )

    meta = MojoDataFrame.read_column_metadata(path)
    assert meta["a"] == ColumnMetadata.model_validate(
        {"unit": "meter", "transform_type": "point", "note": "x"}
    )


def test_read_column_metadata_still_loads_an_invalid_entry(tmp_path: Path) -> None:
    """A file written by another version with a unit Pint rejects must still open."""
    import json

    path = tmp_path / "meta.parquet"
    pl.DataFrame({"a": [1.0], "b": [2.0]}).write_parquet(
        path,
        metadata={
            "column_metadata": json.dumps(
                {"a": {"unit": "not_a_unit"}, "b": {"unit": "meter"}}
            )
        },
    )

    meta = MojoDataFrame.read_column_metadata(path)
    assert meta["a"].unit == "not_a_unit"
    assert meta["b"].unit == "meter"


# --- Selection Logic Tests ---


def test_select_category(sample_data: MojoDataFrame) -> None:
    """Tests filtering by top-level SignalCategory."""
    bodies = sample_data.mojo.select_category(SignalCategory.BODIES)
    assert all(c.startswith("Bodies/") for c in bodies.columns)
    assert "Joints/hinge_1/qpos" not in bodies.columns


def test_select_name(sample_data: MojoDataFrame) -> None:
    """Tests filtering by object name across categories."""
    racket = sample_data.mojo.select_name("racket")
    # Should include xpos, xiquat, and nutation
    assert "Bodies/racket/xpos:x" in racket.columns
    assert "Bodies/racket/nutation_deg" in racket.columns
    assert "Joints/hinge_1/qpos" not in racket.columns


def test_select_attribute(sample_data: MojoDataFrame) -> None:
    """Tests selecting a specific attribute (vector component) across channels."""
    x_attr = sample_data.mojo.select_attribute("x")
    assert x_attr.columns == [
        "Bodies/racket/xpos:x",
        "Bodies/racket/xiquat:x",
        "Sensors/gyro/data:x",
    ]

    # columns with no ':attr' suffix are not matched
    nutation = sample_data.mojo.select_attribute("nutation_deg")
    assert nutation.columns == []


def test_select_body(sample_data: MojoDataFrame) -> None:
    """Tests the specific body selection helper."""
    body_df = sample_data.mojo.select_body(BodyName("racket"))
    assert "Bodies/racket/xpos:x" in body_df.columns
    assert "Joints/hinge_1/qpos" not in body_df.columns


def test_select_body_includes_scalar_channels() -> None:
    """A body's scalar channels (`Bodies/box:ke_trans`) belong to it as much as its vector groups."""
    df = MojoDataFrame.from_dict(
        {
            "Bodies/box/xpos:x": [1.0],
            "Bodies/box:ke_trans": [2.0],
            "Bodies/box2:ke_trans": [3.0],
            "Sites/box/xpos:x": [4.0],
        }
    )
    assert df.mojo.select_body(BodyName("box")).columns == [
        "Bodies/box/xpos:x",
        "Bodies/box:ke_trans",
    ]


def test_select_requirement_returns_that_requirements_result() -> None:
    """A requirement checked as the run goes posts `Requirements/<name>:result`, and only that requirement's column is selected."""
    df = MojoDataFrame.from_dict(
        {
            "time": [0.0, 1.0],
            "Requirements/boxes_stay_apart:result": [1.0, 0.0],
            "Requirements/boxes_stay_apart_2:result": [1.0, 1.0],
            "Requirements/peak_force:result": [1.0, 1.0],
            "Bodies/boxes_stay_apart:ke_total": [2.0, 3.0],
        }
    )

    assert df.mojo.select_requirement("boxes_stay_apart").columns == [
        "Requirements/boxes_stay_apart:result"
    ]
    assert df.mojo.select_requirement("no_such_requirement").columns == []


def test_typed_selectors_match_names_literally() -> None:
    """Object names are compared as parts, so regex characters in a name do not match other objects."""
    df = MojoDataFrame.from_dict(
        {"Bodies/arm.1/xpos:x": [1.0], "Bodies/armX1/xpos:x": [2.0]}
    )
    assert df.mojo.select_body(BodyName("arm.1")).columns == ["Bodies/arm.1/xpos:x"]

    spiky = MojoDataFrame.from_dict(
        {"Bodies/(arm) #1+2/xpos:x": [1.0], "Bodies/(arm) #1/xpos:x": [2.0]}
    )
    assert spiky.mojo.select_body(BodyName("(arm) #1+2")).columns == [
        "Bodies/(arm) #1+2/xpos:x"
    ]


def test_columns_parses_the_frame_and_skips_free_form_names(
    sample_data: MojoDataFrame,
) -> None:
    df = MojoDataFrame.from_dict(
        {TIME_COLUMN_NAME: [0.0], "Bodies/a/xpos:x": [1.0], "My Output//x": [2.0]}
    )
    assert df.mojo.columns == [
        Column(category=TIME_COLUMN_NAME),
        Column(category="Bodies", subgroups=("a", "xpos"), attr="x"),
    ]


def test_select_accepts_columns_and_strings(sample_data: MojoDataFrame) -> None:
    by_string = sample_data.mojo.select("Bodies/racket/xpos")
    assert by_string.columns == [
        "Bodies/racket/xpos:x",
        "Bodies/racket/xpos:y",
        "Bodies/racket/xpos:z",
    ]
    by_column = sample_data.mojo.select(
        Column(category="Bodies", subgroups=("racket", "xpos"))
    )
    assert by_column.columns == by_string.columns


def test_select_takes_several_columns_and_an_attr_only_column(
    sample_data: MojoDataFrame,
) -> None:
    every_x = sample_data.mojo.select(Column(category="Bodies", attr="x"))
    assert every_x.columns == ["Bodies/racket/xpos:x", "Bodies/racket/xiquat:x"]
    both = sample_data.mojo.select(TIME_COLUMN_NAME, "Sensors/gyro")
    assert both.columns == [
        TIME_COLUMN_NAME,
        "Sensors/gyro/data:x",
        "Sensors/gyro/data:y",
        "Sensors/gyro/data:z",
    ]


def test_select_with_no_match_is_empty(sample_data: MojoDataFrame) -> None:
    assert sample_data.mojo.select("Bodies/nothing").columns == []


def _pose_frame() -> MojoDataFrame:
    return MojoDataFrame.from_dict(
        {
            TIME_COLUMN_NAME: [0.0, 0.1],
            "Sites/A/xpos:x": [1.0, 4.0],
            "Sites/A/xpos:y": [2.0, 5.0],
            "Sites/A/xpos:z": [3.0, 6.0],
            # deliberately not in w, x, y, z order: columns are read by name
            "Sites/A/quat:x": [0.0, 0.0],
            "Sites/A/quat:y": [0.0, 0.0],
            "Sites/A/quat:z": [0.0, 1.0],
            "Sites/A/quat:w": [1.0, 0.0],
        }
    )


def test_pose_at_reads_one_row_by_column_name() -> None:
    first = _pose_frame().mojo.pose_at(0, "Sites/A")
    assert np.allclose(first.pos, [1.0, 2.0, 3.0])
    assert np.allclose(first.quat, [1.0, 0.0, 0.0, 0.0])  # w, x, y, z

    second = _pose_frame().mojo.pose_at(1, Column(category="Sites", subgroups=("A",)))
    assert np.allclose(second.pos, [4.0, 5.0, 6.0])
    assert np.allclose(second.quat, [0.0, 0.0, 0.0, 1.0])


def test_pose_at_raises_naming_the_missing_columns() -> None:
    df = _pose_frame().drop("Sites/A/quat:w", "Sites/A/xpos:z")
    with pytest.raises(ValueError, match="Sites/A/quat:w") as excinfo:
        df.mojo.pose_at(0, "Sites/A")
    assert "Sites/A/xpos:z" in str(excinfo.value)
    assert "Sites/A/xpos:x" not in str(excinfo.value)


def test_pose_arrays_returns_the_whole_trajectory() -> None:
    pos, quat = _pose_frame().mojo.pose_arrays("Sites/A")
    assert pos.shape == (2, 3)
    assert quat.shape == (2, 4)
    assert np.allclose(pos, [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    assert np.allclose(quat, [[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]])


def test_pose_arrays_raises_naming_the_missing_columns() -> None:
    with pytest.raises(ValueError, match="Sites/B/xpos:x"):
        _pose_frame().mojo.pose_arrays("Sites/B")


def test_pose_at_matches_pose_arrays() -> None:
    df = _pose_frame()
    pos, quat = df.mojo.pose_arrays("Sites/A")
    for i in range(df.height):
        pose = df.mojo.pose_at(i, "Sites/A")
        assert np.allclose(pose.pos, pos[i])
        assert np.allclose(pose.quat, quat[i])


# --- Discovery & Manifest Tests ---


def test_discovery_properties(sample_data: MojoDataFrame) -> None:
    """Verifies internal identification of triplets and quaternions."""
    # Bases
    assert "Bodies/racket/xpos" in sample_data.mojo.rotatable_bases
    assert "Bodies/racket/xiquat" in sample_data.mojo.quaternion_bases

    # Ensure scalars are excluded from rotatable_bases
    assert "Bodies/racket/nutation_deg" not in sample_data.mojo.rotatable_bases

    # Expanded columns
    assert "Bodies/racket/xpos:x" in sample_data.mojo.rotatable_columns
    assert "Bodies/racket/xiquat:w" in sample_data.mojo.quaternion_columns


def test_get_manifest(sample_data: MojoDataFrame) -> None:
    """Ensures the manifest dictionary matches frontend expectations."""
    manifest = sample_data.mojo.get_manifest()
    assert manifest["all"] == sample_data.columns
    assert "Bodies/racket/xpos" in manifest["rotatable_vectors"]
    assert "Bodies/racket/xiquat" in manifest["available_quats"]


def test_get_manifest_carries_the_enumeration_map(
    sample_data: MojoDataFrame,
) -> None:
    emap = {"IDLE": 0, "RUN": 1}
    manifest = sample_data.mojo.get_manifest(
        column_metadata={"Joints/hinge_1/qpos": ColumnMetadata(enumeration_map=emap)}
    )
    assert manifest["column_metadata"]["Joints/hinge_1/qpos"].enumeration_map == emap


# --- Enum Conversion Tests ---

_MODE_MAP = {"IDLE": 0, "RUN": 1, "FAULT": 7, "UNKNOWN": -1}


@pytest.fixture
def enum_data() -> MojoDataFrame:
    """A float-coded state column (as telemetry stores it) beside a plain numeric one."""
    return MojoDataFrame.from_dict(
        {
            TIME_COLUMN_NAME: [0.0, 1.0, 2.0, 3.0, 4.0, 5.0],
            "Custom/mode": [0.0, 1.0, 7.0, -1.0, float("nan"), 3.0],
            "Custom/speed": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        }
    )


@pytest.fixture
def enum_meta() -> dict[str, ColumnMetadata]:
    return {
        "Custom/mode": ColumnMetadata(enumeration_map=_MODE_MAP),
        "Custom/speed": ColumnMetadata(unit="meter / second"),
    }


def test_convert_enums_swaps_codes_for_labels(
    enum_data: MojoDataFrame, enum_meta: dict[str, ColumnMetadata]
) -> None:
    out = enum_data.mojo.convert_enums(column_metadata=enum_meta)
    # a NaN and a code the map does not name (3) both become null
    assert out["Custom/mode"].to_list() == [
        "IDLE",
        "RUN",
        "FAULT",
        "UNKNOWN",
        None,
        None,
    ]
    # other columns are untouched
    assert out["Custom/speed"].to_list() == enum_data["Custom/speed"].to_list()
    assert out[TIME_COLUMN_NAME].to_list() == enum_data[TIME_COLUMN_NAME].to_list()


def test_convert_enums_orders_the_categories_by_code(
    enum_data: MojoDataFrame, enum_meta: dict[str, ColumnMetadata]
) -> None:
    """Sorting an enum column follows the codes, not the alphabet."""
    dtype = enum_data.mojo.convert_enums(column_metadata=enum_meta)["Custom/mode"].dtype
    assert dtype == pl.Enum(["UNKNOWN", "IDLE", "RUN", "FAULT"])


def test_convert_enums_reads_the_map_from_the_parquet_footer(
    tmp_path: Path, enum_data: MojoDataFrame
) -> None:
    import json

    path = tmp_path / "enum.parquet"
    enum_data.write_parquet(
        path,
        metadata={
            "column_metadata": json.dumps(
                {"Custom/mode": {"enumeration_map": _MODE_MAP}}
            )
        },
    )
    out = MojoDataFrame.read_parquet(path).mojo.convert_enums(path=path)
    assert out["Custom/mode"].dtype == pl.Enum(["UNKNOWN", "IDLE", "RUN", "FAULT"])


def test_convert_enums_only_the_named_columns(
    enum_data: MojoDataFrame, enum_meta: dict[str, ColumnMetadata]
) -> None:
    meta = {**enum_meta, "Custom/other": ColumnMetadata(enumeration_map={"A": 0})}
    frame = enum_data.with_columns(pl.col("Custom/speed").alias("Custom/other"))
    out = frame.mojo.convert_enums(["Custom/mode"], column_metadata=meta)
    assert out["Custom/mode"].dtype == pl.Enum(["UNKNOWN", "IDLE", "RUN", "FAULT"])
    assert out["Custom/other"].dtype == pl.Float64


def test_convert_enums_treats_fractional_codes_as_unmapped() -> None:
    """A 1.5 must not silently truncate onto the label for 1."""
    df = MojoDataFrame.from_dict({"Custom/mode": [0.0, 1.5, 1.0]})
    out = df.mojo.convert_enums(
        column_metadata={
            "Custom/mode": ColumnMetadata(enumeration_map={"A": 0, "B": 1})
        }
    )
    assert out["Custom/mode"].to_list() == ["A", None, "B"]


def test_convert_enums_converts_integer_columns() -> None:
    df = MojoDataFrame.from_dict({"Custom/mode": [0, 1, 1]})
    out = df.mojo.convert_enums(
        column_metadata={
            "Custom/mode": ColumnMetadata(enumeration_map={"A": 0, "B": 1})
        }
    )
    assert out["Custom/mode"].to_list() == ["A", "B", "B"]


def test_convert_enums_strict_names_the_unmapped_codes(
    enum_data: MojoDataFrame, enum_meta: dict[str, ColumnMetadata]
) -> None:
    with pytest.raises(ValueError, match=r"'Custom/mode' holds codes \[3\]"):
        enum_data.mojo.convert_enums(column_metadata=enum_meta, strict=True)


def test_convert_enums_strict_passes_when_every_code_is_named() -> None:
    df = MojoDataFrame.from_dict({"Custom/mode": [0.0, 1.0, float("nan")]})
    out = df.mojo.convert_enums(
        column_metadata={
            "Custom/mode": ColumnMetadata(enumeration_map={"A": 0, "B": 1})
        },
        strict=True,
    )
    assert out["Custom/mode"].to_list() == ["A", "B", None]


def test_convert_enums_without_any_metadata_source_raises(
    enum_data: MojoDataFrame,
) -> None:
    with pytest.raises(ValueError, match="pass `path` or `column_metadata`"):
        enum_data.mojo.convert_enums()


def test_convert_enums_without_maps_leaves_the_frame_alone(
    enum_data: MojoDataFrame,
) -> None:
    out = enum_data.mojo.convert_enums(column_metadata={})
    assert out.equals(enum_data)


@pytest.mark.parametrize(
    ("column", "message"),
    [
        ("Custom/speed", "has no enumeration_map"),
        ("Custom/missing", "not found"),
    ],
)
def test_convert_enums_rejects_a_named_column_it_cannot_convert(
    enum_data: MojoDataFrame,
    enum_meta: dict[str, ColumnMetadata],
    column: str,
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        enum_data.mojo.convert_enums([column], column_metadata=enum_meta)


def test_convert_enums_rejects_a_column_that_is_already_converted(
    enum_data: MojoDataFrame, enum_meta: dict[str, ColumnMetadata]
) -> None:
    once = enum_data.mojo.convert_enums(column_metadata=enum_meta)
    with pytest.raises(ValueError, match="not numeric codes"):
        once.mojo.convert_enums(["Custom/mode"], column_metadata=enum_meta)


# --- Physics Transformation Tests ---


def test_change_frame_raises_when_untagged() -> None:
    """change_frame refuses to guess: any rotatable/quaternion column without a transform_type tag raises, rather than silently applying the wrong transform."""
    df = MojoDataFrame.from_dict(
        {
            "Bodies/frame/xpos:x": [1.0],
            "Bodies/frame/xpos:y": [0.0],
            "Bodies/frame/xpos:z": [0.0],
            "Bodies/frame/quat:x": [0.0],
            "Bodies/frame/quat:y": [0.0],
            "Bodies/frame/quat:z": [0.0],
            "Bodies/frame/quat:w": [1.0],
            "Bodies/target/xpos:x": [1.0],
            "Bodies/target/xpos:y": [0.0],
            "Bodies/target/xpos:z": [0.0],
        }
    )
    meta = {
        "Bodies/frame/xpos:x": ColumnMetadata(transform_type=TransformType.POINT),
        "Bodies/frame/quat:w": ColumnMetadata(transform_type=TransformType.QUATERNION),
        # "Bodies/target/xpos" is deliberately left untagged
    }
    with pytest.raises(ValueError, match="transform_type"):
        df.mojo.change_frame(
            "Bodies/frame/quat", "Bodies/frame/xpos", column_metadata=meta
        )


def test_change_frame_leaves_scalar_tagged_groups_untouched() -> None:
    """A group named `:x/:y/:z` (or `:w/:x/:y/:z`) that is not a vector can be tagged `scalar`: change_frame skips it instead of raising or rotating it, while still transforming the tagged point."""
    half = float(np.sqrt(0.5))
    df = MojoDataFrame.from_dict(
        {
            # a frame rotated 90 degrees about z, at the origin
            "Bodies/frame/xpos:x": [0.0],
            "Bodies/frame/xpos:y": [0.0],
            "Bodies/frame/xpos:z": [0.0],
            "Bodies/frame/quat:w": [half],
            "Bodies/frame/quat:x": [0.0],
            "Bodies/frame/quat:y": [0.0],
            "Bodies/frame/quat:z": [half],
            "Bodies/target/xpos:x": [1.0],
            "Bodies/target/xpos:y": [0.0],
            "Bodies/target/xpos:z": [0.0],
            # independent scalars that only happen to be named x/y/z
            "Custom/euler:x": [0.1],
            "Custom/euler:y": [0.2],
            "Custom/euler:z": [0.3],
            # four independent scalars named like a quaternion
            "Custom/gains:w": [1.0],
            "Custom/gains:x": [2.0],
            "Custom/gains:y": [3.0],
            "Custom/gains:z": [4.0],
        }
    )
    meta = {
        "Bodies/frame/xpos:x": ColumnMetadata(transform_type=TransformType.POINT),
        "Bodies/frame/quat:w": ColumnMetadata(transform_type=TransformType.QUATERNION),
        "Bodies/target/xpos:x": ColumnMetadata(transform_type=TransformType.POINT),
        "Custom/euler:x": TransformType.SCALAR.metadata,
        "Custom/gains:w": TransformType.SCALAR.metadata,
    }
    out = df.mojo.change_frame(
        "Bodies/frame/quat", "Bodies/frame/xpos", column_metadata=meta
    )

    # the target point was rotated by the inverse of the frame (+90 deg about z)
    assert out["Bodies/target/xpos:x"][0] == pytest.approx(0.0, abs=1e-12)
    assert out["Bodies/target/xpos:y"][0] == pytest.approx(-1.0)
    for col in ("Custom/euler:x", "Custom/euler:y", "Custom/euler:z"):
        assert out[col][0] == df[col][0]
    for col in ("Custom/gains:w", "Custom/gains:x", "Custom/gains:y", "Custom/gains:z"):
        assert out[col][0] == df[col][0]


def test_manifest_leaves_scalar_tagged_groups_out_of_rotation() -> None:
    """The Dojo rotates whatever the manifest lists, so a group tagged `scalar` must not be listed; an untagged group still is."""
    df = MojoDataFrame.from_dict(
        {
            "Bodies/a/xpos:x": [1.0],
            "Bodies/a/xpos:y": [1.0],
            "Bodies/a/xpos:z": [1.0],
            "Custom/euler:x": [0.1],
            "Custom/euler:y": [0.2],
            "Custom/euler:z": [0.3],
            "Custom/gains:w": [1.0],
            "Custom/gains:x": [2.0],
            "Custom/gains:y": [3.0],
            "Custom/gains:z": [4.0],
            "Bodies/a/quat:w": [1.0],
            "Bodies/a/quat:x": [0.0],
            "Bodies/a/quat:y": [0.0],
            "Bodies/a/quat:z": [0.0],
        }
    )
    without_metadata = df.mojo.get_manifest()
    assert "Custom/euler" in without_metadata["rotatable_vectors"]
    assert "Custom/gains" in without_metadata["available_quats"]

    meta = {
        "Custom/euler:x": TransformType.SCALAR.metadata,
        "Custom/gains:w": TransformType.SCALAR.metadata,
        "Bodies/a/xpos:x": TransformType.POINT.metadata,
    }
    manifest = df.mojo.get_manifest(column_metadata=meta)
    assert manifest["rotatable_vectors"] == ["Bodies/a/xpos"]
    assert manifest["available_quats"] == ["Bodies/a/quat"]


def test_change_frame_relative_pose_matches_closed_form_values() -> None:
    """Two frames with closed-form poses: A is +90 degrees about z at (1, 2, 3) and B is +90 degrees about x at (4, 5, 6), so A relative to B is p = (-3, -3, 3) and q = (0.5, -0.5, 0.5, 0.5) in (w, x, y, z)."""
    half = float(np.sqrt(0.5))
    df = MojoDataFrame.from_dict(
        {
            "Sites/A/xpos:x": [1.0],
            "Sites/A/xpos:y": [2.0],
            "Sites/A/xpos:z": [3.0],
            "Sites/A/quat:w": [half],
            "Sites/A/quat:x": [0.0],
            "Sites/A/quat:y": [0.0],
            "Sites/A/quat:z": [half],
            "Sites/B/xpos:x": [4.0],
            "Sites/B/xpos:y": [5.0],
            "Sites/B/xpos:z": [6.0],
            "Sites/B/quat:w": [half],
            "Sites/B/quat:x": [half],
            "Sites/B/quat:y": [0.0],
            "Sites/B/quat:z": [0.0],
        }
    )
    meta = {
        f"Sites/{name}/{col}": tag.metadata
        for name in "AB"
        for col, tag in (
            ("xpos:x", TransformType.POINT),
            ("quat:w", TransformType.QUATERNION),
        )
    }
    out = df.mojo.change_frame("Sites/B/quat", "Sites/B/xpos", column_metadata=meta)

    p_rel = [out[f"Sites/A/xpos:{a}"][0] for a in "xyz"]
    q_rel = [out[f"Sites/A/quat:{a}"][0] for a in "wxyz"]
    assert np.allclose(p_rel, [-3.0, -3.0, 3.0], atol=1e-12)
    # a quaternion and its negation are the same rotation
    assert np.allclose(q_rel, [0.5, -0.5, 0.5, 0.5], atol=1e-12) or np.allclose(
        q_rel, [-0.5, 0.5, -0.5, -0.5], atol=1e-12
    )


def test_change_frame_translates_rotates_and_composes() -> None:
    """End-to-end: change_frame re-expresses a point, a free vector, and a quaternion relative to a target frame, matching an independently computed scipy reference."""
    from scipy.spatial.transform import Rotation

    p_a = np.array([1.0, 2.0, 3.0])
    p_b = np.array([4.0, 5.0, 6.0])
    q_b = Rotation.from_euler("x", 90, degrees=True).as_quat()  # [x, y, z, w]
    q_a = Rotation.from_euler("z", 30, degrees=True).as_quat()
    v = np.array([1.0, 0.5, -0.25])  # a free vector, e.g. a velocity

    df = MojoDataFrame.from_dict(
        {
            "Bodies/A/xpos:x": [p_a[0]],
            "Bodies/A/xpos:y": [p_a[1]],
            "Bodies/A/xpos:z": [p_a[2]],
            "Bodies/A/quat:x": [q_a[0]],
            "Bodies/A/quat:y": [q_a[1]],
            "Bodies/A/quat:z": [q_a[2]],
            "Bodies/A/quat:w": [q_a[3]],
            "Bodies/A/xvelp:x": [v[0]],
            "Bodies/A/xvelp:y": [v[1]],
            "Bodies/A/xvelp:z": [v[2]],
            "Bodies/B/xpos:x": [p_b[0]],
            "Bodies/B/xpos:y": [p_b[1]],
            "Bodies/B/xpos:z": [p_b[2]],
            "Bodies/B/quat:x": [q_b[0]],
            "Bodies/B/quat:y": [q_b[1]],
            "Bodies/B/quat:z": [q_b[2]],
            "Bodies/B/quat:w": [q_b[3]],
        }
    )
    meta = {
        "Bodies/A/xpos:x": ColumnMetadata(transform_type=TransformType.POINT),
        "Bodies/A/quat:w": ColumnMetadata(transform_type=TransformType.QUATERNION),
        "Bodies/A/xvelp:x": ColumnMetadata(transform_type=TransformType.VECTOR),
        "Bodies/B/xpos:x": ColumnMetadata(transform_type=TransformType.POINT),
        "Bodies/B/quat:w": ColumnMetadata(transform_type=TransformType.QUATERNION),
    }

    result = df.mojo.change_frame(
        "Bodies/B/quat", "Bodies/B/xpos", column_metadata=meta
    )

    rb = Rotation.from_quat(q_b)
    expected_p = rb.inv().apply(p_a - p_b)
    expected_v = rb.inv().apply(v)
    expected_q_rot = rb.inv() * Rotation.from_quat(q_a)

    actual_p = result.select(
        ["Bodies/A/xpos:x", "Bodies/A/xpos:y", "Bodies/A/xpos:z"]
    ).to_numpy()[0]
    actual_v = result.select(
        ["Bodies/A/xvelp:x", "Bodies/A/xvelp:y", "Bodies/A/xvelp:z"]
    ).to_numpy()[0]
    # writable: polars can return a read-only zero-copy view, which older scipy rejects
    actual_q = result.select(
        ["Bodies/A/quat:x", "Bodies/A/quat:y", "Bodies/A/quat:z", "Bodies/A/quat:w"]
    ).to_numpy(writable=True)

    assert np.allclose(actual_p, expected_p, atol=1e-10)
    assert np.allclose(actual_v, expected_v, atol=1e-10)
    assert np.allclose(
        Rotation.from_quat(actual_q).as_matrix()[0],
        expected_q_rot.as_matrix(),
        atol=1e-10,
    )

    # B re-expressed in its own frame collapses to the origin, facing its own local axes
    b_p = result.select(
        ["Bodies/B/xpos:x", "Bodies/B/xpos:y", "Bodies/B/xpos:z"]
    ).to_numpy()[0]
    b_q = result.select(
        ["Bodies/B/quat:x", "Bodies/B/quat:y", "Bodies/B/quat:z", "Bodies/B/quat:w"]
    ).to_numpy()[0]
    assert np.allclose(b_p, [0.0, 0.0, 0.0], atol=1e-10)
    assert np.allclose(np.abs(b_q), [0.0, 0.0, 0.0, 1.0], atol=1e-10)


def _two_pose_frame() -> tuple[MojoDataFrame, dict[str, ColumnMetadata]]:
    """Two named poses (A, B) plus a velocity on A, and matching transform_type metadata."""
    from scipy.spatial.transform import Rotation

    p_a = [1.0, 2.0, 3.0]
    p_b = [4.0, 5.0, 6.0]
    q_a = Rotation.from_euler("z", 30, degrees=True).as_quat()
    q_b = Rotation.from_euler("x", 90, degrees=True).as_quat()
    df = MojoDataFrame.from_dict(
        {
            "Bodies/A/xpos:x": [p_a[0]],
            "Bodies/A/xpos:y": [p_a[1]],
            "Bodies/A/xpos:z": [p_a[2]],
            "Bodies/A/xpos:m": [float(np.linalg.norm(p_a))],
            "Bodies/A/quat:x": [q_a[0]],
            "Bodies/A/quat:y": [q_a[1]],
            "Bodies/A/quat:z": [q_a[2]],
            "Bodies/A/quat:w": [q_a[3]],
            "Bodies/A/xvelp:x": [1.0],
            "Bodies/A/xvelp:y": [0.5],
            "Bodies/A/xvelp:z": [-0.25],
            "Bodies/B/xpos:x": [p_b[0]],
            "Bodies/B/xpos:y": [p_b[1]],
            "Bodies/B/xpos:z": [p_b[2]],
            "Bodies/B/quat:x": [q_b[0]],
            "Bodies/B/quat:y": [q_b[1]],
            "Bodies/B/quat:z": [q_b[2]],
            "Bodies/B/quat:w": [q_b[3]],
        }
    )
    meta = {
        "Bodies/A/xpos:x": ColumnMetadata(transform_type=TransformType.POINT),
        "Bodies/A/quat:w": ColumnMetadata(transform_type=TransformType.QUATERNION),
        "Bodies/A/xvelp:x": ColumnMetadata(transform_type=TransformType.VECTOR),
        "Bodies/B/xpos:x": ColumnMetadata(transform_type=TransformType.POINT),
        "Bodies/B/quat:w": ColumnMetadata(transform_type=TransformType.QUATERNION),
    }
    return df, meta


def test_change_frame_round_trips_with_invert_false() -> None:
    """Re-expressing world -> B's frame -> world recovers the original columns. The frame's own columns are restored between the two calls, since B is itself transformed by the first call."""
    df, meta = _two_pose_frame()
    b_cols = [c for c in df.columns if c.startswith("Bodies/B/")]

    local = df.mojo.change_frame("Bodies/B/quat", "Bodies/B/xpos", column_metadata=meta)
    local = local.with_columns([df[c] for c in b_cols])
    restored = local.mojo.change_frame(
        "Bodies/B/quat", "Bodies/B/xpos", column_metadata=meta, invert=False
    )

    for col in [
        "Bodies/A/xpos:x",
        "Bodies/A/xpos:y",
        "Bodies/A/xpos:z",
        "Bodies/A/xvelp:x",
        "Bodies/A/xvelp:y",
        "Bodies/A/xvelp:z",
    ]:
        assert np.allclose(restored[col].to_numpy(), df[col].to_numpy(), atol=1e-10)


def test_change_frame_recomputes_point_magnitude() -> None:
    """A point's :m sibling is recomputed from the transformed x/y/z rather than left as the stale world-frame norm."""
    df, meta = _two_pose_frame()
    result = df.mojo.change_frame(
        "Bodies/B/quat", "Bodies/B/xpos", column_metadata=meta
    )

    xyz = result.select(
        ["Bodies/A/xpos:x", "Bodies/A/xpos:y", "Bodies/A/xpos:z"]
    ).to_numpy()
    assert np.allclose(
        result["Bodies/A/xpos:m"].to_numpy(), np.linalg.norm(xyz, axis=1)
    )
    assert not np.isclose(result["Bodies/A/xpos:m"][0], df["Bodies/A/xpos:m"][0])


def test_change_frame_reads_metadata_from_parquet_path(tmp_path: Path) -> None:
    """change_frame(path=...) reads transform_type tags from the parquet footer, matching an explicit column_metadata call."""
    import json

    df, meta = _two_pose_frame()
    path = tmp_path / "tel.parquet"
    df.write_parquet(
        path,
        metadata={
            "column_metadata": json.dumps(
                {k: v.model_dump(mode="json") for k, v in meta.items()}
            )
        },
    )

    from_path = df.mojo.change_frame("Bodies/B/quat", "Bodies/B/xpos", path=path)
    from_meta = df.mojo.change_frame(
        "Bodies/B/quat", "Bodies/B/xpos", column_metadata=meta
    )

    assert from_path.equals(from_meta)


def test_change_frame_raises_when_quaternion_mistagged() -> None:
    """A quaternion base tagged as something other than 'quaternion' raises instead of being composed."""
    df, meta = _two_pose_frame()
    meta["Bodies/A/quat:w"] = ColumnMetadata(transform_type=TransformType.VECTOR)
    with pytest.raises(ValueError, match="quaternion"):
        df.mojo.change_frame("Bodies/B/quat", "Bodies/B/xpos", column_metadata=meta)


def test_change_frame_raises_for_unknown_quat_or_origin_base() -> None:
    df, meta = _two_pose_frame()
    with pytest.raises(ValueError, match="quaternion base"):
        df.mojo.change_frame("Bodies/nope/quat", "Bodies/B/xpos", column_metadata=meta)
    with pytest.raises(ValueError, match="origin base"):
        df.mojo.change_frame("Bodies/B/quat", "Bodies/nope/xpos", column_metadata=meta)


# --- Filter Logic Tests ---


def test_with_filters_omit_time(sample_data: MojoDataFrame) -> None:
    """Ensures filters skip the time column by default using real ScaleFilter."""
    # Factor 10, Offset 0 (Linear transform)
    filter_stack: list[AnyFilter] = [ScaleFilter(factor=10.0, offset=0.0)]

    filtered = sample_data.mojo.with_filters(filter_stack, omit_time=True)

    # Time should be untouched (0.1 remains 0.1)
    assert filtered[TIME_COLUMN_NAME][1] == 0.1
    # Data should be scaled (1.0 * 10 = 10.0)
    assert filtered["Bodies/racket/xpos:x"][0] == 10.0


def test_with_filter_map(sample_data: MojoDataFrame) -> None:
    """Tests applying specific real filters to specific columns."""
    filter_map: dict[str, list[AnyFilter]] = {
        "Joints/hinge_1/qpos": [ScaleFilter(factor=1.0, offset=1.0)],
        "Bodies/racket/nutation_deg": [
            ScaleFilter(factor=1.0, offset=1.0),
            ScaleFilter(factor=1.0, offset=1.0),
        ],
    }

    mapped = sample_data.mojo.with_filter_map(filter_map)

    # Base 0.5 + 1.0 = 1.5
    assert mapped["Joints/hinge_1/qpos"][0] == 1.5
    # Base 10.0 + 1.0 + 1.0 = 12.0
    assert mapped["Bodies/racket/nutation_deg"][0] == 12.0
    # Unmapped columns should be identical
    assert mapped["Bodies/racket/xpos:x"][0] == 1.0


def _frame_with_a_quarter_turn() -> MojoDataFrame:
    """A body that has turned a quarter turn about z, and a velocity and a position in the world frame."""
    quarter = float(np.sin(np.pi / 4))
    return MojoDataFrame.from_dict(
        {
            TIME_COLUMN_NAME: [0.0, 1.0],
            "B/quat:x": [0.0, 0.0],
            "B/quat:y": [0.0, 0.0],
            "B/quat:z": [quarter, quarter],
            "B/quat:w": [quarter, quarter],
            "B/xpos:x": [5.0, 5.0],
            "B/xpos:y": [2.0, 2.0],
            "B/xpos:z": [0.0, 0.0],
            "V/vel:x": [1.0, 1.0],
            "V/vel:y": [0.0, 0.0],
            "V/vel:z": [0.0, 0.0],
            "V/pos:x": [6.0, 6.0],
            "V/pos:y": [2.0, 2.0],
            "V/pos:z": [0.0, 0.0],
        }
    )


_FRAME = RotationFilter(quat_col="B/quat", origin_col="B/xpos", invert=True)
_VECTOR_COLUMNS = ["V/vel:x", "V/vel:y", "V/vel:z"]
_POINT_COLUMNS = ["V/pos:x", "V/pos:y", "V/pos:z"]
_FRAME_META = {
    **{c: ColumnMetadata(transform_type=TransformType.VECTOR) for c in _VECTOR_COLUMNS},
    **{c: ColumnMetadata(transform_type=TransformType.POINT) for c in _POINT_COLUMNS},
}


def test_with_filter_map_rotates_a_vector_into_a_frame() -> None:
    """A rotation reads its siblings and the frame's quaternion from the frame as it was, so every component is rotated by the same turn."""
    df = _frame_with_a_quarter_turn()

    rotated = df.mojo.with_filter_map(
        {c: [_FRAME] for c in _VECTOR_COLUMNS}, column_metadata=_FRAME_META
    )

    # the world's +x is the body's -y after a quarter turn about z
    assert rotated.select(_VECTOR_COLUMNS).row(0) == pytest.approx((0.0, -1.0, 0.0))


def test_with_filter_map_moves_a_position_to_the_frame_origin_too() -> None:
    df = _frame_with_a_quarter_turn()

    moved = df.mojo.with_filter_map(
        {c: [_FRAME] for c in _POINT_COLUMNS}, column_metadata=_FRAME_META
    )

    # (6, 2) is (1, 0) from the origin (5, 2), which is (0, -1) in the body's frame
    assert moved.select(_POINT_COLUMNS).row(0) == pytest.approx((0.0, -1.0, 0.0))


def test_with_filter_map_only_rotates_a_column_with_no_tag() -> None:
    """Without tags every column is a free vector, so a position keeps its place relative to the world's origin."""
    df = _frame_with_a_quarter_turn()

    rotated = df.mojo.with_filter_map({c: [_FRAME] for c in _POINT_COLUMNS})

    # (6, 2, 0) turned by the same quarter turn
    assert rotated.select(_POINT_COLUMNS).row(0) == pytest.approx((2.0, -6.0, 0.0))


def test_with_filter_map_applies_a_step_after_a_rotation_to_its_result() -> None:
    df = _frame_with_a_quarter_turn()
    stack: list[AnyFilter] = [_FRAME, ScaleFilter(factor=2.0, offset=0.0)]

    rotated = df.mojo.with_filter_map(
        {c: stack for c in _VECTOR_COLUMNS}, column_metadata=_FRAME_META
    )

    assert rotated.select(_VECTOR_COLUMNS).row(0) == pytest.approx((0.0, -2.0, 0.0))


def test_with_filter_map_skips_a_filter_that_is_switched_off() -> None:
    df = _frame_with_a_quarter_turn()
    off = ScaleFilter(factor=100.0, offset=0.0, enabled=False)

    kept = df.mojo.with_filter_map({"V/vel:x": [off]})

    assert kept["V/vel:x"].to_list() == [1.0, 1.0]


def test_with_filters_passes_the_metadata_on() -> None:
    df = _frame_with_a_quarter_turn()

    rotated = df.mojo.with_filters(
        [_FRAME], columns=_POINT_COLUMNS, column_metadata=_FRAME_META
    )

    assert rotated.select(_POINT_COLUMNS).row(0) == pytest.approx((0.0, -1.0, 0.0))


def _unit_frame() -> MojoDataFrame:
    """Two angles, one in degrees and one in radians, and a length in inches."""
    return MojoDataFrame.from_dict(
        {
            TIME_COLUMN_NAME: [0.0, 1.0],
            "Custom/angle:deg": [90.0, 45.0],
            "Custom/angle:rad": [1.0, 0.5],
            "Custom/reach": [1.0, 2.0],
        }
    )


_UNIT_META = {
    "Custom/angle:deg": ColumnMetadata(unit="degree", quantity="angle"),
    "Custom/angle:rad": ColumnMetadata(unit="radian", quantity="angle"),
    "Custom/reach": ColumnMetadata(unit="inch"),
}


@pytest.mark.parametrize(
    "target", [UnitSystem.si(), UnitSystem.cgs()], ids=["si", "cgs"]
)
def test_with_unit_system_leaves_an_angle_in_the_unit_it_was_recorded_in(
    target: UnitSystem,
) -> None:
    """A unit system has no unit for an angle, and Pint counts an angle as dimensionless, which once turned degrees into radians while the column still said degrees."""
    out = _unit_frame().mojo.with_unit_system(target, column_metadata=_UNIT_META)

    assert out["Custom/angle:deg"].to_list() == [90.0, 45.0]
    assert out["Custom/angle:rad"].to_list() == [1.0, 0.5]


def test_with_unit_system_still_converts_a_unit_with_a_dimension() -> None:
    out = _unit_frame().mojo.with_unit_system(
        UnitSystem.si(), column_metadata=_UNIT_META
    )

    assert out["Custom/reach"].to_list() == pytest.approx([0.0254, 0.0508])


def test_unit_conversion_names_the_units_with_unit_system_converts_between() -> None:
    si = UnitSystem.si()

    assert unit_conversion(ColumnMetadata(unit="inch"), si) == ("inch", "meter")
    # a dimension alone is converted only when its source system is known
    length = ColumnMetadata(dimension="[length]")
    assert unit_conversion(length, si) is None
    assert unit_conversion(length, si, assume_source=UnitSystem.cgs()) == (
        "centimeter",
        "meter",
    )
    assert unit_conversion(ColumnMetadata(unit="degree"), si) is None
    assert unit_conversion(None, si) is None
