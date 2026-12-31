# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
from collections.abc import Generator
from pathlib import Path

import mujoco
import numpy as np
import polars as pl
import pytest

from mujoco_mojo.mj_state import MjState
from mujoco_mojo.runtime.signal_manager import SignalManager
from mujoco_mojo.typing import ProximityType
from mujoco_mojo.utils.column import Column
from mujoco_mojo.utils.dataframe import MojoDataFrame
from mujoco_mojo.utils.defaults import TIME_COLUMN_NAME
from mujoco_mojo.utils.signal_metadata import ColumnMetadata, TransformType


class _FixedCapacitySignalManager(SignalManager):
    """A SignalManager whose flush capacity (in rows) is pinned rather than re-derived from `target_buffer_bytes` as columns are registered, so unit tests can assert exact flush points regardless of column count."""

    def _recompute_capacity(self) -> None:
        pass


@pytest.fixture
def sm(tmp_path: Path) -> Generator[SignalManager, None, None]:
    """Provides a SignalManager pointing to a temporary directory, with a small fixed flush capacity for deterministic tests."""
    db_file = tmp_path / "test_telemetry.parquet"
    manager = _FixedCapacitySignalManager(export_path=db_file)
    manager._capacity = 5
    yield manager
    # Ensure connection is closed so the file isn't locked
    try:
        manager.close()
    except Exception:
        pass


def test_hierarchical_key_generation(sm: SignalManager) -> None:
    """Verify the 'Category/Subgroup:Attribute' naming logic."""
    # Test full path
    sm.post(1.0, Column(category="Bodies", subgroups=("Hand",), attr="xpos_x"))
    assert "Bodies/Hand:xpos_x" in sm._key_to_idx

    # Test simple path (no attr)
    sm.post(2.0, Column(category="Sensors", subgroups=("IMU",)))
    assert "Sensors/IMU" in sm._key_to_idx

    # Test another signal
    sm.post(3.0, Column(category="Joints", subgroups=("Elbow",), attr="qpos"))
    assert "Joints/Elbow:qpos" in sm._key_to_idx


def test_batching_and_persistence(sm: SignalManager) -> None:
    """Verify data is only committed to output after reaching the flush capacity."""
    # We need a mock MjModel/Data for the record call
    m: mujoco.MjModel = mujoco.MjModel.from_xml_string("<mujoco/>")
    d: mujoco.MjData = mujoco.MjData(m)

    # Post 4 steps (fixture's flush capacity is 5)
    for i in range(4):
        sm.post(float(i), Column(category="Custom", subgroups=("Signal",)))
        sm.record(MjState(m, d))

    # Buffer row index should have 4 rows (capacity is 5, so no flush yet)
    assert sm._buffer_row_idx == 4

    # 5th step triggers flush
    sm.post(4.0, Column(category="Custom", subgroups=("Signal",)))
    sm.record(MjState(m, d))

    assert sm._buffer_row_idx == 0  # Buffer cleared after flush

    # export_path is only written once parts are merged on close()
    sm.close()
    df: pl.DataFrame = pl.read_parquet(sm.export_path)
    assert df.height == 5
    assert TIME_COLUMN_NAME in df.columns


def test_record_decimation(sm: SignalManager) -> None:
    """Verify that decimation correctly skips steps."""
    m: mujoco.MjModel = mujoco.MjModel.from_xml_string("<mujoco/>")
    d: mujoco.MjData = mujoco.MjData(m)

    sm.record_decimation = 3  # Record every 3rd step

    # Step 0: Records (step_count starts at -1, becomes 0)
    sm.record(MjState(m, d))
    assert sm._buffer_row_idx == 1

    # Step 1 & 2: Skip
    sm.record(MjState(m, d))
    sm.record(MjState(m, d))
    assert sm._buffer_row_idx == 1

    # Step 3: Records
    sm.record(MjState(m, d))
    assert sm._buffer_row_idx == 2


def test_samples_next_says_which_calls_to_record_take_a_sample(
    sm: SignalManager,
) -> None:
    """`samples_next` is true before exactly the calls that `record` samples on, and asking does not change that."""
    m: mujoco.MjModel = mujoco.MjModel.from_xml_string("<mujoco/>")
    d: mujoco.MjData = mujoco.MjData(m)
    sm.record_decimation = 3

    for call in range(7):
        asked = sm.samples_next
        assert sm.samples_next == asked
        rows_before = sm._buffer_row_idx
        sm.record(MjState(m, d))
        assert asked == (sm._buffer_row_idx == rows_before + 1)
        assert asked == (call % 3 == 0)


def test_sample_task_execution(sm: SignalManager) -> None:
    """Verify that scheduled sample tasks fire during record()."""
    m: mujoco.MjModel = mujoco.MjModel.from_xml_string("<mujoco/>")
    d: mujoco.MjData = mujoco.MjData(m)

    was_called: bool = False

    def mock_sample(state: MjState) -> None:
        nonlocal was_called
        sm.post(99.0, Column(category="Custom", subgroups=("Sampled",)))
        was_called = True

    sm.register_sampler(mock_sample)
    sm.record(MjState(m, d))

    assert was_called
    assert "Custom/Sampled" in sm._key_to_idx


def test_multiple_samplers_execution_order(sm: SignalManager) -> None:
    """Verify that multiple samplers execute in registration order."""
    m: mujoco.MjModel = mujoco.MjModel.from_xml_string("<mujoco/>")
    d: mujoco.MjData = mujoco.MjData(m)

    execution_order: list[int] = []

    def sampler_1(state: MjState) -> None:
        execution_order.append(1)
        sm.post(1.0, Column(category="Sampler", subgroups=("One",)))

    def sampler_2(state: MjState) -> None:
        execution_order.append(2)
        sm.post(2.0, Column(category="Sampler", subgroups=("Two",)))

    def sampler_3(state: MjState) -> None:
        execution_order.append(3)
        sm.post(3.0, Column(category="Sampler", subgroups=("Three",)))

    sm.register_sampler(sampler_1)
    sm.register_sampler(sampler_2)
    sm.register_sampler(sampler_3)
    sm.record(MjState(m, d))

    assert execution_order == [1, 2, 3]
    assert "Sampler/One" in sm._key_to_idx
    assert "Sampler/Two" in sm._key_to_idx
    assert "Sampler/Three" in sm._key_to_idx


def test_buffer_growth_on_signal_overflow(sm: SignalManager) -> None:
    """Verify buffer grows when exceeding initial column count."""
    m: mujoco.MjModel = mujoco.MjModel.from_xml_string("<mujoco/>")
    _d: mujoco.MjData = mujoco.MjData(m)

    initial_buffer_width: int = sm._data_buffer.shape[1]
    assert initial_buffer_width == 100

    # Register 120 unique signals (exceeds initial 100)
    for i in range(120):
        sm.post(float(i), Column(category="Signal", subgroups=(f"S{i}",)))

    # Buffer should have grown
    assert sm._data_buffer.shape[1] > initial_buffer_width
    assert sm._n_cols == 121  # 120 signals + 1 for TIME_COLUMN_NAME


def _posted(sm: SignalManager, column: Column) -> float:
    return float(sm._data_buffer[sm._buffer_row_idx, sm._key_to_idx[str(column)]])


def test_post_many_writes_each_value_to_its_column(sm: SignalManager) -> None:
    """One value goes to each column of the group, in order."""
    columns = tuple(Column(category="Vec", attr=a) for a in "xyz")

    sm.post_many([1.0, 2.0, 3.0], columns)

    assert [_posted(sm, c) for c in columns] == [1.0, 2.0, 3.0]


def test_post_many_matches_post_for_columns_that_are_not_neighbors(
    sm: SignalManager,
) -> None:
    """Columns registered in between leave gaps in the buffer row, and each value still lands in its own column."""
    first = Column(category="Gap", attr="a")
    second = Column(category="Gap", attr="b")
    sm.post(0.0, first)
    sm.post(0.0, Column(category="Gap", attr="between"))
    sm.post(0.0, second)

    sm.post_many(np.array([4.0, 5.0]), (first, second))

    assert _posted(sm, first) == 4.0
    assert _posted(sm, second) == 5.0


def test_post_many_registers_columns_past_the_buffer_width(sm: SignalManager) -> None:
    """A group that makes the buffer grow is still written whole."""
    columns = tuple(Column(category="Wide", attr=f"c{i}") for i in range(130))

    sm.post_many(np.arange(130, dtype=float), columns)

    assert sm._data_buffer.shape[1] > 100
    assert [_posted(sm, c) for c in columns] == list(range(130))


def test_post_many_refuses_a_value_count_that_does_not_match(
    sm: SignalManager,
) -> None:
    """A scalar or a short list is not broadcast over the group."""
    columns = tuple(Column(category="Vec", attr=a) for a in "xyz")

    with pytest.raises(ValueError, match="2 values for 3 columns"):
        sm.post_many([1.0, 2.0], columns)
    with pytest.raises(ValueError, match="1 values for 3 columns"):
        sm.post_many(np.array([1.0]), columns)


def test_post_vector_adds_the_magnitude(sm: SignalManager) -> None:
    """A vector's components are followed by its length."""
    columns = tuple(Column(category="Vec", attr=a) for a in "xyzm")

    sm.post_vector(np.array([3.0, 4.0, 0.0]), columns)

    assert [_posted(sm, c) for c in columns] == [3.0, 4.0, 0.0, 5.0]


def _record(sm: SignalManager) -> None:
    m = mujoco.MjModel.from_xml_string("<mujoco/>")
    sm.record(MjState(m, mujoco.MjData(m)))


def test_a_sample_writes_what_its_samplers_post_in_the_order_they_posted(
    sm: SignalManager,
) -> None:
    """Posting inside a sample, one value, a group, or a vector, gives the same row as writing each value at once."""
    one = Column(category="Mix", attr="one")
    group = tuple(Column(category="Mix", attr=f"g{i}") for i in range(3))
    vector = tuple(Column(category="Mix", attr=a) for a in "xyzm")

    def sampler(state: MjState) -> None:
        sm.post(1.0, one)
        sm.post_many(np.array([2.0, 3.0, 4.0]), group)
        sm.post_vector(np.array([0.0, 3.0, 4.0]), vector)

    sm.register_sampler(sampler)
    _record(sm)

    row = [_posted_at(sm, 0, c) for c in (one, *group, *vector)]
    assert row == [1.0, 2.0, 3.0, 4.0, 0.0, 3.0, 4.0, 5.0]
    assert [sm._key_to_idx[str(c)] for c in (one, *group, *vector)] == list(range(1, 9))


def _posted_at(sm: SignalManager, row: int, column: Column) -> float:
    return float(sm._data_buffer[row, sm._key_to_idx[str(column)]])


def test_a_sample_may_post_different_columns_than_the_last(sm: SignalManager) -> None:
    """A sampler that posts other columns, or the same ones in another order, is written to the right places."""
    a = Column(category="Order", attr="a")
    b = Column(category="Order", attr="b")
    c = Column(category="Order", attr="c")
    plans = iter([(a, b), (b, a), (a, b, c), (c,)])

    def sampler(state: MjState) -> None:
        for column in next(plans):
            sm.post(float(len(str(column))) + ord(column.attr or " "), column)

    sm.register_sampler(sampler)
    for _ in range(4):
        _record(sm)

    for row, posted in enumerate([(a, b), (b, a), (a, b, c), (c,)]):
        for column in posted:
            assert _posted_at(sm, row, column) == float(len(str(column))) + ord(
                column.attr or " "
            )
    assert np.isnan(_posted_at(sm, 3, a))


def test_the_last_value_posted_for_a_column_in_a_sample_wins(sm: SignalManager) -> None:
    """A column posted twice in one sample keeps the later value, as when each post was written at once."""
    column = Column(category="Twice", attr="v")

    def sampler(state: MjState) -> None:
        sm.post(1.0, column)
        sm.post(2.0, column)

    sm.register_sampler(sampler)
    _record(sm)

    assert _posted_at(sm, 0, column) == 2.0


def test_a_failed_sample_leaves_nothing_behind(sm: SignalManager) -> None:
    """A sampler that raises does not leak its values into the next sample or leave posts being set aside."""
    column = Column(category="Fail", attr="v")
    calls = iter([True, False])

    def sampler(state: MjState) -> None:
        sm.post(9.0, column)
        if next(calls):
            msg = "sampler failed"
            raise RuntimeError(msg)

    sm.register_sampler(sampler)
    with pytest.raises(RuntimeError, match="sampler failed"):
        _record(sm)

    assert sm._pending_groups == []
    assert sm._pending_values == []
    assert not sm._collecting

    # the next sample starts clean, and writes only its own value
    _record(sm)
    assert _posted_at(sm, 0, column) == 9.0

    # a post outside a sample is written at once again
    sm.post(1.0, column)
    assert _posted(sm, column) == 1.0


def test_capacity_shrinks_as_more_signals_are_registered(tmp_path: Path) -> None:
    """Verify the flush capacity (row threshold) shrinks as more signal columns are registered, since each row then costs more bytes."""
    db_file = tmp_path / "test_telemetry.parquet"
    manager = SignalManager(export_path=db_file, target_buffer_bytes=8000)
    try:
        initial_capacity = manager._capacity
        assert initial_capacity == 10  # 8000 bytes // (100 guessed cols * 8 bytes)

        for i in range(150):
            manager.post(float(i), Column(category="Signal", subgroups=(f"S{i}",)))

        assert manager._n_cols == 151  # 150 signals + time
        assert manager._capacity < initial_capacity
        assert manager._capacity == 8000 // (manager._n_cols * 8)
    finally:
        manager.close()


def test_signal_value_correctness_in_output(sm: SignalManager) -> None:
    """Verify that signal values are correctly written to output file."""
    m: mujoco.MjModel = mujoco.MjModel.from_xml_string("<mujoco/>")
    d: mujoco.MjData = mujoco.MjData(m)

    test_values: dict[str, float] = {
        "Temperature": 25.5,
        "Pressure": 101.3,
        "Velocity": 42.0,
    }

    for signal_name, value in test_values.items():
        sm.post(value, Column(category="Sensors", subgroups=(signal_name,)))

    sm.record(MjState(m, d))
    sm.flush()
    sm.close()

    df: pl.DataFrame = pl.read_parquet(sm.export_path)

    for signal_name, expected_value in test_values.items():
        signal_key = f"Sensors/{signal_name}"
        assert signal_key in df.columns
        actual_value = df[signal_key][0]
        assert abs(float(actual_value) - expected_value) < 1e-10


def test_cache_hit_performance(sm: SignalManager) -> None:
    """Verify that a repeated column is looked up by hash instead of re-resolving its name."""
    column = Column(category="Category", subgroups=("Sub",), attr="attr")
    sm.post(1.0, column)
    initial_cache_size: int = len(sm._col_idx)

    sm.post(2.0, column)
    sm.post(3.0, column)

    # the lookup table should not have grown
    assert len(sm._col_idx) == initial_cache_size
    # but the column is registered under its name
    assert "Category/Sub:attr" in sm._key_to_idx


def test_equal_columns_share_one_index(sm: SignalManager) -> None:
    """A separately built but equal `Column` writes to the same buffer column, so a caller that builds one per call is slow but correct."""
    sm.post(1.0, Column(category="Signal", subgroups=("A",)))
    n_cols = sm._n_cols
    sm.post(2.0, Column(category="Signal", subgroups=("A",)))

    assert sm._n_cols == n_cols
    assert sm._data_buffer[sm._buffer_row_idx, sm._key_to_idx["Signal/A"]] == 2.0


def test_same_name_different_metadata_keeps_the_first(sm: SignalManager) -> None:
    """Two columns with one name but different metadata share an index, and the first registration's metadata wins."""
    sm.post(
        1.0,
        Column(
            category="Sensors", subgroups=("Foo",), metadata=ColumnMetadata(unit="volt")
        ),
    )
    n_cols = sm._n_cols
    sm.post(
        2.0,
        Column(
            category="Sensors",
            subgroups=("Foo",),
            metadata=ColumnMetadata(unit="ampere"),
        ),
    )

    assert sm._n_cols == n_cols
    assert sm._column_metadata["Sensors/Foo"].model_dump() == {"unit": "volt"}


def test_append_to_existing_file(sm: SignalManager) -> None:
    """Verify each flush writes its own part file, and close() diagonal-concats them into one file."""
    m: mujoco.MjModel = mujoco.MjModel.from_xml_string("<mujoco/>")
    d: mujoco.MjData = mujoco.MjData(m)

    # Write first batch
    sm.post(1.0, Column(category="Signal", subgroups=("A",)))
    sm.record(MjState(m, d))
    sm.post(2.0, Column(category="Signal", subgroups=("A",)))
    sm.record(MjState(m, d))
    sm.post(3.0, Column(category="Signal", subgroups=("A",)))
    sm.record(MjState(m, d))
    sm.post(4.0, Column(category="Signal", subgroups=("A",)))
    sm.record(MjState(m, d))
    sm.post(5.0, Column(category="Signal", subgroups=("A",)))
    sm.record(MjState(m, d))
    sm.flush()

    # flush() only writes a part file; export_path isn't created until close()
    assert not sm.export_path.exists()
    assert len(sm._part_paths) == 1

    # Add a new signal and write another batch
    sm.post(10.0, Column(category="Signal", subgroups=("A",)))
    sm.post(20.0, Column(category="Signal", subgroups=("B",)))  # New signal
    sm.record(MjState(m, d))
    sm.post(11.0, Column(category="Signal", subgroups=("A",)))
    sm.post(21.0, Column(category="Signal", subgroups=("B",)))
    sm.record(MjState(m, d))
    sm.post(12.0, Column(category="Signal", subgroups=("A",)))
    sm.post(22.0, Column(category="Signal", subgroups=("B",)))
    sm.record(MjState(m, d))
    sm.flush()

    part_paths = list(sm._part_paths)
    sm.close()

    # Verify parts were merged into a single file and cleaned up
    merged_df: pl.DataFrame = pl.read_parquet(sm.export_path)
    assert merged_df.height == 8  # 5 + 3 rows
    assert "Signal/B" in merged_df.columns
    assert not sm._part_paths
    assert not any(p.exists() for p in part_paths)


def test_stale_part_files_cleaned_up_on_init(tmp_path: Path) -> None:
    """Verify part files left behind by a run that crashed before close() don't leak into a new run."""
    db_file = tmp_path / "test_telemetry.parquet"
    stale_part = db_file.with_name(f".{db_file.name}.part00000")
    stale_part.write_bytes(b"not a real parquet file")

    manager = SignalManager(export_path=db_file)
    try:
        assert not stale_part.exists()
        assert not manager._part_paths
    finally:
        manager.close()


def test_empty_flush_early_return(sm: SignalManager) -> None:
    """Verify that flush returns early when buffer is empty."""
    # Don't post or record anything, just try to flush
    assert sm._buffer_row_idx == 0
    sm.flush()

    # File should not be created
    assert not sm.export_path.exists()


def test_close_does_not_claim_data_saved_when_none_recorded(
    sm: SignalManager, caplog: pytest.LogCaptureFixture
) -> None:
    """close() shouldn't log a "Data saved" message when recording never happened (e.g. a `reloaded` session with `record` off)."""
    with caplog.at_level("INFO"):
        sm.close()

    assert not sm.export_path.exists()
    assert not any("Data saved" in r.message for r in caplog.records)


def test_properties_and_static_methods(sm: SignalManager) -> None:
    """Verify property and static method correctness."""
    assert sm.db_name == "telemetry.parquet"
    assert sm.table_name == "result"
    assert SignalManager.default_output_name() == "telemetry.parquet"
    assert SignalManager.default_table_name() == "result"


# --- Signal metadata tests ---


def test_post_accepts_consistent_dimension_and_unit(sm: SignalManager) -> None:
    """Matching dimension and unit, and arbitrary extra keys, are stored as-is."""
    sm.post(
        1.0,
        Column(
            category="Sensors",
            subgroups=("Foo",),
            metadata=ColumnMetadata.model_validate(
                {
                    "dimension": "[length] / [time]",
                    "unit": "meter / second",
                    "display_name": "Foo Speed",
                }
            ),
        ),
    )
    assert sm._column_metadata["Sensors/Foo"].model_dump() == {
        "dimension": "[length] / [time]",
        "unit": "meter / second",
        "display_name": "Foo Speed",
    }


def test_post_accepts_valid_transform_type(sm: SignalManager) -> None:
    """A valid transform_type is stored as-is, alongside other metadata keys."""
    sm.post(
        1.0,
        Column(
            category="Bodies",
            subgroups=("Foo", "xpos"),
            attr="x",
            metadata=ColumnMetadata(
                dimension="[length]", transform_type=TransformType.POINT
            ),
        ),
    )
    assert sm._column_metadata["Bodies/Foo/xpos:x"].model_dump() == {
        "dimension": "[length]",
        "transform_type": "point",
    }


def test_metadata_embedded_in_footer_single_part(sm: SignalManager) -> None:
    """A single-part run embeds column metadata including the always-present time column."""
    m: mujoco.MjModel = mujoco.MjModel.from_xml_string("<mujoco/>")
    d: mujoco.MjData = mujoco.MjData(m)

    sm.post(
        1.0,
        Column(
            category="Sensors",
            subgroups=("Foo",),
            metadata=ColumnMetadata(dimension="[length]"),
        ),
    )
    sm.record(MjState(m, d))
    sm.close()

    footer = pl.read_parquet_metadata(sm.export_path)
    assert json.loads(footer["column_metadata"]) == {
        "time": {
            "dimension": "[time]",
            "transform_type": "scalar",
            "description": "Simulation time",
        },
        "Sensors/Foo": {"dimension": "[length]"},
    }


def test_footer_round_trips_through_read_column_metadata(sm: SignalManager) -> None:
    """What SignalManager writes is what `MojoDataFrame.read_column_metadata` gives back, typed."""
    m: mujoco.MjModel = mujoco.MjModel.from_xml_string("<mujoco/>")
    d: mujoco.MjData = mujoco.MjData(m)

    sm.post(
        1.0,
        Column(
            category="Bodies",
            subgroups=("A", "xpos"),
            attr="x",
            metadata=ColumnMetadata.model_validate(
                {
                    "dimension": "[length]",
                    "transform_type": "point",
                    "display_name": "A position",
                }
            ),
        ),
    )
    sm.record(MjState(m, d))
    sm.close()

    read = MojoDataFrame.read_column_metadata(sm.export_path)
    assert read == sm._column_metadata
    assert read["Bodies/A/xpos:x"].transform_type == TransformType.POINT
    assert read["time"].dimension == "[time]"
    assert read["time"].transform_type == TransformType.SCALAR


def test_enumeration_map_survives_the_footer_round_trip(sm: SignalManager) -> None:
    """An enum signal is stored as float codes; its label map travels in the footer."""
    m: mujoco.MjModel = mujoco.MjModel.from_xml_string("<mujoco/>")
    d: mujoco.MjData = mujoco.MjData(m)

    sm.post(
        2.0,
        Column(
            category="Proximities",
            subgroups=("A", "B"),
            attr="prox_type",
            metadata=ColumnMetadata.from_enum(ProximityType),
        ),
    )
    sm.record(MjState(m, d))
    sm.close()

    expected = {
        "SPHERE_TO_SPHERE": 0,
        "CONVEX_HULL": 1,
        "VERTEX_TO_FACE": 2,
        "FACE_TO_FACE": 3,
        "CAD_TO_CAD": 4,
    }
    footer = pl.read_parquet_metadata(sm.export_path)
    assert (
        json.loads(footer["column_metadata"])["Proximities/A/B:prox_type"][
            "enumeration_map"
        ]
        == expected
    )

    read = MojoDataFrame.read_column_metadata(sm.export_path)
    assert read["Proximities/A/B:prox_type"].enumeration_map == expected
    assert pl.read_parquet(sm.export_path)["Proximities/A/B:prox_type"][0] == 2.0


def test_a_rejected_column_registers_nothing(sm: SignalManager) -> None:
    """A name part that would corrupt the grammar fails when the `Column` is built, so nothing reaches the signal manager."""
    with pytest.raises(ValueError, match="subgroup"):
        sm.post(1.0, Column(category="Bodies", subgroups=("left/rear",), attr="x"))
    with pytest.raises(ValueError, match="attr"):
        sm.post(1.0, Column(category="Bodies", subgroups=("box",), attr="x:vel"))
    assert set(sm._key_to_idx) == {TIME_COLUMN_NAME}


def test_registered_columns_parse_back_to_the_same_parts(sm: SignalManager) -> None:
    """Writer and reader agree: every registered column name parses back to the parts it was posted with."""
    sm.post(1.0, Column(category="Bodies", subgroups=("box1", "xpos"), attr="x"))
    sm.post(1.0, Column(category="Bodies", subgroups=("box1",), attr="ke_trans"))
    sm.post(
        1.0,
        Column(category="Proximities", subgroups=("a_to_b", "fromto", "g1"), attr="z"),
    )
    sm.post(1.0, Column(category="Loads", subgroups=("thruster", "force")))

    for name, column in sm._columns.items():
        parsed = Column.parse(name)
        assert parsed.category == column.category
        assert parsed.subgroups == column.subgroups
        assert parsed.attr == column.attr


def test_metadata_embedded_in_footer_multi_part(sm: SignalManager) -> None:
    """A multi-part run (the scan/sink merge path) embeds column metadata too."""
    m: mujoco.MjModel = mujoco.MjModel.from_xml_string("<mujoco/>")
    d: mujoco.MjData = mujoco.MjData(m)

    # fixture's flush capacity is 5: force two parts
    for i in range(5):
        sm.post(float(i), Column(category="Signal", subgroups=("A",)))
        sm.record(MjState(m, d))
    sm.post(
        99.0,
        Column(
            category="Sensors", subgroups=("Foo",), metadata=ColumnMetadata(unit="volt")
        ),
    )
    sm.record(MjState(m, d))
    sm.close()

    footer = pl.read_parquet_metadata(sm.export_path)
    assert json.loads(footer["column_metadata"]) == {
        "time": {
            "dimension": "[time]",
            "transform_type": "scalar",
            "description": "Simulation time",
        },
        "Sensors/Foo": {"unit": "volt"},
    }


def test_time_metadata_always_in_footer(sm: SignalManager) -> None:
    """The time column always carries dimension metadata in the footer even when no user signals register metadata."""
    m: mujoco.MjModel = mujoco.MjModel.from_xml_string("<mujoco/>")
    d: mujoco.MjData = mujoco.MjData(m)

    sm.post(1.0, Column(category="Signal", subgroups=("A",)))
    sm.record(MjState(m, d))
    sm.close()

    footer = pl.read_parquet_metadata(sm.export_path)
    assert json.loads(footer["column_metadata"]) == {
        "time": {
            "dimension": "[time]",
            "transform_type": "scalar",
            "description": "Simulation time",
        }
    }


def test_track_posts_its_column(sm: SignalManager) -> None:
    """track() samples its getter into the given `Column` the same way as a direct post() call."""
    sm.track(
        lambda: 1.0,
        Column(
            category="Sensors",
            subgroups=("Foo",),
            metadata=ColumnMetadata(dimension="[length]"),
        ),
    )
    m: mujoco.MjModel = mujoco.MjModel.from_xml_string("<mujoco/>")
    d: mujoco.MjData = mujoco.MjData(m)
    sm.record(MjState(m, d))

    assert sm._column_metadata["Sensors/Foo"].model_dump() == {"dimension": "[length]"}
    assert sm._data_buffer[0, sm._key_to_idx["Sensors/Foo"]] == 1.0
