# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""Telemetry DataFrames and the `mojo` namespace on them."""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypedDict, cast

if TYPE_CHECKING:
    from typing import Self

    from mujoco_mojo.mjcf.pose import PoseQuat
    from mujoco_mojo.stochas import UnitSystem

import numpy as np
import polars as pl
import pyarrow.parquet as pq

from mujoco_mojo.typing import (
    ActuatorName,
    BodyName,
    CameraName,
    EqualityName,
    FlexName,
    GeomName,
    InstanceName,
    JointName,
    LightName,
    SensorName,
    SignalCategory,
    SiteName,
    TendonName,
)
from mujoco_mojo.utils.column import (
    Column,
    covering_pattern,
    pose_column_names,
    pose_missing_error,
)
from mujoco_mojo.utils.defaults import TIME_COLUMN_NAME
from mujoco_mojo.utils.filters import AnyFilter
from mujoco_mojo.utils.filters.filters import RotationFilter
from mujoco_mojo.utils.log import get_logger
from mujoco_mojo.utils.signal_metadata import ColumnMetadata, TransformType

logger = get_logger(__name__)


def _resolve_column_metadata(
    path: Path | str | None,
    column_metadata: Mapping[str, ColumnMetadata] | None,
) -> Mapping[str, ColumnMetadata]:
    """Returns `column_metadata` if given, else the metadata in the footer of the parquet file at `path`, else an empty mapping."""
    if column_metadata is not None:
        return column_metadata
    if path is not None:
        return MojoDataFrame.read_column_metadata(path)
    return dict[str, ColumnMetadata]()


def _base_units(unit_system: UnitSystem) -> dict[str, str]:
    """The unit `unit_system` sets for each base dimension, by Pint's name for the dimension (`[length]` to `m`). A dimension the system leaves unset is left out."""
    units = {
        "[length]": unit_system.length,
        "[mass]": unit_system.mass,
        "[time]": unit_system.time,
        "[temperature]": unit_system.temperature,
        "[current]": unit_system.current,
        "[substance]": unit_system.amount,
        "[luminosity]": unit_system.luminosity,
    }
    return {dimension: unit for dimension, unit in units.items() if unit is not None}


def _unit_for(
    dimensionality: Mapping[str, Any], base_units: Mapping[str, str]
) -> str | None:
    """The unit with `dimensionality` made of `base_units`, or `None` when `base_units` has no unit for one of its dimensions."""
    from mujoco_mojo.stochas import ureg

    unit = ureg.dimensionless
    for dimension, exponent in dimensionality.items():
        base = base_units.get(dimension)
        if base is None:
            return None
        unit = unit * ureg.parse_units(base) ** exponent
    return str(unit)


def unit_conversion(
    metadata: ColumnMetadata | None,
    target: UnitSystem,
    assume_source: UnitSystem | None = None,
) -> tuple[str, str] | None:
    """The conversion `with_unit_system` makes to a column with `metadata`: the unit its values are in, and the unit in `target` they become. The Dojo labels a column its display unit system converted with the second, so the label and the values agree.

    A column with a `unit` is converted from it. A column with only a `dimension` is converted when `assume_source` says which system it was recorded in. `None` means the column is left as it is: it has neither, its unit has no dimension (an angle, which a unit system has no unit for), or one of the systems leaves a dimension it needs unset.

    Returns:
        The unit the values are in and the unit they become, or `None`.

    """
    from mujoco_mojo.stochas import ureg

    if metadata is None:
        return None
    if metadata.unit is not None:
        expression, source_units = metadata.unit, None
    elif assume_source is not None and metadata.dimension is not None:
        expression, source_units = metadata.dimension, _base_units(assume_source)
    else:
        return None
    try:
        dimensionality = dict(ureg.get_dimensionality(expression))
    except Exception:
        return None
    # an angle is dimensionless to Pint, and converting degrees to "dimensionless" gives radians
    if not dimensionality:
        return None
    source = (
        metadata.unit
        if source_units is None
        else _unit_for(dimensionality, source_units)
    )
    converted = _unit_for(dimensionality, _base_units(target))
    if source is None or converted is None:
        return None
    return source, converted


def origin_for_positions_only(
    f: AnyFilter, transform_type: TransformType | str | None
) -> AnyFilter:
    """Drops a rotation filter's frame origin unless the column is tagged as a position.

    The Dojo gives every series in a reference frame the same (quaternion, origin) pair, but only positions should be translated to the origin: velocities, forces and other free vectors are only rotated. Columns with no tag (older runs, custom signals, lab outputs) are treated as free vectors, which is the behavior before frames had an origin.

    Returns:
        `f`, or a copy of it with no frame origin.

    """
    if (
        isinstance(f, RotationFilter)
        and f.origin_col
        and transform_type != TransformType.POINT
    ):
        return f.model_copy(update={"origin_col": None})
    return f


def _try_parse(name: str) -> Column | None:
    """`Column.parse` that returns `None` for a name outside the telemetry grammar, so such a column is simply never matched."""
    try:
        return Column.parse(name)
    except ValueError:
        return None


def _classify_transform_bases(
    bases: set[str], column_metadata: Mapping[str, ColumnMetadata]
) -> tuple[set[str], set[str]]:
    """Splits `bases` (from `rotatable_bases`) into `(points, vectors)` by their `:x` sibling's `transform_type` tag. A base tagged `scalar` is in neither: it is left untouched. Raises `ValueError` naming the base if it is untagged or tagged `quaternion` - there is no untagged fallback, since guessing wrong here is exactly the bug this classification exists to prevent."""
    points: set[str] = set()
    vectors: set[str] = set()
    for base in sorted(bases):
        meta = column_metadata.get(f"{base}:x")
        kind = meta.transform_type if meta else None
        if kind == TransformType.POINT:
            points.add(base)
        elif kind == TransformType.VECTOR:
            vectors.add(base)
        elif kind == TransformType.SCALAR:
            continue
        else:
            raise ValueError(
                f"Column '{base}' has no ('point', 'vector', or 'scalar') transform_type metadata "
                "(see mujoco_mojo.utils.signal_metadata.TransformType); tag it before rotating."
            )
    return points, vectors


def _classify_quaternion_bases(
    bases: set[str], column_metadata: Mapping[str, ColumnMetadata]
) -> set[str]:
    """Returns the bases in `bases` (from `quaternion_bases`) tagged `transform_type="quaternion"` via their `:w` sibling. A base tagged `scalar` is left out, so it stays untouched. Raises `ValueError` naming the base if it is tagged anything else or untagged."""
    quaternions: set[str] = set()
    for base in sorted(bases):
        meta = column_metadata.get(f"{base}:w")
        kind = meta.transform_type if meta else None
        if kind == TransformType.QUATERNION:
            quaternions.add(base)
        elif kind != TransformType.SCALAR:
            raise ValueError(
                f"Column '{base}' has no 'quaternion' or 'scalar' transform_type metadata "
                "(see mujoco_mojo.utils.signal_metadata.TransformType); tag it before composing."
            )
    return quaternions


class _MojoFrame(pl.DataFrame):
    """Internal implementation of MojoFrame to house static loaders.

    By using an underscored name, we avoid redeclaration errors later.
    """

    @classmethod
    def read_parquet(
        cls,
        path: Path | str,
        columns: list[int] | list[str] | None = None,
        *args: Any,
        **kwargs: Any,
    ) -> MojoDataFrame:
        """Loads a DataFrame containing only the specific telemetry columns requested."""
        return cls.from_pl(
            pl.read_parquet(source=path, columns=columns, *args, **kwargs)
        )

    @classmethod
    def read_column_metadata(cls, path: Path | str) -> dict[str, ColumnMetadata]:
        """Reads the per-column metadata from the parquet file footer written by `SignalManager`. Returns an empty dict if the file has no embedded metadata. An entry that fails validation (for example a unit written by another version) is still loaded, unvalidated, with a warning, so older files keep opening."""
        file_meta = pq.read_metadata(str(path)).metadata
        if not file_meta:
            return {}
        raw = file_meta.get(b"column_metadata")
        if raw is None:
            return {}
        return {
            col: ColumnMetadata.lenient(entry, where=f" for column '{col}'")
            for col, entry in json.loads(raw.decode()).items()
        }

    @classmethod
    def from_pl(cls, df: pl.DataFrame) -> MojoDataFrame:
        """Converts a standard Polars DataFrame into a MojoFrame for the static analyzer."""
        return cast(MojoDataFrame, df)

    @classmethod
    def from_dict(
        cls, data: dict[str, Any], *args: Any, **kwargs: Any
    ) -> MojoDataFrame:
        """Creates a MojoFrame from a dictionary."""
        return cls.from_pl(pl.DataFrame(data=data, *args, **kwargs))


if TYPE_CHECKING:
    # MojoFrame is seen by the IDE as the combination of:
    # 1. loaders (_MojoFrame)
    # 2. Polars methods (pl.DataFrame)
    # 3. namespace (MojoFrameProtocol)
    class MojoDataFrame(_MojoFrame):
        """A Polars `DataFrame` of telemetry, with Mojo's loaders for reading it back from a `telemetry.parquet` file and the `.mojo` namespace (see `MojoNamespace`) for selecting signals, poses, units and reference frames.

        Every Polars `DataFrame` has the namespace once `mujoco_mojo` is imported, and this class adds the loaders and type hints that keep the type through `select`, `filter`, `with_columns` and the rest.
        """

        @property
        def mojo(self) -> MojoNamespace:
            """The Mojo operations on this DataFrame."""
            ...

        # override polars methods that return DataFrame so the type propagates
        def select(self, *args: Any, **kwargs: Any) -> Self:
            """Polars' `select`, keeping the Mojo type."""
            ...

        def filter(self, *args: Any, **kwargs: Any) -> Self:
            """Polars' `filter`, keeping the Mojo type."""
            ...

        def with_columns(self, *args: Any, **kwargs: Any) -> Self:
            """Polars' `with_columns`, keeping the Mojo type."""
            ...

        def sort(self, *args: Any, **kwargs: Any) -> Self:
            """Polars' `sort`, keeping the Mojo type."""
            ...

        def head(self, *args: Any, **kwargs: Any) -> Self:
            """Polars' `head`, keeping the Mojo type."""
            ...

        def tail(self, *args: Any, **kwargs: Any) -> Self:
            """Polars' `tail`, keeping the Mojo type."""
            ...

        def limit(self, *args: Any, **kwargs: Any) -> Self:
            """Polars' `limit`, keeping the Mojo type."""
            ...

        def slice(self, *args: Any, **kwargs: Any) -> Self:
            """Polars' `slice`, keeping the Mojo type."""
            ...

        def rename(self, *args: Any, **kwargs: Any) -> Self:
            """Polars' `rename`, keeping the Mojo type."""
            ...

        def drop(self, *args: Any, **kwargs: Any) -> Self:
            """Polars' `drop`, keeping the Mojo type."""
            ...

        def drop_nulls(self, *args: Any, **kwargs: Any) -> Self:
            """Polars' `drop_nulls`, keeping the Mojo type."""
            ...

        def unique(self, *args: Any, **kwargs: Any) -> Self:
            """Polars' `unique`, keeping the Mojo type."""
            ...

        def sample(self, *args: Any, **kwargs: Any) -> Self:
            """Polars' `sample`, keeping the Mojo type."""
            ...

        def join(self, *args: Any, **kwargs: Any) -> Self:
            """Polars' `join`, keeping the Mojo type."""
            ...

        def hstack(self, *args: Any, **kwargs: Any) -> Self:
            """Polars' `hstack`, keeping the Mojo type."""
            ...

        def vstack(self, *args: Any, **kwargs: Any) -> Self:
            """Polars' `vstack`, keeping the Mojo type."""
            ...
else:
    # At runtime, it's just our internal class
    MojoDataFrame = _MojoFrame


class ColumnManifest(TypedDict):
    """Manifest of all columns available for plotting."""

    all: list[str]
    """Manifest of all columns available for plotting."""

    rotatable_vectors: list[str]
    """All columns in self.all which are available be rotated using self.available_quats. Groups tagged `scalar` are left out."""

    available_quats: list[str]
    """All quaternion names which have enough information to rotate self.rotateable_vectors."""

    column_metadata: dict[str, ColumnMetadata]
    """All per-column signal metadata keyed by column name, for every column that has any metadata. Populated only when `column_metadata` is passed to `get_manifest()`."""


class MojoNamespace:
    """Enhanced Polars DataFrame for MuJoCo Mojo telemetry.

    Supports hierarchical signal filtering and common physics transformations.
    """

    def __init__(self, df: pl.DataFrame) -> None:
        """Wraps a DataFrame."""
        self._df = df

    @property
    def time(self) -> pl.Series:
        """Access the master simulation time column."""
        return self._df.get_column(TIME_COLUMN_NAME)

    @property
    def columns(self) -> list[Column]:
        """The frame's columns as parsed `Column`s (category, subgroups, and attr), in frame order. A column whose name does not follow the telemetry grammar (for example a Lab output with a free-form label) is left out.

        Parsing is cached per name, so this stays cheap for frames with thousands of columns.
        """
        return [c for name in self._df.columns if (c := _try_parse(name)) is not None]

    def select(self, *columns: Column | str) -> MojoDataFrame:
        """Keeps every column that is one of `columns` or lies beneath one, as decided by `Column.covers`. A string is parsed with `Column.parse`.

        A partial column selects a subtree, so `select("Bodies/box1")` keeps `Bodies/box1/xpos:x` and `Bodies/box1:ke_trans`, while `select(Column(category="Bodies", attr="x"))` keeps every body's `:x` components. Names are matched as parts, never as patterns (each part is escaped), so an object name containing regex characters is matched literally.

        Returns:
            A frame of the columns kept, empty when no `columns` are given.

        """
        wanted = [Column.parse(c) if isinstance(c, str) else c for c in columns]
        if not wanted:
            return _MojoFrame.from_pl(self._df.select([]))
        # matched by polars' regex engine, so a frame with tens of thousands of columns is not walked in Python
        return _MojoFrame.from_pl(self._df.select(pl.col(covering_pattern(wanted))))

    def _select_object(self, category: SignalCategory, name: str) -> MojoDataFrame:
        """Every signal of one named object: the columns under `Category/name`, including its scalar channels such as `Bodies/box:ke_trans`."""
        return self.select(Column(category=category, subgroups=(name,)))

    def pose_at(
        self,
        index: int,
        source: Column | str,
        *,
        pos_channel: str = "xpos",
        quat_channel: str = "quat",
    ) -> PoseQuat:
        """The pose of `source` (for example `Sites/A`) at row `index`.

        Reads only the seven pose columns of that one row, so the cost does not grow with the size of the frame. Raises a `ValueError` naming every missing column. For every row at once use `pose_arrays`.

        Returns:
            The pose at that row.

        """
        from mujoco_mojo.mjcf.pose import PoseQuat

        pos_names, quat_names = pose_column_names(source, pos_channel, quat_channel)
        names = (*pos_names, *quat_names)
        try:
            # `get_column` is a lookup by name; `select` would cost time proportional to the frame's width
            row = {n: self._df.get_column(n)[index] for n in names}
        except pl.exceptions.ColumnNotFoundError:
            raise pose_missing_error(
                source, self._df.columns, pos_channel, quat_channel
            ) or ValueError(f"No pose for {str(source)!r}") from None
        return PoseQuat.from_row(
            row, source, pos_channel=pos_channel, quat_channel=quat_channel
        )

    def pose_arrays(
        self,
        source: Column | str,
        *,
        pos_channel: str = "xpos",
        quat_channel: str = "quat",
    ) -> tuple[np.ndarray, np.ndarray]:
        """The pose of `source` over the whole frame as plain arrays: positions `(n_rows, 3)` and quaternions `(n_rows, 4)` in MJCF `w, x, y, z` order.

        Prefer this over calling `pose_at` per row for a trajectory: it makes one array copy per group, where a per-row `PoseQuat` would validate a pydantic model for every row. Raises a `ValueError` naming every missing column.

        Returns:
            `(pos, quat)`, each with one row for each row of the frame.

        """
        pos_names, quat_names = pose_column_names(source, pos_channel, quat_channel)
        try:
            pos = np.column_stack(
                [self._df.get_column(n).to_numpy() for n in pos_names]
            )
            quat = np.column_stack(
                [self._df.get_column(n).to_numpy() for n in quat_names]
            )
        except pl.exceptions.ColumnNotFoundError:
            raise pose_missing_error(
                source, self._df.columns, pos_channel, quat_channel
            ) or ValueError(f"No pose for {str(source)!r}") from None
        return pos, quat

    def select_category(self, category: SignalCategory | str) -> MojoDataFrame:
        """Filter columns belonging to a specific SignalCategory (e.g., 'Bodies')."""
        return _MojoFrame.from_pl(self._df.select(pl.col(rf"^{category}/.*$")))

    def select_name(self, name: str) -> MojoDataFrame:
        """General filter for columns associated with a specific object name (e.g., 'racket')."""
        # Matches Category/Name:Attr or Category/Name/Sub:Attr
        return _MojoFrame.from_pl(self._df.select(pl.col(rf"^[^/]+/{name}/.*$")))

    def select_channel(self, channel: str) -> MojoDataFrame:
        """Selects all components of a specific channel across any category.

        Matches the logical 'folder' before the attribute separator.
        Example: 'xpos' matches 'Bodies/Hand/xpos:x' and 'Bodies/Hand/xpos:y'.

        Returns:
            A frame of the matching columns.

        """
        # Regex Breakdown:
        # ^.*/        -> Start and match any prefix ending in a slash (the path)
        # {channel}   -> The specific channel name (e.g., xpos)
        # (?::.*)?    -> Optionally match a colon followed by any attribute component
        # $           -> End of string
        return _MojoFrame.from_pl(self._df.select(pl.col(rf"^.*/{channel}(?::.*)?$")))

    def select_attribute(self, attr: str) -> MojoDataFrame:
        """Selects a specific attribute across all categories and objects.

        Matches columns ending in ':attr' (e.g. attr='x' matches 'Bodies/racket/xpos:x' and 'Sensors/gyro/data:x').

        Returns:
            A frame of the matching columns.

        """
        return _MojoFrame.from_pl(self._df.select(pl.col(rf"^.*:{attr}$")))

    def select_path_part(self, part: str) -> MojoDataFrame:
        """Selects any column whose full path contains `part` as a substring, anywhere.

        Unlike the other `select_*` methods, this does not anchor to a specific position in the path (category, name, channel, or attribute) - it matches `part` wherever it appears.

        Returns:
            A frame of the matching columns.

        Example:
            `select_path_part("racket")` matches `Bodies/racket/xpos:x`, `Custom/MyGroup:racket`, and `Bodies/racket_arm/xpos:x`.

        """
        return _MojoFrame.from_pl(
            self._df.select([c for c in self._df.columns if part in c])
        )

    def select_custom(self, name: str) -> MojoDataFrame:
        """Select all signals recorded under a name in the custom category."""
        return self._select_object(SignalCategory.CUSTOM, name)

    def select_body(self, name: BodyName) -> MojoDataFrame:
        """Select all signals belonging to a specific Body (position, velocity, energy and the rest)."""
        return self._select_object(SignalCategory.BODIES, name)

    def select_joint(self, name: JointName) -> MojoDataFrame:
        """Select all signals belonging to a specific Joint (qpos, qvel, etc.)."""
        return self._select_object(SignalCategory.JOINTS, name)

    def select_site(self, name: SiteName) -> MojoDataFrame:
        """Select all signals recorded at a specific Site."""
        return self._select_object(SignalCategory.SITES, name)

    def select_geom(self, name: GeomName) -> MojoDataFrame:
        """Select all signals associated with a specific Geom (contacts, etc.)."""
        return self._select_object(SignalCategory.GEOMS, name)

    def select_sensor(self, name: SensorName) -> MojoDataFrame:
        """Select data from a specific named Sensor."""
        return self._select_object(SignalCategory.SENSORS, name)

    def select_actuator(self, name: ActuatorName) -> MojoDataFrame:
        """Select data from a specific Actuator."""
        return self._select_object(SignalCategory.ACTUATORS, name)

    def select_tendon(self, name: TendonName) -> MojoDataFrame:
        """Select data from a specific Tendon."""
        return self._select_object(SignalCategory.TENDONS, name)

    def select_camera(self, name: CameraName) -> MojoDataFrame:
        """Select pose or FOV data from a specific Camera."""
        return self._select_object(SignalCategory.CAMERAS, name)

    def select_light(self, name: LightName) -> MojoDataFrame:
        """Select pose or intensity data from a specific Light."""
        return self._select_object(SignalCategory.LIGHTS, name)

    def select_equality(self, name: EqualityName) -> MojoDataFrame:
        """Select force/error data from an Equality constraint."""
        return self._select_object(SignalCategory.CONSTRAINTS, name)

    def select_plugin(self, name: InstanceName) -> MojoDataFrame:
        """Select custom state data from a specific Plugin Instance."""
        return self._select_object(SignalCategory.PLUGINS, name)

    def select_flex(self, name: FlexName) -> MojoDataFrame:
        """Select vertex/stress data from a Deformable Flex object."""
        return self._select_object(SignalCategory.DEFORMABLES, name)

    def select_requirement(self, name: str) -> MojoDataFrame:
        """Select the signals of a requirement or metric that was checked as the run went: its `result`, which is 1.0 for a pass and 0.0 for a fail, and for a metric its `value`. Both are held from one check to the next, and are NaN before the first."""
        return self._select_object(SignalCategory.REQUIREMENTS, name)

    def _get_base_map(
        self, extra_columns: list[str] | None = None
    ) -> dict[str, set[str]]:
        """Internal helper to group suffixes by their common prefixes.

        Example:
            'Bodies/racket/xvelr:x', 'Bodies/racket/xvelr:y' -> {'Bodies/racket/xvelr': {'x', 'y'}}

        extra_columns are included in discovery but are not expected to exist in self._df.

        Returns:
            Each prefix mapped to its suffixes.

        """
        base_map: dict[str, set[str]] = {}
        for c in list(self._df.columns) + (extra_columns or []):
            if ":" in c:
                prefix, suffix = c.rsplit(":", 1)
                base_map.setdefault(prefix, set()).add(suffix)
        return base_map

    @property
    def rotatable_bases(self) -> set[str]:
        """The unique base names for 3-component vectors (x, y, z)."""
        base_map = self._get_base_map()
        return {
            b
            for b, s in base_map.items()
            if {"x", "y", "z"}.issubset(s) and "w" not in s
        }

    @property
    def quaternion_bases(self) -> set[str]:
        """The unique base names for 4-component quaternions (w, x, y, z)."""
        base_map = self._get_base_map()
        return {b for b, s in base_map.items() if {"w", "x", "y", "z"}.issubset(s)}

    @property
    def rotatable_columns(self) -> list[str]:
        """Column names ending in `:x`, `:y`, or `:z` (excluding quaternions which end with `:w`)."""
        expanded = []
        for base in self.rotatable_bases:
            expanded.extend([f"{base}:x", f"{base}:y", f"{base}:z"])
        return expanded

    @property
    def quaternion_columns(self) -> list[str]:
        """All columns that form a full quaternion group. Specifically looks for columns ending with `quat:w`, `quat:x`, `quat:y`, `quat:z`."""
        expanded = []
        for base in self.quaternion_bases:
            expanded.extend([f"{base}:w", f"{base}:x", f"{base}:y", f"{base}:z"])
        return expanded

    def get_manifest(
        self,
        extra_columns: list[str] | None = None,
        column_metadata: Mapping[str, ColumnMetadata] | None = None,
    ) -> ColumnManifest:
        """Returns the structured manifest used by the frontend. `extra_columns` are appended to `all` and included in rotatable/quat discovery. Pass `column_metadata` (from `MojoDataFrame.read_column_metadata()`) to populate `column_metadata`, and to leave out any group tagged `scalar`, which is not a vector or a quaternion and so is never offered for rotation (matching `change_frame`)."""
        bm = self._get_base_map(extra_columns)
        all_cols = list(self._df.columns) + (extra_columns or [])
        meta: Mapping[str, ColumnMetadata] = column_metadata or {}
        col_meta = {col: m for col in all_cols if (m := meta.get(col)) is not None}

        def is_scalar(base: str, first: str) -> bool:
            tagged = meta.get(f"{base}:{first}")
            return bool(
                tagged is not None and tagged.transform_type == TransformType.SCALAR
            )

        return {
            "all": all_cols,
            "rotatable_vectors": sorted(
                b
                for b, s in bm.items()
                if {"x", "y", "z"}.issubset(s)
                and "w" not in s
                and not is_scalar(b, "x")
            ),
            "available_quats": sorted(
                b
                for b, s in bm.items()
                if {"w", "x", "y", "z"}.issubset(s) and not is_scalar(b, "w")
            ),
            "column_metadata": col_meta,
        }

    def with_unit_system(
        self,
        target: UnitSystem,
        *,
        path: Path | str | None = None,
        column_metadata: Mapping[str, ColumnMetadata] | None = None,
        assume_source: UnitSystem | None = None,
    ) -> MojoDataFrame:
        """Converts all columns with known units into the target unit system.

        For each column whose metadata carries a concrete `"unit"` key, applies a unit conversion from that stored unit into the equivalent unit in `target`. If `assume_source` is given, columns that only carry a `"dimension"` key (no concrete unit) are treated as if their source unit is the corresponding unit in `assume_source`, so they are converted too. A column whose unit has no dimension, such as an angle in degrees or radians, is left in the unit it was recorded in, since a unit system has no unit for it.

        All conversions are collected and applied in a single `with_columns()` call (Polars handles the vectorised execution across columns), so this is equivalent in cost to one pass over the data regardless of how many unit groups there are.

        Args:
            target: The target unit system (e.g. `UnitSystem.si()`).
            path: Path to the parquet file to read column metadata from. Used when `column_metadata` is not passed directly.
            column_metadata: Pre-loaded metadata dict (from `MojoDataFrame.read_column_metadata()`). Takes precedence over `path`.
            assume_source: When set, columns with only a `"dimension"` tag (no `"unit"`) are converted as if they were expressed in the corresponding unit from this system.

        Returns:
            A frame with the converted columns. A column that fails to convert is left as it was.

        """
        from mujoco_mojo.utils.filters.filters import UnitFilter

        meta = _resolve_column_metadata(path, column_metadata)

        exprs = []
        for col in self._df.columns:
            conversion = unit_conversion(meta.get(col), target, assume_source)
            if conversion is None:
                continue
            source, converted = conversion
            try:
                exprs.append(
                    UnitFilter(from_unit=source, to_unit=converted)
                    .apply(pl.col(col))
                    .alias(col)
                )
            except Exception as exc:
                logger.warning(
                    f"Left column {col!r} in {source} because it could not be converted to {converted}: {exc}"
                )
                continue

        if not exprs:
            return _MojoFrame.from_pl(self._df)

        return _MojoFrame.from_pl(self._df.with_columns(exprs))

    def change_frame(
        self,
        quat_base: str,
        origin_base: str,
        *,
        path: Path | str | None = None,
        column_metadata: Mapping[str, ColumnMetadata] | None = None,
        invert: bool = True,
    ) -> MojoDataFrame:
        """Re-expresses every tagged point/vector/quaternion column in this frame relative to the frame defined by `origin_base` (position) and `quat_base` (orientation).

        Applies the correct transform per column by its declared `transform_type`: points are translated then rotated, vectors are rotated only, and quaternions are composed (`q' = q_b^-1 (x) q`). Every rotatable/quaternion column in the frame must be tagged (see `mujoco_mojo.utils.signal_metadata.TransformType`) or this raises - there is no untagged fallback, since guessing the wrong kind is exactly the silent-corruption bug this method exists to prevent.

        Args:
            quat_base: Prefix for the [x,y,z,w] quaternion group giving the target frame's orientation in world coordinates (e.g. 'Bodies/chassis/xquat').
            origin_base: Prefix for the [x,y,z] position group giving the target frame's origin in world coordinates (e.g. 'Bodies/chassis/xpos').
            path: Path to the parquet file to read column metadata from. Used when `column_metadata` is not passed directly.
            column_metadata: Pre-loaded metadata dict (from `MojoDataFrame.read_column_metadata()`). Takes precedence over `path`.
            invert: If True (default), performs a world-to-local transform into the target frame; if False, reverses it (local-to-world).

        Returns:
            Self: DataFrame with every point/vector/quaternion column re-expressed in the target frame.

        Raises:
            ValueError: If `quat_base`/`origin_base` aren't valid column groups in this frame, or if any rotatable/quaternion column lacks a `transform_type` tag.

        """
        if quat_base not in self.quaternion_bases:
            msg = f"change_frame failed: quaternion base '{quat_base}' not found (see the quaternion_bases property for valid columns)."
            logger.error(msg)
            raise ValueError(msg)
        if origin_base not in self.rotatable_bases:
            msg = f"change_frame failed: origin base '{origin_base}' not found (see the rotatable_bases property for valid columns)."
            logger.error(msg)
            raise ValueError(msg)

        meta = _resolve_column_metadata(path, column_metadata)

        points, vectors = _classify_transform_bases(self.rotatable_bases, meta)
        quats = _classify_quaternion_bases(self.quaternion_bases, meta)

        rf = RotationFilter(quat_col=quat_base, origin_col=origin_base, invert=invert)
        rotated = rf.apply_to_frame(self._df, vector_bases=vectors, point_bases=points)
        rotated = rf.compose_to_frame(rotated, quaternion_bases=quats)
        return _MojoFrame.from_pl(rotated)

    def convert_enums(
        self,
        columns: Iterable[str] | None = None,
        *,
        path: Path | str | None = None,
        column_metadata: Mapping[str, ColumnMetadata] | None = None,
        strict: bool = False,
    ) -> MojoDataFrame:
        """Replaces the integer codes of every column that has an `enumeration_map` with their labels, as a `pl.Enum` column whose categories are ordered by code.

        Telemetry stores codes as floats, so a NaN, a null, a non-whole number, or a code missing from the map becomes null (the last raises instead with `strict=True`). The map itself stays in the metadata, so the Dojo and any later call can still read it.

        Args:
            columns: The columns to convert. If None, every column that has an `enumeration_map` in the metadata is converted.
            path: Path to the parquet file to read column metadata from. Used when `column_metadata` is not passed directly.
            column_metadata: Pre-loaded metadata dict (from `MojoDataFrame.read_column_metadata()`). Takes precedence over `path`.
            strict: If True, raise instead of nulling a code that the map does not name.

        Returns:
            Self: DataFrame with the enum columns holding labels.

        Raises:
            ValueError: If neither `path` nor `column_metadata` is given (there would be no maps to read), if a named column is missing, is not numeric, or has no `enumeration_map`, or if `strict` is set and a column holds a code the map does not name.

        """
        if path is None and column_metadata is None:
            raise ValueError(
                "convert_enums needs the enumeration maps: pass `path` or `column_metadata`."
            )
        meta = _resolve_column_metadata(path, column_metadata)

        if columns is None:
            targets = [
                c
                for c in self._df.columns
                if (m := meta.get(c)) is not None and m.enumeration_map
            ]
        else:
            targets = list(columns)

        schema = self._df.schema
        exprs: list[pl.Expr] = []
        for col in targets:
            if col not in schema:
                raise ValueError(f"convert_enums failed: column '{col}' not found.")
            col_meta = meta.get(col)
            emap = col_meta.enumeration_map if col_meta is not None else None
            if not emap:
                raise ValueError(
                    f"convert_enums failed: column '{col}' has no enumeration_map metadata."
                )
            if not schema[col].is_numeric():
                raise ValueError(
                    f"convert_enums failed: column '{col}' is {schema[col]}, not numeric codes (already converted?)."
                )
            exprs.append(self._enum_expr(col, emap, strict=strict))

        if not exprs:
            return _MojoFrame.from_pl(self._df)
        return _MojoFrame.from_pl(self._df.with_columns(exprs))

    def _enum_expr(self, col: str, emap: Mapping[str, int], *, strict: bool) -> pl.Expr:
        """The expression turning `col`'s codes into a `pl.Enum` column of the labels in `emap`, ordered by code."""
        by_code = sorted(emap.items(), key=lambda item: item[1])
        labels = [label for label, _ in by_code]
        codes = [code for _, code in by_code]

        raw = pl.col(col)
        # a NaN or fractional value is not a code, so it becomes null rather than truncating onto a neighbor
        whole = pl.when(raw == raw.round()).then(raw.cast(pl.Int64, strict=False))
        if strict:
            unmapped = (
                self._df.select(whole.alias(col))
                .filter(pl.col(col).is_not_null() & ~pl.col(col).is_in(codes))
                .get_column(col)
                .unique()
                .sort()
                .to_list()
            )
            if unmapped:
                raise ValueError(
                    f"convert_enums failed: column '{col}' holds codes {unmapped} that its enumeration_map does not name."
                )
        return (
            whole.replace_strict(codes, labels, default=None, return_dtype=pl.String)
            .cast(pl.Enum(labels))
            .alias(col)
        )

    def with_filter_map(
        self,
        filter_map: dict[str, list[AnyFilter]],
        omit_time: bool = True,
        *,
        path: Path | str | None = None,
        column_metadata: Mapping[str, ColumnMetadata] | None = None,
    ) -> MojoDataFrame:
        """Applies specific filter stacks to mapped columns.

        A filter that needs other columns, such as a rotation into a frame, a translation, or a derivative or integral with respect to another column, reads them from this frame as it was before any filter ran. A rotation's frame origin only moves a column tagged as a position (see `TransformType`), so pass `path` or `column_metadata` to give it the tags: with neither, every column is treated as a free vector and is only rotated. A filter whose `enabled` is False is skipped.

        Args:
            filter_map (dict[str, list[AnyFilter]]): Dictionary mapping column names to a list of filters.
            omit_time (bool, optional): If True, skips the 'time' column even if present in the map. Defaults to True.
            path: Path to the parquet file to read column metadata from. Used when `column_metadata` is not passed directly.
            column_metadata: Pre-loaded metadata dict (from `MojoDataFrame.read_column_metadata()`). Takes precedence over `path`.

        Returns:
            Self: DataFrame with the transformed columns overwritten.

        """
        meta = _resolve_column_metadata(path, column_metadata)

        filtered: list[pl.Series] = []
        for col_name, filters in filter_map.items():
            if col_name not in self._df.columns:
                continue

            if omit_time and col_name == TIME_COLUMN_NAME:
                continue

            col_meta = meta.get(col_name)
            transform_type = col_meta.transform_type if col_meta else None
            series = self._df[col_name]
            for f in filters:
                if not f.enabled:
                    continue
                f = origin_for_positions_only(f, transform_type)
                series = f.filtered(series, self._df)
            filtered.append(series.alias(col_name))

        return _MojoFrame.from_pl(self._df.with_columns(filtered))

    def with_filters(
        self,
        filters: list[AnyFilter],
        columns: list[str] | None = None,
        omit_time: bool = True,
        *,
        path: Path | str | None = None,
        column_metadata: Mapping[str, ColumnMetadata] | None = None,
    ) -> MojoDataFrame:
        """Applies a sequential stack of filters to the specified or all numeric columns.

        Args:
            filters (list[AnyFilter]): List of Filter objects to apply in order (e.g., LowPass -> Derivative).
            columns (list[str] | None, optional): Specific columns to transform. If None, applies to all available columns. Defaults to None.
            omit_time (bool, optional): If True, prevents filters from being applied to the 'time' column. Defaults to True.
            path: Path to the parquet file to read column metadata from, as in `with_filter_map`.
            column_metadata: Pre-loaded metadata dict, as in `with_filter_map`. Takes precedence over `path`.

        Returns:
            Self: DataFrame with the transformed columns overwritten.

        """
        target_cols = columns or self._df.columns
        filter_map = {col: filters for col in target_cols}
        return self.with_filter_map(
            filter_map,
            omit_time=omit_time,
            path=path,
            column_metadata=column_metadata,
        )


if not TYPE_CHECKING:
    pl.api.register_dataframe_namespace("mojo")(MojoNamespace)
