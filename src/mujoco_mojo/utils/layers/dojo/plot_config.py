# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""Pydantic models for the Dojo trial-viewer PlotConfig.

These are the single source of truth for both server-side validation (profile save/load) and the generated TypeScript types in `lib/generated/plot-config.generated.ts`.

To regenerate TypeScript types after changing this file:

    python scripts/gen_ts_models.py
"""

from __future__ import annotations

from enum import StrEnum
from typing import TYPE_CHECKING, Annotated, Any, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from pydantic.alias_generators import to_camel

from mujoco_mojo.utils.filters.filters import AnyFilter

if TYPE_CHECKING:
    from .lab_script import LabFunctions

# ---------------------------------------------------------------------------
# signal colors
# ---------------------------------------------------------------------------

PLOT_COLORS: tuple[str, ...] = (
    "#00b8db",
    "#00bc7d",
    "#2b7fff",
    "#8e51ff",
    "#fe9a00",
    "#ff2056",
)
"""The colors a signal added to the plot takes, in this order, each as a 6-digit hex string. The trial viewer's color picker and its next-color rule read this list, through the generated TypeScript constant of the same name (run `python scripts/gen_ts_models.py` after changing it), and SensAI picks colors from it and is shown it in its instructions."""

# ---------------------------------------------------------------------------
# String-enum types  (generate named TypeScript union types)
# ---------------------------------------------------------------------------

camel_case_dict = ConfigDict(
    alias_generator=to_camel,
    populate_by_name=True,
    serialize_by_alias=True,
)

# every `color` field below is restricted to this shape rather than any
# valid CSS color string - the Plot Editor's color picker widget
# (_macros.html's color_picker macro, backed by iro.js) can only ever
# produce and display 6-digit hex, so a schema that promised more (a CSS
# keyword like "red", or an rgb()/hsl() string) would silently fail to
# render in that picker with no visible error.
HEX_COLOR_PATTERN = r"^#[0-9a-fA-F]{6}$"


class DashStyle(StrEnum):
    """Dash pattern applied to a plot line."""

    SOLID = "solid"
    """Unbroken line."""

    DASH = "dash"
    """Evenly spaced dashes."""

    DOT = "dot"
    """Evenly spaced dots."""

    DASHDOT = "dashdot"
    """Alternating dash and dot."""

    LONGDASH = "longdash"
    """Dashes with longer lengths."""

    LONGDASHDOT = "longdashdot"
    """Alternating long dashes and dots."""

    @property
    def matplotlib_linestyle(
        self,
    ) -> Literal["-", "--", ":", "-."] | tuple[int, tuple[int, ...]]:
        """The matplotlib line style of this dash, as a name or an (offset, on and off lengths) pattern."""
        match self:
            case DashStyle.SOLID:
                return "-"
            case DashStyle.DASH:
                return "--"
            case DashStyle.DOT:
                return ":"
            case DashStyle.DASHDOT:
                return "-."
            case DashStyle.LONGDASH:
                return (0, (8, 3))
            case DashStyle.LONGDASHDOT:
                return (0, (8, 3, 2, 3))


class MarkerSymbol(StrEnum):
    """Shape used to mark individual data points."""

    NONE = "none"
    """No marker."""

    CIRCLE = "circle"
    """Circular marker."""

    SQUARE = "square"
    """Square marker."""

    DIAMOND = "diamond"
    """Diamond marker."""

    CROSS = "cross"
    """Cross (+) marker."""

    X = "x"
    """x marker."""

    TRIANGLE_UP = "triangle-up"
    """Triangle-up marker."""

    TRIANGLE_DOWN = "triangle-down"
    """Triangle-down marker."""

    TRIANGLE_LEFT = "triangle-left"
    """Triangle-left marker."""

    TRIANGLE_RIGHT = "triangle-right"
    """Triangle-right marker."""

    TRIANGLE_NE = "triangle-ne"
    """Triangle-ne marker."""

    TRIANGLE_SE = "triangle-se"
    """Triangle-se marker."""

    TRIANGLE_SW = "triangle-sw"
    """Triangle-sw marker."""

    TRIANGLE_NW = "triangle-nw"
    """Triangle-nw marker."""

    PENTAGON = "pentagon"
    """Pentagon marker."""

    HEXAGON = "hexagon"
    """Hexagon marker."""

    HEXAGON2 = "hexagon2"
    """Hexagon2 marker."""

    OCTAGON = "octagon"
    """Octagon marker."""

    STAR = "star"
    """Star marker."""

    HEXAGRAM = "hexagram"
    """Hexagram marker."""

    STARSQUARE = "starsquare"
    """Starsquare marker."""

    DIAMOND_CROSS = "diamond-cross"
    """Diamond-cross marker."""

    DIAMOND_X = "diamond-x"
    """Diamond-x marker."""

    HOURGLASS = "hourglass"
    """Hourglass marker."""

    BOWTIE = "bowtie"
    """Bowtie marker."""

    ASTERISK = "asterisk"
    """Asterisk marker."""

    HASH = "hash"
    """Hash marker."""

    Y_UP = "y-up"
    """Y-up marker."""

    Y_DOWN = "y-down"
    """Y-down marker."""

    Y_LEFT = "y-left"
    """Y-left marker."""

    Y_RIGHT = "y-right"
    """Y-right marker."""

    LINE_EW = "line-ew"
    """Line-ew marker."""

    LINE_NS = "line-ns"
    """Line-ns marker."""

    LINE_NE = "line-ne"
    """Line-ne marker."""

    LINE_NW = "line-nw"
    """Line-nw marker."""

    ARROW_UP = "arrow-up"
    """Arrow-up marker."""

    ARROW_DOWN = "arrow-down"
    """Arrow-down marker."""

    ARROW_LEFT = "arrow-left"
    """Arrow-left marker."""

    ARROW_RIGHT = "arrow-right"
    """Arrow-right  marker."""

    @property
    def matplotlib_symbol(self) -> str:
        """The matplotlib marker of this symbol, or the nearest one it has."""
        match self:
            case MarkerSymbol.NONE:
                return "none"
            case MarkerSymbol.CIRCLE:
                return "o"
            case MarkerSymbol.SQUARE | MarkerSymbol.STARSQUARE:
                return "s"
            case (
                MarkerSymbol.DIAMOND
                | MarkerSymbol.DIAMOND_CROSS
                | MarkerSymbol.DIAMOND_X
            ):
                return "D"
            case MarkerSymbol.CROSS | MarkerSymbol.HASH:
                return "+"
            case (
                MarkerSymbol.X
                | MarkerSymbol.HOURGLASS
                | MarkerSymbol.BOWTIE
                | MarkerSymbol.ASTERISK
                | MarkerSymbol.LINE_NE
                | MarkerSymbol.LINE_NW
            ):
                return "x"
            case (
                MarkerSymbol.TRIANGLE_UP
                | MarkerSymbol.TRIANGLE_NE
                | MarkerSymbol.ARROW_UP
            ):
                return "^"
            case (
                MarkerSymbol.TRIANGLE_DOWN
                | MarkerSymbol.TRIANGLE_SW
                | MarkerSymbol.ARROW_DOWN
            ):
                return "v"
            case (
                MarkerSymbol.TRIANGLE_LEFT
                | MarkerSymbol.TRIANGLE_NW
                | MarkerSymbol.ARROW_LEFT
            ):
                return "<"
            case (
                MarkerSymbol.TRIANGLE_RIGHT
                | MarkerSymbol.TRIANGLE_SE
                | MarkerSymbol.ARROW_RIGHT
            ):
                return ">"
            case MarkerSymbol.PENTAGON:
                return "p"
            case MarkerSymbol.HEXAGON:
                return "h"
            case MarkerSymbol.HEXAGON2:
                return "H"
            case MarkerSymbol.OCTAGON:
                return "8"
            case MarkerSymbol.STAR | MarkerSymbol.HEXAGRAM:
                return "*"
            case MarkerSymbol.Y_UP:
                return "2"
            case MarkerSymbol.Y_DOWN:
                return "1"
            case MarkerSymbol.Y_LEFT:
                return "3"
            case MarkerSymbol.Y_RIGHT:
                return "4"
            case MarkerSymbol.LINE_EW:
                return "_"
            case MarkerSymbol.LINE_NS:
                return "|"


class GridMode(StrEnum):
    """Which grid lines are drawn on the plot."""

    NONE = "none"
    """No grid lines."""

    MAJOR = "major"
    """Major tick grid lines only."""

    ALL = "all"
    """Major and minor tick grid lines."""


class LineMode(StrEnum):
    """Controls whether traces are drawn as lines, markers, or both."""

    LINES = "lines"
    """Connected line only."""

    MARKERS = "markers"
    """Individual point markers only."""

    LINES_AND_MARKERS = "lines+markers"
    """Connected line with point markers."""


class InterpMode(StrEnum):
    """Line interpolation method between data points."""

    LINEAR = "linear"
    """Straight segments between points."""

    SPLINE = "spline"
    """Smooth cubic spline."""

    HV = "hv"
    """Horizontal then vertical step."""

    VH = "vh"
    """Vertical then horizontal step."""

    HVH = "hvh"
    """Horizontal-vertical-horizontal step."""

    VHV = "vhv"
    """Vertical-horizontal-vertical step."""


class HoverMode(StrEnum):
    """Tooltip behavior when hovering over the plot."""

    X_UNIFIED = "x unified"
    """Single tooltip showing all series at the hovered x value."""

    Y_UNIFIED = "y unified"
    """Single tooltip showing all series at the hovered y value."""

    CLOSEST = "closest"
    """Tooltip for the nearest individual data point."""

    X = "x"
    """Per-series tooltips triggered by x proximity."""

    Y = "y"
    """Per-series tooltips triggered by y proximity."""

    NONE = "none"
    """Tooltips disabled."""


class LegendPos(StrEnum):
    """Position of the plot legend."""

    BOTTOM = "bottom"
    """Legend below the plot area."""

    RIGHT = "right"
    """Legend to the right of the plot area."""

    HIDDEN = "hidden"
    """Legend not shown."""


class ScaleType(StrEnum):
    """Numeric scale type for an axis."""

    LINEAR = "linear"
    """Uniform linear scale."""

    LOG = "log"
    """Logarithmic scale."""


class ShapeType(StrEnum):
    """Geometric shape drawn as an annotation on the plot."""

    VLINE = "vline"
    """Vertical line at a fixed x value."""

    HLINE = "hline"
    """Horizontal line at a fixed y value."""

    RECT = "rect"
    """Filled rectangle defined by x0, x1, y0, y1."""


class PlotType(StrEnum):
    """Coordinate system used to render the plot."""

    CARTESIAN = "cartesian"
    """Standard x/y Cartesian axes."""

    POLAR = "polar"
    """Polar coordinates (r/theta)."""


class DisplayUnitSystem(StrEnum):
    """Named unit system for display-time conversion of telemetry values. When set, data is converted from its logged units to the chosen system before being returned to the frontend."""

    SI = "si"
    """SI units: meter / kilogram / second."""

    CGS = "cgs"
    """CGS units: centimeter / gram / second."""

    FPS = "fps"
    """FPS units: foot / slug / second."""

    IPS = "ips"
    """IPS units: inch / slinch / second."""

    FFF = "fff"
    """Furlong / firkin / fortnight. Not shown in the UI dropdown — set via the JSON editor."""


# ---------------------------------------------------------------------------
# Composite models
# ---------------------------------------------------------------------------


class XAxisConfig(BaseModel):
    """Configuration for the x-axis signal and its filter chain."""

    model_config = camel_case_dict

    col: str = Field(
        default="time",
        description="Column name used as the x-axis source.",
    )

    filters: list[AnyFilter] = Field(
        default_factory=list,
        description="Ordered list of filters applied to the x-axis signal.",
    )


class YAxisConfig(BaseModel):
    """Visual and filter configuration for a single y-axis signal."""

    model_config = camel_case_dict

    label: str = Field(
        default="",
        description="Display label shown in the legend and tooltip.",
    )

    color: str = Field(
        pattern=HEX_COLOR_PATTERN,
        description="Line color as a 6-digit hex code (e.g. `#ff0000`).",
    )

    width: float = Field(
        default=3,
        gt=0,
        description="Line stroke width.",
    )

    opacity: float = Field(
        default=1.0,
        ge=0,
        le=1,
        description="Line opacity from 0 (transparent) to 1 (opaque).",
    )

    filters: list[AnyFilter] = Field(
        default_factory=list,
        description="Ordered list of filters applied to this signal.",
    )

    dash: DashStyle = Field(
        default=DashStyle.SOLID,
        description="Dash pattern for the line.",
    )

    marker: MarkerSymbol = Field(
        default=MarkerSymbol.NONE,
        description="Marker symbol drawn at each data point.",
    )


class Annotation(BaseModel):
    """A text label pinned to a specific data coordinate."""

    model_config = camel_case_dict

    x: float = Field(
        description="x-axis coordinate of the annotation anchor.",
    )

    y: float = Field(
        description="y-axis coordinate of the annotation anchor.",
    )

    text: str = Field(
        description="Annotation text content.",
    )


class VlineShape(BaseModel):
    """A vertical reference line at a fixed x value."""

    model_config = camel_case_dict

    type: Literal[ShapeType.VLINE] = Field(
        default=ShapeType.VLINE,
        description="Shape variant discriminator.",
    )

    x0: float = Field(
        description="X coordinate of the line.",
    )

    color: str = Field(
        pattern=HEX_COLOR_PATTERN,
        description="Stroke color as a 6-digit hex code (e.g. `#ff0000`).",
    )

    dash: DashStyle | None = Field(
        default=None,
        description="Dash pattern for the line. `None` uses a solid stroke.",
    )

    label: str = Field(
        default="",
        description="Short label displayed alongside the shape.",
    )


class HlineShape(BaseModel):
    """A horizontal reference line at a fixed y value."""

    model_config = camel_case_dict

    type: Literal[ShapeType.HLINE] = Field(
        default=ShapeType.HLINE,
        description="Shape variant discriminator.",
    )

    y0: float = Field(
        description="Y coordinate of the line.",
    )

    color: str = Field(
        pattern=HEX_COLOR_PATTERN,
        description="Stroke color as a 6-digit hex code (e.g. `#ff0000`).",
    )

    dash: DashStyle | None = Field(
        default=None,
        description="Dash pattern for the line. `None` uses a solid stroke.",
    )

    label: str = Field(
        default="",
        description="Short label displayed alongside the shape.",
    )


class RectShape(BaseModel):
    """A filled rectangle drawn as a reference region."""

    model_config = camel_case_dict

    type: Literal[ShapeType.RECT] = Field(
        default=ShapeType.RECT,
        description="Shape variant discriminator.",
    )

    x0: float = Field(
        description="Left x coordinate.",
    )

    x1: float = Field(
        description="Right x coordinate.",
    )

    y0: float = Field(
        description="Bottom y coordinate.",
    )

    y1: float = Field(
        description="Top y coordinate.",
    )

    color: str = Field(
        pattern=HEX_COLOR_PATTERN,
        description="Fill/stroke color as a 6-digit hex code (e.g. `#ff0000`).",
    )

    dash: DashStyle | None = Field(
        default=None,
        description="Dash pattern for the rectangle border. `None` uses a solid stroke.",
    )

    label: str = Field(
        default="",
        description="Short label displayed alongside the shape.",
    )

    @model_validator(mode="after")
    def validate_coords(self) -> Self:
        """Puts the corners in order."""
        if self.x0 >= self.x1:
            self.x0, self.x1 = (self.x1, self.x0)

        if self.y0 >= self.y1:
            self.y0, self.y1 = (self.y1, self.y0)

        return self


Shape = Annotated[
    VlineShape | HlineShape | RectShape,
    Field(discriminator="type"),
]


class PlotConfig(BaseModel):
    """Complete serialisable state of a trial-viewer plot."""

    model_config = camel_case_dict

    x_axis: XAxisConfig = Field(
        default_factory=XAxisConfig,
        description="X-axis signal selection and filter chain.",
    )

    y_axes: dict[str, YAxisConfig] = Field(
        default_factory=dict,
        description="Mapping of signal key to y-axis configuration.",
    )

    ref_frame: tuple[str | None, str | None] = Field(
        default=(None, None),
        description="Reference frame used to transform signal coordinates, as `(quaternion base, origin base)` (e.g. `('Bodies/B/quat', 'Bodies/B/xpos')`). Either half may be `None`: a quaternion alone only rotates, an origin alone only translates. Positions are translated to the origin then rotated; free vectors are only rotated. `(None, None)` is the world frame.",
    )

    grid: GridMode = Field(
        default=GridMode.ALL,
        description="Grid line visibility. Sets if the backing grid is visible with both major and minor ticks, major ticks only, or none at all.",
    )

    line_mode: LineMode = Field(
        default=LineMode.LINES_AND_MARKERS,
        description="Whether traces render as lines, markers, or both.",
    )

    interp: InterpMode = Field(
        default=InterpMode.LINEAR,
        description="Interpolation method drawn between data points.",
    )

    hover: HoverMode = Field(
        default=HoverMode.CLOSEST,
        description="Tooltip behavior on hover.",
    )

    title: str = Field(
        default="",
        description="Plot title displayed above the chart.",
    )

    x_axis_title: str = Field(
        default="",
        description="Label shown along the x-axis.",
    )

    y_axis_title: str = Field(
        default="",
        description="Label shown along the y-axis.",
    )

    show_spike: bool = Field(
        default=True,
        description="Whether to draw spike lines from the hovered point to each axis.",
    )

    legend_pos: LegendPos = Field(
        default=LegendPos.BOTTOM,
        description="Legend placement relative to the plot area.",
    )

    range_x: Annotated[tuple[float | None, float | None], Field()] | None = Field(
        default=None,
        description="Fixed x-axis range as `(min, max)`. `None` enables auto-range; either side may also be `None` to auto-range just that side.",
    )

    range_y: Annotated[tuple[float | None, float | None], Field()] | None = Field(
        default=None,
        description="Fixed y-axis range as `(min, max)`. `None` enables auto-range; either side may also be `None` to auto-range just that side.",
    )

    x_scale: ScaleType = Field(
        default=ScaleType.LINEAR,
        description="Scale type for the x-axis.",
    )

    y_scale: ScaleType = Field(
        default=ScaleType.LINEAR,
        description="Scale type for the y-axis.",
    )

    x_log_base: float | None = Field(
        default=None,
        gt=0,
        description="Logarithm base for the x-axis. Only used when `x_scale` is `log`.",
    )

    y_log_base: float | None = Field(
        default=None,
        gt=0,
        description="Logarithm base for the y-axis. Only used when `y_scale` is `log`.",
    )

    equal_aspect: bool = Field(
        default=False,
        description="Whether one unit is drawn the same length on the y-axis as on the x-axis, so a circle looks round. Needs both axes to have the same scale, and does nothing on a polar plot.",
    )

    plot_type: PlotType = Field(
        default=PlotType.CARTESIAN,
        description="Coordinate system used to render the plot.",
    )

    annotations: list[Annotation] = Field(
        default_factory=list,
        description="Text annotations pinned to data coordinates.",
    )

    shapes: list[Shape] = Field(
        default_factory=list,
        description="Geometric reference shapes drawn over the plot.",
    )

    display_unit_system: DisplayUnitSystem | None = Field(
        default=None,
        description="When set, telemetry values are converted from their logged units to this unit system before being returned. Only columns whose metadata carries a concrete `unit` key (or a `dimension` key resolvable against the target system) are converted; all others pass through unchanged.",
    )

    max_points: int | None = Field(
        default=None,
        gt=0,
        description="Maximum number of data points per trace returned by the server. When the raw data exceeds this limit the server downsamples using uniform time-domain buckets (equal coverage across the time range regardless of variable timestep). `None` disables downsampling and returns all points.",
    )

    def to_trendify_script(self, labs: LabFunctions | None = None) -> str:
        """Renders this plot as a Python function, `<title>_records(trial)`, that takes a `TrialData` and returns its Trendify records. Its format, lines, shapes and notes come only with the first trial (`trial.is_first`), so a job that plots every trial draws them once.

        It is a snippet to paste into a `post_process.py` that has `import mujoco_mojo as mojo` and `import trendify`, so it is only the function, with no imports, and reaches Mojo through `mojo`. It reads the trial's telemetry and column metadata, applies the plot's display unit system, reference frame and filters with the MojoDataFrame methods that do the same, and returns a `Format2D` for the axes with a `Trace2D` for each signal and an `AxLine`, `Shape2D` or `Annotation2D` for each shape and note. What Trendify cannot draw (a logarithm in a base other than 10) is noted in a comment.

        A plot that reads a Signal Lab output needs the lab's function, which `labs` holds (`lab_functions` of the labs `labs_used` names). The functions are written ahead of the plot's, which runs the labs on the trial's `df` first. A lab that has none, because it is not saved or has a node a script cannot do, is noted in a comment with why.

        Args:
            labs: The functions of the saved Signal Labs the plot reads.

        Returns:
            The function's source, with the functions of the labs before it.

        """
        from .plot_script import render_trendify_script

        return render_trendify_script(self, labs)

    @field_validator("ref_frame", mode="before")
    @classmethod
    def validate_ref_frame(cls, v: Any) -> Any:
        """Reads a missing reference frame as no frame."""
        # profiles and links saved before the frame became a pair store null for world
        return (None, None) if v is None else v

    @model_validator(mode="after")
    def validate_ranges(self) -> Self:
        """Checks the axis ranges."""
        if (
            self.range_x is not None
            and self.range_x[0] is not None
            and self.range_x[1] is not None
            and self.range_x[0] >= self.range_x[1]
        ):
            self.range_x = self.range_x[1], self.range_x[0]

        if (
            self.range_y is not None
            and self.range_y[0] is not None
            and self.range_y[1] is not None
            and self.range_y[0] >= self.range_y[1]
        ):
            self.range_y = self.range_y[1], self.range_y[0]

        if self.x_scale == ScaleType.LOG and self.x_log_base is None:
            raise ValueError("x_log_base is required when x_scale is log")

        if self.y_scale == ScaleType.LOG and self.y_log_base is None:
            raise ValueError("y_log_base is required when y_scale is log")

        if self.x_log_base == 1:
            raise ValueError("x_log_base must not be 1")

        if self.y_log_base == 1:
            raise ValueError("y_log_base must not be 1")

        return self


class PlotProfileTab(BaseModel):
    """One tab's worth of plot state inside a saved profile."""

    model_config = camel_case_dict

    config: PlotConfig = Field(
        default_factory=PlotConfig,
        description="The tab's plot configuration.",
    )


class VersusState(BaseModel):
    """What versus mode is set to: which other trials are drawn behind the open one. A saved profile carries it, and so does SensAI's view of the trial viewer."""

    model_config = camel_case_dict

    vs_enabled: bool = Field(
        default=False,
        description="Whether comparison traces from other trials are shown.",
    )

    vs_range: tuple[int, int] | None = Field(
        default=(0, 10),
        description="Trial number range for comparison traces as `(first, last)`, or null for no range (only the pinned trials).",
    )

    vs_pinned: list[int] = Field(
        default_factory=list,
        description="Explicitly pinned trial numbers included in VS comparison regardless of `vs_range`. Stored as raw trial numbers (integers). Union with the range-selected trials when building the comparison set.",
    )

    @field_validator("vs_range", mode="after")
    @classmethod
    def _ordered_range(cls, value: tuple[int, int] | None) -> tuple[int, int] | None:
        return None if value is None else (min(value), max(value))

    @field_validator("vs_pinned", mode="after")
    @classmethod
    def _sorted_unique_pins(cls, value: list[int]) -> list[int]:
        return sorted(set(value))


class PlotProfile(VersusState):
    """A saved profile: the full set of open plot tabs, and the versus mode it was saved with.

    Replaces the old profile format (a single bare `PlotConfig` per saved
    file) - see `routers/mosaic.py`'s `get_profile`/`save_profile` for how a
    legacy single-config file is transparently read as a one-tab profile.
    """

    version: Literal[2] = 2
    """The version of the profile's file format."""

    tabs: list[PlotProfileTab] = Field(
        min_length=1,
        description="Every open plot tab, in tab-strip order.",
    )

    active_tab_index: int = Field(
        default=0,
        ge=0,
        description="Index into `tabs` of the tab that should be active when the profile is loaded.",
    )
