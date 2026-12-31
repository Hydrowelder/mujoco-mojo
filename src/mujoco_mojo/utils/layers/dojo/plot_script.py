# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""The Python function that draws a Dojo plot as Trendify records, which `PlotConfig.to_trendify_script` renders from the template in `mujoco_mojo.templates`. It is a snippet to paste into a `post_process.py` that has `import mujoco_mojo as mojo` and `import trendify`, so it is only the function and reaches Mojo through `mojo`. It takes a trial's telemetry and applies what the Dojo does to the data (units, reference frame, filters) with the MojoDataFrame methods that do the same."""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping, Sequence
from functools import cache
from importlib.resources import files
from pathlib import Path
from typing import Any

from jinja2 import Environment, StrictUndefined, select_autoescape

from mujoco_mojo.utils.filters.filters import (
    AnyFilter,
    BaseFilter,
    RotationFilter,
)

from . import lab_run
from .lab_script import LabFunctions, call_statement, lab_functions, labs_read
from .plot_config import (
    Annotation,
    DashStyle,
    GridMode,
    HlineShape,
    InterpMode,
    LegendPos,
    LineMode,
    MarkerSymbol,
    PlotConfig,
    PlotType,
    RectShape,
    ScaleType,
    VlineShape,
    YAxisConfig,
)
from .script_source import LINE_WIDTH, literal
from .script_source import nest as _nest

__all__ = ["labs_used", "render_trendify_script", "render_with_saved_labs"]

TEMPLATE = "plot_records.py.jinja"

# the indent of a record in the list that only one trial adds
ONCE_INDENT = 12

SIGNAL_MARKER_SIZE = 6

# a line across the plot, and a rectangle: its edge, how far behind the signals it sits, the Dojo's light tint of its color as an alpha channel, and the size of its label
SHAPE_LINE_WIDTH = 2
RECT_EDGE_WIDTH = 1
RECT_ZORDER = -0.5
RECT_FILL_ALPHA = "26"
RECT_LABEL_SIZE = 8

# a note's text sits this far above its point, in a box of this color
NOTE_OFFSET = (0, 18)
NOTE_BACKGROUND = "white"

# the most columns a bottom legend is laid out in
LEGEND_COLUMNS = 4


@cache
def _environment() -> Environment:
    return Environment(
        undefined=StrictUndefined,
        trim_blocks=True,
        lstrip_blocks=True,
        keep_trailing_newline=True,
        # HTML and XML only. what is rendered here is Python source, which escaping would break
        autoescape=select_autoescape(default_for_string=False),
    )


def tag_of(title: str) -> str:
    """The tag a plot's records are given: its title as a file name, or `plot` for a plot with none."""
    return re.sub(r"[^a-z0-9]+", "_", title.lower()).strip("_") or "plot"


def line_mode(y: YAxisConfig, mode: LineMode) -> tuple[bool, bool]:
    """Whether a signal draws a line and whether it draws markers, which the Dojo works out from the plot's mode and the signal's marker: a marker of `none` takes the markers out of whatever the mode is."""
    has_marker = y.marker != MarkerSymbol.NONE
    return (
        mode in (LineMode.LINES, LineMode.LINES_AND_MARKERS),
        has_marker and mode in (LineMode.MARKERS, LineMode.LINES_AND_MARKERS),
    )


def plot_frame(config: PlotConfig) -> RotationFilter | None:
    """The one rotation into the plot's reference frame that its signals share, or `None` for a plot in the world frame."""
    quat, origin = config.ref_frame
    if not (quat or origin):
        return None
    return RotationFilter(quat_col=quat, origin_col=origin, invert=True)


def with_frame(
    filters: Sequence[AnyFilter], frame: RotationFilter | None
) -> list[AnyFilter]:
    """The filters of a signal that are switched on, with `frame` put first when the stack has no rotation of its own. The Dojo's page puts it in each stack as the frame is chosen, so a config it sent has it already, and one SensAI edited may not."""
    active = [f for f in filters if f.enabled]
    if frame is not None:
        active = [frame if f == frame else f for f in active]
        if not any(isinstance(f, RotationFilter) for f in active):
            active.insert(0, frame)
    return active


def note_text(text: str) -> str:
    """A note's text, where a line break the Dojo's plot reads as `<br>` is a newline in Trendify."""
    return re.sub(r"<br\s*/?>", "\n", text, flags=re.IGNORECASE)


# a name and its arguments, or just a name where it is a variable
type Call = tuple[str, list[str] | None]

FRAME_VARIABLE = "frame"


def _filter_call(f: BaseFilter, frame: BaseFilter | None) -> Call:
    """The call that makes `f`, with only what is not its default (which may be a `None` where the default is not), or the frame's variable."""
    if f is frame:
        return FRAME_VARIABLE, None
    values = f.model_dump(
        mode="json", by_alias=False, exclude={"type", "enabled"}, exclude_defaults=True
    )
    return f"mojo.utils.filters.{type(f).__name__}", [
        f"{key}={literal(v)}" for key, v in values.items()
    ]


def _flat(call: Call) -> str:
    name, args = call
    return name if args is None else f"{name}({', '.join(args)})"


def _wrapped(call: Call, indent: int, prefix: str = "") -> str:
    name, args = call
    return name if args is None else _nest(name, args, indent, prefix)


def columns_needed(col: str, filters: Sequence[BaseFilter]) -> list[str]:
    """`col` and every other column its filters read."""
    return [col, *(read for f in filters for read in f.columns_read(col))]


def _unique(items: list[str]) -> list[str]:
    return list(dict.fromkeys(items))


def _function_name(title: str) -> str:
    """The name of the function: the title's tag and `_records`, so many plots pasted into one file do not share a name."""
    tag = tag_of(title)
    return f"{'plot_' if tag[0].isdigit() else ''}{tag}_records"


def _quoted_title(title: str) -> str:
    """The title for a docstring: in quotes, on one line, with nothing that could end the docstring."""
    flat = " ".join(title.replace('"', "'").replace("\\", "/").split())
    return f' "{flat}"' if flat else ""


def _stack_line(
    indent: int, col: str, filters: Sequence[BaseFilter], frame: BaseFilter | None
) -> str:
    """One column's entry in the filter map: on a line when it fits, else one filter to a line, each wrapped itself when it must be."""
    pad = " " * indent
    calls = [_filter_call(f, frame) for f in filters]
    flat = f"{pad}{literal(col)}: [{', '.join(_flat(c) for c in calls)}],"
    if len(flat) <= LINE_WIDTH:
        return flat
    inner = "".join(f"{pad}    {_wrapped(c, indent + 4)},\n" for c in calls)
    return f"{pad}{literal(col)}: [\n{inner}{pad}],"


def _filtered(
    stacks: Mapping[str, Sequence[BaseFilter]],
    frame: BaseFilter | None,
    prefix: str,
    *,
    time_too: bool = False,
) -> str:
    """The expression for the frame with each column's filters applied, on one line when it fits after `prefix`."""
    extras = ["omit_time=False"] if time_too else []
    extras.append("column_metadata=column_metadata")
    entries = ", ".join(
        f"{literal(col)}: [{', '.join(_flat(_filter_call(f, frame)) for f in filters)}]"
        for col, filters in stacks.items()
    )
    flat = f"df.mojo.with_filter_map({', '.join([f'{{{entries}}}', *extras])})"
    if len(prefix) + len(flat) <= LINE_WIDTH:
        return flat
    lines = "\n".join(_stack_line(12, col, f, frame) for col, f in stacks.items())
    tail = "".join(f"        {extra},\n" for extra in extras)
    return f"df.mojo.with_filter_map(\n        {{\n{lines}\n        }},\n{tail}    )"


def _pen_parts(
    color: str,
    *,
    size: float | None = None,
    alpha: float | None = None,
    dash: DashStyle | None = None,
    label: str | None = None,
    no_line: bool = False,
) -> list[str]:
    """The arguments of a `trendify.Pen`, only those that differ from a pen's own defaults."""
    parts = [f"color={literal(color)}"]
    # floats, since a default width is an int and the same plot should read the same however it arrived
    if size is not None:
        parts.append(f"size={literal(float(size))}")
    if alpha is not None and alpha != 1:
        parts.append(f"alpha={literal(float(alpha))}")
    if no_line:
        parts.append("linestyle=None")
    elif dash is not None and dash != DashStyle.SOLID:
        parts.append(f"linestyle={literal(dash.matplotlib_linestyle)}")
    if label:
        parts.append(f"label={literal(label)}")
    return parts


def _signal(
    col: str, y: YAxisConfig, mode: LineMode, interp: InterpMode
) -> dict[str, str] | None:
    """A signal as the calls that draw its line, or `None` when the Dojo draws nothing for it."""
    line, markers = line_mode(y, mode)
    if not (line or markers):
        return None
    pen = _pen_parts(
        y.color,
        size=y.width,
        alpha=y.opacity,
        dash=y.dash,
        label=y.label or col,
        no_line=not line,
    )
    marker = ""
    if markers:
        parts = [
            f"symbol={literal(y.marker.matplotlib_symbol)}",
            f"size={SIGNAL_MARKER_SIZE}",
            f"color={literal(y.color)}",
        ]
        if y.opacity != 1:
            parts.append(f"alpha={literal(float(y.opacity))}")
        marker = _nest("trendify.Marker", parts, 12, prefix="marker=")
    return {
        "column": literal(col),
        # the Dojo's line shapes are trendify's, by the same names
        "interp": f"trendify.InterpMode.{interp.name}"
        if interp != InterpMode.LINEAR
        else "",
        "pen": _nest("trendify.Pen", pen, 12, prefix="pen="),
        "marker": marker,
    }


def _grid(mode: GridMode) -> str | None:
    if mode == GridMode.ALL:
        return "trendify.Grid.from_theme(trendify.GridTheme.MATLAB)"
    if mode == GridMode.MAJOR:
        return "trendify.Grid(major=trendify.GridAxis(show=True))"
    return None


def _legend(position: LegendPos, signals: int, *, polar: bool) -> str:
    """The legend where the plot has it: beside the plot, below it, or not at all."""
    # a polar plot has angle labels around it, which the legend keeps clear of
    if position == LegendPos.HIDDEN:
        parts = ["visible=False"]
    elif position == LegendPos.RIGHT:
        anchor = (1.12 if polar else 1.02, 0.5)
        parts = [
            "loc=trendify.LegendLocation.CENTER_LEFT",
            f"bbox_to_anchor={literal(anchor)}",
        ]
    else:
        anchor = (0.5, -0.2 if polar else -0.15)
        parts = [
            "loc=trendify.LegendLocation.UPPER_CENTER",
            f"bbox_to_anchor={literal(anchor)}",
        ]
        columns = min(max(signals, 1), LEGEND_COLUMNS)
        if columns != 1:
            parts.append(f"ncol={columns}")
    return _nest("trendify.Legend", parts, ONCE_INDENT + 4, prefix="legend=")


def _record(name: str, plain: Sequence[str], pen: Sequence[str]) -> str:
    """A record's call, at the indent of the list it is in, with its pen wrapped only when the call has to be."""
    inner = ONCE_INDENT + 4
    flat = _nest(
        name, [*plain, f"pen={_nest('trendify.Pen', pen, inner)}"], ONCE_INDENT
    )
    if "\n" not in flat:
        return flat
    wrapped = f"pen={_nest('trendify.Pen', pen, inner, 'pen=')}"
    return _nest(name, [*plain, wrapped], ONCE_INDENT)


def _text(x: float, y: float, text: str, extra: Sequence[str]) -> str:
    """A `trendify.Annotation2D` with `text` at a point."""
    lines = note_text(text)
    return _nest(
        "trendify.Annotation2D",
        [
            "tags=tags",
            f"x={literal(x)}",
            f"y={literal(y)}",
            f"text={literal(lines)}",
            *extra,
        ],
        ONCE_INDENT,
    )


def _shape(shape: VlineShape | HlineShape | RectShape) -> list[str]:
    """The records that draw a shape as the Dojo does: a line two wide, or a lightly filled rectangle behind the signals with its label at its top left corner."""
    dash = shape.dash or DashStyle.SOLID
    if isinstance(shape, RectShape):
        corners = [
            f"{k}={literal(getattr(shape, k))}" for k in ("x0", "x1", "y0", "y1")
        ]
        pen = [
            *_pen_parts(shape.color, size=RECT_EDGE_WIDTH, dash=dash),
            f"zorder={RECT_ZORDER}",
        ]
        records = [
            _nest(
                "trendify.Shape2D",
                [
                    "tags=tags",
                    f"shape={_nest('trendify.Rectangle', corners, ONCE_INDENT + 4, 'shape=')}",
                    f"pen={_nest('trendify.Pen', pen, ONCE_INDENT + 4, 'pen=')}",
                    # the Dojo's light tint of the shape's color, as its alpha channel
                    f"fill=trendify.FillStyle(color={literal(shape.color + RECT_FILL_ALPHA)})",
                ],
                ONCE_INDENT,
            )
        ]
        if shape.label:
            placed = [
                f"color={literal(shape.color)}",
                f"font_size={RECT_LABEL_SIZE}",
                'ha="left"',
            ]
            records.append(_text(shape.x0, shape.y1, shape.label, placed))
        return records

    vertical = isinstance(shape, VlineShape)
    value = shape.x0 if isinstance(shape, VlineShape) else shape.y0
    return [
        _record(
            "trendify.AxLine",
            [
                "tags=tags",
                f"value={literal(value)}",
                f"orientation=trendify.LineOrientation.{'VERTICAL' if vertical else 'HORIZONTAL'}",
            ],
            _pen_parts(
                shape.color, size=SHAPE_LINE_WIDTH, dash=dash, label=shape.label
            ),
        )
    ]


def _annotation(note: Annotation) -> str:
    """A note as the Dojo draws it: its text in a box above the point, with an arrow down to it."""
    boxed = [
        f"offset={literal(NOTE_OFFSET)}",
        "arrow=True",
        f"background_color={literal(NOTE_BACKGROUND)}",
    ]
    return _text(note.x, note.y, note.text, boxed)


def _log_note(axis: str, scale: ScaleType, base: float | None) -> str | None:
    if scale == ScaleType.LOG and base not in (None, 10):
        return f"the base {base:g} logarithm of the {axis}-axis, which is base 10"
    return None


def _unit_stmt(system: str) -> str:
    """The statement that converts the frame to the display unit system, wrapped the way a formatter would."""
    flat = f"df = df.mojo.with_unit_system(mojo.stochas.UnitSystem.{system}(), column_metadata=column_metadata)"
    if 4 + len(flat) <= LINE_WIDTH:
        return flat
    return (
        "df = df.mojo.with_unit_system(\n"
        f"        mojo.stochas.UnitSystem.{system}(), column_metadata=column_metadata\n"
        "    )"
    )


def _signature(name: str) -> str:
    """The `def` line, wrapped the way a formatter would. Every function takes the trial alone, whatever its plot reads, so each pasted one is called alike."""
    params = ["trial: mojo.utils.post_processing.TrialData"]
    flat = f"def {name}({', '.join(params)}) -> trendify.RecordList"
    if len(flat) + 1 <= LINE_WIDTH:
        return flat
    one_line = ", ".join(params)
    if len(one_line) + 4 <= LINE_WIDTH:
        return f"def {name}(\n    {one_line}\n) -> trendify.RecordList"
    inner = "".join(f"    {param},\n" for param in params)
    return f"def {name}(\n{inner}) -> trendify.RecordList"


def _reads(name: str, statements: Sequence[str]) -> bool:
    """Whether any statement uses the variable `name`."""
    pattern = re.compile(rf"\b{name}\b")
    return any(pattern.search(statement) for statement in statements)


def _lab_name(column: str) -> str | None:
    read = lab_run.split_lab_column(column)
    return read[0] if read else None


def _lab_note(column: str, labs: LabFunctions | None) -> str:
    """Why a lab's output is not in `df`: the lab was not given, or it could not be written."""
    note = f"`{column}`, a Signal Lab output that is not in `df`"
    reason = labs.refused.get(_lab_name(column) or "") if labs else None
    return f"{note} ({reason})" if reason else note


def labs_used(config: PlotConfig) -> list[str]:
    """The labs whose outputs the plot reads, which `render_trendify_script` needs the functions of."""
    columns = columns_needed(config.x_axis.col, config.x_axis.filters)
    for col, y in config.y_axes.items():
        columns.extend(columns_needed(col, y.filters))
    return labs_read(c for c in columns if c.startswith("Lab/"))


def _context(config: PlotConfig, labs: LabFunctions | None = None) -> dict[str, Any]:
    """Everything the template fills in, worked out from the config."""
    x_col = config.x_axis.col
    x_filters = [f for f in config.x_axis.filters if f.enabled]
    # one rotation into the plot's frame, which every signal without a rotation of its own shares
    frame = plot_frame(config)

    signals: list[dict[str, str]] = []
    stacks: dict[str, list[AnyFilter]] = {}
    needed = columns_needed(x_col, x_filters)
    for col, y in config.y_axes.items():
        drawn = _signal(col, y, config.line_mode, config.interp)
        if drawn is None:
            continue
        stack = with_frame(y.filters, frame)
        signals.append(drawn)
        needed.extend(columns_needed(col, stack))
        if stack:
            stacks[col] = stack

    unit_system = config.display_unit_system

    lab = [c for c in _unique(needed) if c.startswith("Lab/")]
    # a lab with a function is run first, so its outputs are in `df`; the others are noted
    written = labs.written if labs else []
    lab_calls = [call_statement(name) for name in labs_read(lab) if name in written]
    polar = config.plot_type == PlotType.POLAR
    notes = [
        note
        for note in (
            None if polar else _log_note("x", config.x_scale, config.x_log_base),
            None if polar else _log_note("y", config.y_scale, config.y_log_base),
            *(_lab_note(c, labs) for c in lab if _lab_name(c) not in written),
        )
        if note
    ]

    format_args = ["tags=tags"]
    if config.title:
        format_args.append(f"title_ax={literal(config.title)}")
    format_args.append(f"label_x={literal(config.x_axis_title or x_col)}")
    if config.y_axis_title:
        format_args.append(f"label_y={literal(config.y_axis_title)}")
    if polar:
        # the Dojo's polar plot reads x as degrees, and has no fixed ranges or log axes
        format_args.append("plot_type=trendify.PlotType.POLAR")
        format_args.append("angle_unit=trendify.AngleUnit.DEGREES")
    else:
        if config.range_x is not None:
            format_args.append(f"lim_x={literal(config.range_x)}")
        if config.range_y is not None:
            format_args.append(f"lim_y={literal(config.range_y)}")
        if config.x_scale == ScaleType.LOG:
            format_args.append("scale_x=trendify.AxisScale.LOG")
        if config.y_scale == ScaleType.LOG:
            format_args.append("scale_y=trendify.AxisScale.LOG")
        # Trendify refuses it between axes of different scales
        if config.equal_aspect and config.x_scale == config.y_scale:
            format_args.append("equal_aspect=True")
    if (grid := _grid(config.grid)) is not None:
        format_args.append(f"grid={grid}")
    format_args.append(
        f"legend={_legend(config.legend_pos, len(signals), polar=polar)}"
    )

    x_expr = f"df[{literal(x_col)}]"
    if x_filters:
        x_expr = (
            _filtered({x_col: x_filters}, None, "    x = ", time_too=True)
            + f"[{literal(x_col)}]"
        )
    name = _function_name(config.title)
    used_frame = any(f is frame for stack in stacks.values() for f in stack)
    frame_stmt = ""
    if frame is not None and used_frame:
        frame_call = _wrapped(_filter_call(frame, None), 4, f"{FRAME_VARIABLE} = ")
        frame_stmt = f"{FRAME_VARIABLE} = {frame_call}"
    unit_stmt = _unit_stmt(unit_system.value) if unit_system else ""
    filter_call = _filtered(stacks, frame, "    df = ") if stacks else ""
    body = [*lab_calls, unit_stmt, frame_stmt, filter_call, x_expr if signals else ""]
    return {
        "signature": _signature(name),
        "title_text": _quoted_title(config.title),
        "tag": literal(tag_of(config.title)),
        # a name is taken from the trial only when a statement reads it
        "reads_df": _reads("df", body),
        "reads_metadata": _reads("column_metadata", body),
        "lab_calls": lab_calls,
        "unit_stmt": unit_stmt,
        "x_expr": x_expr,
        "frame_stmt": frame_stmt,
        "filter_call": filter_call,
        "notes": notes,
        "format_args": format_args,
        "signals": signals,
        "shapes": [record for shape in config.shapes for record in _shape(shape)],
        "annotations": [_annotation(a) for a in config.annotations],
    }


def render_with_saved_labs(config: PlotConfig, resolve: Callable[[str], Path]) -> str:
    """`render_trendify_script` with the functions of the saved labs the plot reads, found with `resolve`."""
    used = labs_used(config)
    return config.to_trendify_script(lab_functions(used, resolve) if used else None)


def render_trendify_script(config: PlotConfig, labs: LabFunctions | None = None) -> str:
    """The source of a Python function, `<title>_records(trial)`, that takes a `TrialData` and returns the Trendify records of this plot: a `Trace2D` for each signal and, only for the first trial (`trial.is_first`), the `Format2D` of its axes and its reference lines, rectangles and notes, since those belong to the plot and not to each trial. It applies the plot's display unit system, reference frame and filters to `trial.df` with the MojoDataFrame methods that do the same. With `labs` (see `labs_used` and `lab_functions`), the functions of the Signal Labs the plot reads come first and the plot's function calls them before anything else. It has no imports: it is meant to be pasted into a `post_process.py`, many to a file, that has `import mujoco_mojo as mojo` and `import trendify`."""
    source = (
        files("mujoco_mojo.templates").joinpath(TEMPLATE).read_text(encoding="utf-8")
    )
    context = _context(config, labs)
    function = _environment().from_string(source).render(**context)
    if labs and context["lab_calls"]:
        return f"{labs.source}\n\n{function}"
    return function
