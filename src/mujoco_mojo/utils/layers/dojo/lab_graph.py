# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""The Signal Lab's graph, in the JSON a lab is saved as, which is the shape of a LiteGraph graph.

`LabGraph`, `LabNode` and `LabLink` describe its structure. `NODE_TYPES` describes each node: the inputs it has, the settings it accepts and how it is drawn. The Lab's editor builds its nodes from this (`editor_catalog`), so a new node needs nothing of its own in the browser.
"""

from __future__ import annotations

from collections.abc import Mapping
from enum import Enum
from types import UnionType
from typing import Annotated, Any, Literal, Self, Union, get_args, get_origin

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    RootModel,
    field_validator,
    model_validator,
)
from pydantic_core import PydanticUndefined, to_jsonable_python

from mujoco_mojo.utils.filters import filters
from mujoco_mojo.utils.filters.expression import INPUT_NAMES
from mujoco_mojo.utils.signal_metadata import ColumnMetadata

__all__ = [
    "LEGACY_NODE_TYPES",
    "NODE_TYPES",
    "LabGraph",
    "LabInput",
    "LabLink",
    "LabNode",
    "LabOutput",
    "NodeType",
    "Widget",
    "editor_catalog",
    "is_bypassed",
    "node_catalog",
]

# fields are documented by their docstrings, which is where SensAI reads them from
_OPEN = ConfigDict(extra="allow", use_attribute_docstrings=True)
_CLOSED = ConfigDict(extra="forbid", use_attribute_docstrings=True)


class LabInput(BaseModel):
    """An input slot of a node, and the link that feeds it."""

    model_config = _OPEN

    name: str = Field(default="")
    """The slot's name, such as `signal` or `wrt`."""

    type: str | int = Field(default="series")
    """What the slot carries."""

    link: int | None = Field(default=None)
    """The id of the link that feeds the slot, or None when nothing does."""

    label: str | None = Field(default=None, exclude_if=lambda label: label is None)
    """What the user renamed the slot to. An Expression node's input goes by it too."""


class LabOutput(BaseModel):
    """An output slot of a node, and the links that leave it."""

    model_config = _OPEN

    name: str = Field(default="")
    """The slot's name."""

    type: str | int = Field(default="series")
    """What the slot carries."""

    links: list[int] | None = Field(default=None)
    """The ids of the links that leave the slot."""


class LabNode(BaseModel):
    """One node. Fields that only the editor reads are kept as they are."""

    model_config = _OPEN

    id: int
    """The node's number, unique in its graph."""

    type: str
    """The node's type, `Category/name`."""

    pos: list[float] = Field(default_factory=lambda: [0.0, 0.0])
    """Where the node is on the canvas, `[x, y]`."""

    size: list[float] = Field(default_factory=lambda: [200.0, 55.0])
    """The node's `[width, height]`."""

    inputs: list[LabInput] = Field(default_factory=list)
    """The input slots, in order."""

    outputs: list[LabOutput] = Field(default_factory=list)
    """The output slots, in order."""

    properties: dict[str, Any] = Field(default_factory=dict)
    """The node's settings, as the model of its `NodeType` describes them."""

    flags: dict[str, Any] = Field(default_factory=dict)
    """Marks on the node, such as `collapsed` and `bypass`."""

    @property
    def bypassed(self) -> bool:
        """Whether the node is out of the way, handing its first input straight on."""
        return is_bypassed(self.kind, self.flags)

    @field_validator("pos", "size", mode="before")
    @classmethod
    def _pair_from_typed_array(cls, value: Any) -> Any:
        # a lab saved from a typed array holds these as {"0": x, "1": y}
        if isinstance(value, dict):
            return [value[key] for key in sorted(value, key=int)]
        return value

    @property
    def kind(self) -> str:
        """The node type without its menu category, such as `low_pass`."""
        return self.type.split("/")[-1]


class LabLink(
    RootModel[tuple[int, int, int, int, int, str | int]],
):
    """A link, saved as `[id, from_node, from_slot, to_node, to_slot, type]`."""

    @property
    def id(self) -> int:
        """The id of the link."""
        return self.root[0]

    @property
    def origin(self) -> int:
        """The id of the node it starts at."""
        return self.root[1]

    @property
    def origin_slot(self) -> int:
        """The output slot it starts at."""
        return self.root[2]

    @property
    def target(self) -> int:
        """The id of the node it ends at."""
        return self.root[3]

    @property
    def target_slot(self) -> int:
        """The input slot it ends at."""
        return self.root[4]


class LabGraph(BaseModel):
    """A whole lab. A link to a node or slot that does not exist is refused."""

    model_config = _OPEN

    last_node_id: int = Field(default=0)
    """The highest node id used so far."""

    last_link_id: int = Field(default=0)
    """The highest link id used so far."""

    nodes: list[LabNode] = Field(default_factory=list)
    """Every node of the lab."""

    links: list[LabLink] = Field(default_factory=list)
    """Every connection between two nodes."""

    @model_validator(mode="after")
    def _links_join_real_slots(self) -> Self:
        by_id = {node.id: node for node in self.nodes}
        if len(by_id) != len(self.nodes):
            raise ValueError("Two nodes have the same id.")
        for link in self.links:
            origin = by_id.get(link.origin)
            target = by_id.get(link.target)
            if origin is None or target is None:
                raise ValueError(f"Link {link.id} joins a node that does not exist.")
            # a node written without its slots (by hand, or by an older lab) is taken as is
            if origin.outputs and not 0 <= link.origin_slot < len(origin.outputs):
                raise ValueError(f"Link {link.id} leaves a slot that does not exist.")
            if target.inputs and not 0 <= link.target_slot < len(target.inputs):
                raise ValueError(f"Link {link.id} enters a slot that does not exist.")
        return self

    def node(self, node_id: int) -> LabNode | None:
        """The node with the id, if there is one."""
        return next((n for n in self.nodes if n.id == node_id), None)

    def link(self, link_id: int) -> LabLink | None:
        """The link with the id, if there is one."""
        return next((link for link in self.links if link.id == link_id), None)


class NoSettings(BaseModel):
    """A node with nothing to set."""

    model_config = _CLOSED


class SignalInSettings(BaseModel):
    """What a Signal In node reads."""

    model_config = _CLOSED

    column: str = Field(default="time")
    """The exact name of the signal this node reads."""


class SignalOutSettings(ColumnMetadata):
    """What a Signal Out node names its signal, and the metadata it gives it."""

    label: str = Field(default="")
    """The name of the new signal, which must not contain `/`."""


class NoteSettings(BaseModel):
    """What a Note says."""

    model_config = _CLOSED

    text: str = Field(default="")
    """What this part of the lab is for or how it works, in plain sentences. It changes nothing."""


class ConstantSettings(BaseModel):
    """The number a Constant node gives."""

    model_config = _CLOSED

    value: float = Field(default=0.0)
    """The value of every sample."""


class VariableSettings(BaseModel):
    """The value of the trial a Variable node gives."""

    model_config = _CLOSED

    name: str = Field(default="Trial/number")
    """`Trial/number`, `Named/<name>` or `Metric/<name>`."""


class OverTimeSettings(BaseModel):
    """What an Over Time node takes of its signal."""

    model_config = _CLOSED

    statistic: Literal[
        "mean",
        "median",
        "min",
        "max",
        "standard_deviation",
        "mode",
        "first",
        "last",
    ] = Field(default="mean")
    """What to take of the signal over the whole trial."""


class AcrossSignalsSettings(BaseModel):
    """What an Across Signals node takes of its inputs."""

    model_config = _CLOSED

    statistic: Literal[
        "mean", "sum", "median", "min", "max", "standard_deviation", "norm"
    ] = Field(default="mean")
    """What to take of the inputs at each time step. `norm` is the length of the vector they make."""


class FftSettings(BaseModel):
    """How an FFT node finds the frequencies of its signal."""

    model_config = _CLOSED

    window: Literal["hann", "hamming", "blackman", "none"] = Field(default="hann")
    """The taper put on the signal first, so that its cut ends do not smear the peaks."""

    remove_mean: bool = Field(default=True)
    """Takes the mean off first, so that a constant offset does not hide the low frequencies."""


class InspectorSettings(BaseModel):
    """How an Inspector node draws what is wired to it."""

    model_config = _CLOSED

    title: str = Field(default="")
    """A title over the plot."""

    show_legend: bool = Field(default=True)
    """Whether each line is named."""

    style: Literal["lines", "points", "both"] = Field(default="lines")
    """How each signal is drawn."""

    x_min: float | None = Field(default=None)
    """The left edge of the plot, or None to fit the data."""

    x_max: float | None = Field(default=None)
    """The right edge of the plot, or None to fit the data."""

    y_min: float | None = Field(default=None)
    """The bottom of the plot, or None to fit the data."""

    y_max: float | None = Field(default=None)
    """The top of the plot, or None to fit the data."""

    log_x: bool = Field(default=False)
    """Whether x is on a log scale."""

    log_y: bool = Field(default=False)
    """Whether y is on a log scale."""


class CompareSettings(BaseModel):
    """How a Compare node compares its two inputs."""

    model_config = _CLOSED

    operator: Literal["gt", "gte", "lt", "lte", "eq", "neq"] = Field(default="gt")
    """How a is compared with b: gt (>), gte (>=), lt (<), lte (<=), eq (==) or neq (!=)."""


class LogicSettings(BaseModel):
    """How a Logic node joins its inputs."""

    model_config = _CLOSED

    operator: Literal["and", "or", "xor"] = Field(default="and")
    """`and` is true where every input is, `or` where any is, and `xor` where an odd number are."""


class MatchSettings(BaseModel):
    """Which values a Match node looks for in its selector, and what it gives where there is none."""

    model_config = _CLOSED

    cases: str = Field(default="0, 1")
    """The values to look for, separated by commas. The first goes with the first signal after the selector, the second with the next, and so on, such as `0, 1, 2`."""

    otherwise: float | None = Field(default=None)
    """What it gives where the selector matches no case. Missing when not set."""


class TimingSettings(BaseModel):
    """What a Timing node makes of when its signal is true."""

    model_config = _CLOSED

    mode: Literal["latch", "held", "edge"] = Field(default="latch")
    """`latch`: true from the first time the signal is. `held`: true once it has been true for `seconds`. `edge`: true only on the sample where it turns true."""

    seconds: float = Field(default=0.0, ge=0)
    """How long the signal has to stay true, for `held`."""


class ExpressionSettings(BaseModel):
    """What an Expression node works out."""

    model_config = _CLOSED

    expression: str = Field(default="a")
    """Math over the inputs, named a, b, c, d, f and so on in order (not e) and by any new name the user gave one, and t for time, such as `sqrt(a^2 + b^2) / c`. It takes + - * / % ^, one comparison at a time, pi, e and functions such as sin, sqrt, abs, min and max."""


def _choices(annotation: Any) -> tuple[str, ...]:
    """The values a `Literal` or enum annotation allows, looking through `Optional` and `Annotated`."""
    if get_origin(annotation) is Literal:
        return tuple(str(value) for value in get_args(annotation))
    if isinstance(annotation, type) and issubclass(annotation, Enum):
        return tuple(str(member.value) for member in annotation)
    for arg in get_args(annotation):
        if found := _choices(arg):
            return found
    return ()


# what they give is not their first input changed, so it cannot stand in for it
_MAKES_NEW = (
    "fft",
    "compare",
    "select",
    "match",
    "template_in",
    "template_out",
    "template_ref",
)


Tone = Literal["src", "sink", "filt", "calc", "util", "math", "trig", "comp", "tmpl"]
"""The color category of a node, which is the theme's `--color-node-<tone>` token."""

WidgetKind = Literal[
    "number",
    "toggle",
    "choice",
    "text",
    "signal",
    "variable",
    "quaternion",
    "origin",
    "template",
    "hidden",
]
"""How a setting is drawn on a node. `hidden` settings are edited somewhere else."""

NodeAction = Literal["plot", "expand", "edit_note", "open_lab"]
"""A button a node has besides its settings."""


class Widget(BaseModel):
    """How the Lab draws one setting on a node, where the setting's type does not say enough."""

    model_config = ConfigDict(frozen=True, use_attribute_docstrings=True)

    kind: WidgetKind | None = Field(default=None)
    """The kind of widget, or None to go by the setting's type."""

    min: float | None = Field(default=None)
    """The lowest value of a number."""

    max: float | None = Field(default=None)
    """The highest value of a number. With `min` as well, the number is a slider."""

    step: float | None = Field(default=None)
    """How much one step changes a number."""

    precision: int | None = Field(default=None)
    """The decimal places of a number."""


class NodeType(BaseModel):
    """A node that can be built: where it sits in the Add Node menu, what feeds it and what can be set."""

    model_config = ConfigDict(frozen=True, use_attribute_docstrings=True)

    key: str
    """The type as a graph names it, `Category/name`."""

    description: str
    """What the node does, in a sentence."""

    inputs: tuple[str, ...] = Field(default=("signal",))
    """The names of its input slots."""

    optional_inputs: int = Field(default=0)
    """How many of the last inputs may be left unwired."""

    repeats: bool = Field(default=False)
    """Whether more inputs may be added after the last one."""

    slot_names: tuple[str, ...] = Field(default=())
    """What the inputs past `inputs` are called, by position, in place of `x2`, `x3` and so on."""

    has_output: bool = Field(default=True)
    """Whether other nodes can be wired to it."""

    output_names: tuple[str, ...] = Field(default=("signal",))
    """The names of its outputs, in order, which a node with more than one gives each."""

    unwired_inputs: int = Field(default=0)
    """How many of the first inputs SensAI leaves unwired, since the node works without them. An Inspector's `x` is time."""

    settings: type[BaseModel] = Field(default=NoSettings)
    """The model its settings are checked against, whose field descriptions document them."""

    fields: tuple[str, ...] = Field(default=())
    """The fields of `settings` the node exposes."""

    keywords: tuple[str, ...] = Field(default=())
    """Other words someone looking for the node may type, such as `if` for a Select. The picker searches them."""

    title: str = Field(default="")
    """The node's heading on the canvas, made from its name when not given."""

    tone: Tone = Field(default="filt")
    """The node's color category."""

    width: int = Field(default=200)
    """How wide a new node is."""

    widgets: dict[str, Widget] = Field(default_factory=dict)
    """How settings are drawn, by field, for those whose type does not say enough."""

    actions: tuple[NodeAction, ...] = Field(default=())
    """The node's buttons besides its settings."""

    slot_prefix: str = Field(default="x")
    """What the Lab calls a repeated input past `slot_names`, followed by its position."""

    @model_validator(mode="before")
    @classmethod
    def _title_from_key(cls, data: Any) -> Any:
        if isinstance(data, dict) and not data.get("title"):
            name = data["key"].split("/")[-1]
            return {**data, "title": name.replace("_", " ").title()}
        return data

    @property
    def name(self) -> str:
        """The type's name without its group."""
        return self.key.split("/")[-1]

    @property
    def bypassable(self) -> bool:
        """Whether the node only changes a signal, so that it can be taken out of the way."""
        return bool(self.inputs) and self.has_output and self.name not in _MAKES_NEW

    @property
    def min_inputs(self) -> int:
        """How many inputs must be wired."""
        return len(self.inputs) - self.optional_inputs

    def choices(self, field: str) -> tuple[str, ...]:
        """The values a setting is limited to, or none when it takes any."""
        return _choices(self.settings.model_fields[field].annotation)

    def choice_docs(self, field: str) -> dict[str, str]:
        """What each of a setting's choices does, by choice, from `CHOICE_DOCS`. Empty for a setting with no choices."""
        return dict(CHOICE_DOCS.get((self.name, field), {}))

    def input_names(self, count: int) -> list[str]:
        """The names of `count` wired inputs, never fewer slots than the node is made with."""
        total = max(count, len(self.inputs))
        names = list(self.inputs)
        for i in range(len(names), total):
            names.append(self.slot_names[i] if i < len(self.slot_names) else f"x{i}")
        return names


def _summary(model: type[BaseModel]) -> str:
    return (model.__doc__ or "").strip().split("\n")[0]


def _filter(
    key: str,
    settings: type[BaseModel],
    fields: tuple[str, ...] = (),
    widgets: dict[str, Widget] | None = None,
    tone: Tone = "filt",
    title: str = "",
) -> NodeType:
    """A one-in, one-out filter node, described by its filter's docstring."""
    return NodeType(
        key=key,
        description=_summary(settings),
        settings=settings,
        fields=fields,
        widgets=widgets or {},
        tone=tone,
        title=title,
    )


def _arithmetic(key: str, description: str, title: str) -> NodeType:
    return NodeType(
        key=key,
        description=description,
        inputs=_PAIR,
        title=title,
        tone="math",
        width=140,
    )


# widgets that more than one node draws the same way
_WHOLE = Widget(min=1, step=1, precision=0)
_FRACTION = Widget(min=0.001, max=1, step=0.01)
_FREQUENCY = Widget(min=0.001, step=0.5)
_BASE = Widget(min=1e-9, step=0.1)
_TENTHS = Widget(step=0.1)
_HIDDEN = Widget(kind="hidden")


class TemplatePortSettings(BaseModel):
    """An input or output of a template."""

    model_config = _CLOSED

    label: str = Field(default="")
    """The port's name, which no other input, or no other output, of the template may have."""


class TemplateSettings(BaseModel):
    """Which saved template a Template node runs. The node also holds a copy of its graph."""

    model_config = _CLOSED

    name: str = Field(default="")
    """The saved template's name, as it is listed."""


_PAIR = ("a", "b")

NODE_TYPES: dict[str, NodeType] = {
    node.name: node
    for node in (
        NodeType(
            key="Signal/signal_in",
            description="Reads one signal of the trial.",
            inputs=(),
            settings=SignalInSettings,
            fields=("column",),
            tone="src",
            width=240,
            widgets={"column": Widget(kind="signal")},
            actions=("open_lab",),
        ),
        NodeType(
            key="Signal/signal_out",
            description="Names the result as a new signal, which can then be plotted.",
            has_output=False,
            settings=SignalOutSettings,
            fields=("label", *ColumnMetadata.model_fields),
            tone="sink",
            actions=("plot",),
        ),
        NodeType(
            key="Signal/constant",
            description="A number, the same at every sample.",
            inputs=(),
            settings=ConstantSettings,
            fields=("value",),
            tone="math",
            width=180,
            widgets={"value": _TENTHS},
        ),
        NodeType(
            key="Signal/variable",
            description="A value of the trial, the same at every sample: its number, a named value or a metric.",
            inputs=(),
            settings=VariableSettings,
            fields=("name",),
            tone="math",
            width=220,
            widgets={"name": Widget(kind="variable")},
        ),
        _filter(
            "Smoothing/low_pass",
            filters.LowPassFilter,
            ("alpha",),
            {"alpha": _FRACTION},
        ),
        _filter(
            "Smoothing/high_pass",
            filters.HighPassFilter,
            ("alpha",),
            {"alpha": _FRACTION},
        ),
        _filter(
            "Smoothing/rolling_mean",
            filters.RollingMeanFilter,
            ("window", "center"),
            {"window": _WHOLE},
        ),
        _filter(
            "Smoothing/median",
            filters.RollingMedianFilter,
            ("window",),
            {"window": _WHOLE},
        ),
        _filter(
            "Smoothing/savitzky_golay",
            filters.SavitzkyGolayFilter,
            ("window", "order"),
            {"window": Widget(min=3, step=2, precision=0), "order": _WHOLE},
            title="Savitzky-Golay",
        ),
        _filter(
            "Smoothing/gaussian",
            filters.GaussianFilter,
            ("width",),
            {"width": Widget(min=0.0001, step=0.01)},
        ),
        _filter(
            "Smoothing/hampel",
            filters.HampelFilter,
            ("window", "sigmas"),
            {
                "window": Widget(min=3, step=1, precision=0),
                "sigmas": Widget(min=0.1, step=0.5),
            },
        ),
        _filter(
            "Smoothing/detrend",
            filters.DetrendFilter,
            ("order",),
            {"order": Widget(min=0, max=10, step=1, precision=0)},
        ),
        _filter(
            "Arithmetic/scale",
            filters.ScaleFilter,
            ("factor", "offset"),
            {"factor": _TENTHS, "offset": _TENTHS},
        ),
        _filter("Arithmetic/absolute_value", filters.AbsoluteValueFilter),
        _filter(
            "Arithmetic/log",
            filters.LogFilter,
            ("base",),
            {"base": _BASE},
            tone="math",
        ),
        _filter(
            "Arithmetic/exp",
            filters.ExpFilter,
            ("base",),
            {"base": _BASE},
            tone="math",
        ),
        _filter(
            "Arithmetic/power",
            filters.PowerFilter,
            ("exponent",),
            {"exponent": _TENTHS},
            tone="math",
        ),
        _filter("Trigonometry/trig", filters.TrigFilter, ("func",), tone="trig"),
        _filter("Comparison/sign", filters.SignFilter, tone="comp"),
        NodeType(
            key="Comparison/compare",
            tone="comp",
            width=180,
            description="1 where a is greater than, less than or equal to b, as the operator says, else 0.",
            inputs=_PAIR,
            settings=CompareSettings,
            fields=("operator",),
            keywords=(
                "if",
                "greater",
                "less",
                "equal",
                "threshold",
                "condition",
                "test",
            ),
        ),
        _filter("Bounding/clip", filters.ClipFilter, ("min", "max")),
        _filter(
            "Bounding/deadband",
            filters.DeadbandFilter,
            ("threshold",),
            {"threshold": Widget(min=0, step=0.001)},
        ),
        _filter(
            "Bounding/wrap",
            filters.WrapFilter,
            ("lb", "ub"),
            {"lb": _TENTHS, "ub": _TENTHS},
        ),
        _filter("Bounding/taring", filters.TaringFilter, tone="util"),
        _filter("Bounding/normalize", filters.NormalizeFilter, tone="util"),
        _filter(
            "Bounding/round",
            filters.RoundFilter,
            ("method", "decimals"),
            {"decimals": Widget(min=0, step=1, precision=0)},
            tone="util",
        ),
        NodeType(
            key="Bounding/trim",
            tone="comp",
            width=220,
            description="Keeps the signal from start to end, in seconds, and where the condition equals a value or is not zero. The rest is missing.",
            inputs=("signal", "condition"),
            optional_inputs=1,
            settings=filters.TrimFilter,
            fields=("start", "end", "equals"),
        ),
        NodeType(
            key="Logic/select",
            tone="comp",
            width=180,
            description="An if/else for each sample: `then` where the condition is not zero, and `else` where it is zero.",
            inputs=("condition", "then", "else"),
            keywords=(
                "if",
                "else",
                "then",
                "conditional",
                "ternary",
                "choose",
                "switch",
                "branch",
            ),
        ),
        NodeType(
            key="Logic/match",
            tone="comp",
            width=220,
            description="A match/case for each sample: the first signal after the selector where the selector equals the first case, the next where it equals the second, and so on, else `otherwise`.",
            inputs=("selector", "a", "b"),
            repeats=True,
            slot_names=("selector", *INPUT_NAMES),
            settings=MatchSettings,
            fields=("cases", "otherwise"),
            keywords=("case", "switch", "mode", "state", "lookup", "choose", "enum"),
        ),
        NodeType(
            key="Logic/logic",
            tone="comp",
            description="1 where every input, any input or an odd number of inputs is not zero, as the operator says, else 0.",
            inputs=_PAIR,
            repeats=True,
            settings=LogicSettings,
            fields=("operator",),
            keywords=("and", "or", "xor", "boolean", "combine conditions"),
        ),
        NodeType(
            key="Logic/not",
            tone="comp",
            description="1 where the signal is zero, else 0.",
            keywords=("invert", "negate", "boolean", "flip"),
        ),
        NodeType(
            key="Logic/timing",
            description="1 from the first time the signal is not zero, once it has been so for some seconds, or only when it turns so, as the mode says.",
            settings=TimingSettings,
            fields=("mode", "seconds"),
            tone="comp",
            widgets={"seconds": Widget(min=0, step=1)},
            keywords=("latch", "debounce", "hold", "edge", "trigger", "delay"),
        ),
        NodeType(
            key="Statistics/over_time",
            description="Reduces one signal over the whole trial to one value, the same at every sample. It does not combine several signals, which across_signals does.",
            settings=OverTimeSettings,
            fields=("statistic",),
            tone="math",
        ),
        NodeType(
            key="Statistics/across_signals",
            description="Combines two or more signals into one, such as their mean, sample by sample.",
            inputs=("x0", "x1"),
            repeats=True,
            settings=AcrossSignalsSettings,
            fields=("statistic",),
            tone="math",
        ),
        _filter(
            "Statistics/rolling_stat",
            filters.RollingStatFilter,
            ("statistic", "window", "center"),
            {"window": Widget(min=2, step=1, precision=0)},
            title="Rolling Statistic",
        ),
        _filter("Ordering/sort", filters.SortFilter, ("descending",), tone="math"),
        _filter("Ordering/reverse", filters.ReverseFilter, tone="math"),
        NodeType(
            key="Vector/rotation",
            tone="calc",
            width=220,
            widgets={
                "quat_col": Widget(kind="quaternion"),
                "origin_col": Widget(kind="origin"),
            },
            description=f"{_summary(filters.RotationFilter)} Its input has to be a signal itself, ending in :x, :y or :z.",
            settings=filters.RotationFilter,
            fields=("quat_col", "invert", "origin_col"),
        ),
        NodeType(
            key="Vector/translation",
            tone="calc",
            width=220,
            widgets={"origin_col": Widget(kind="origin")},
            description=f"{_summary(filters.TranslationFilter)} Its input has to be a signal itself, ending in :x, :y or :z.",
            settings=filters.TranslationFilter,
            fields=("origin_col", "subtract"),
        ),
        NodeType(
            key="Arithmetic/expression",
            description="One line of math over its inputs a, b, c and so on and the time t, in place of several arithmetic nodes.",
            inputs=_PAIR,
            optional_inputs=2,
            repeats=True,
            slot_names=INPUT_NAMES,
            settings=ExpressionSettings,
            fields=("expression",),
            tone="math",
            width=220,
        ),
        _arithmetic("Arithmetic/add", "a + b.", "Add  (a + b)"),
        _arithmetic("Arithmetic/subtract", "a - b.", "Subtract  (a - b)"),
        _arithmetic("Arithmetic/multiply", "a * b.", "Multiply  (a \u00d7 b)"),
        _arithmetic("Arithmetic/divide", "a / b.", "Divide  (a ÷ b)"),
        NodeType(
            key="Calculus/derivative",
            tone="calc",
            width=160,
            description=f"{_summary(filters.DerivativeFilter)} Of signal with respect to wrt, which is time unless given.",
            inputs=("signal", "wrt"),
            optional_inputs=1,
        ),
        NodeType(
            key="Calculus/integral",
            tone="calc",
            width=160,
            description=f"{_summary(filters.IntegralFilter)} Of signal over wrt, which is time unless given.",
            inputs=("signal", "wrt"),
            optional_inputs=1,
        ),
        _filter(
            "Frequency/frequency_filter",
            filters.FrequencyFilter,
            ("mode", "cutoff", "upper", "order", "zero_phase"),
            {
                "cutoff": _FREQUENCY,
                "upper": _FREQUENCY,
                "order": Widget(min=1, max=10, step=1, precision=0),
            },
        ),
        NodeType(
            key="Frequency/fft",
            title="FFT",
            tone="calc",
            width=220,
            description="The amplitude and frequency of each wave in a signal, as two outputs.",
            settings=FftSettings,
            fields=("window", "remove_mean"),
            output_names=("amplitude", "frequency"),
            keywords=(
                "spectrum",
                "fourier",
                "fft",
                "frequency content",
                "dominant frequency",
            ),
        ),
        NodeType(
            key="Display/inspector",
            description="Plots what is wired to it on the canvas, for the open trial, against time or whatever is wired to x. It makes nothing.",
            inputs=("x", "signal"),
            optional_inputs=2,
            repeats=True,
            has_output=False,
            settings=InspectorSettings,
            fields=tuple(InspectorSettings.model_fields),
            unwired_inputs=1,
            tone="util",
            width=360,
            widgets=dict.fromkeys(InspectorSettings.model_fields, _HIDDEN),
            actions=("expand",),
            slot_prefix="signal",
            keywords=(
                "plot",
                "graph",
                "chart",
                "view",
                "look at",
                "show a signal",
                "scope",
                "probe",
            ),
        ),
        NodeType(
            key="Display/note",
            description="Words for whoever reads the lab, such as what a part of it is for. It changes nothing, and the Search labs box finds it.",
            inputs=(),
            has_output=False,
            settings=NoteSettings,
            fields=("text",),
            tone="util",
            width=260,
            widgets={"text": _HIDDEN},
            actions=("edit_note",),
            keywords=(
                "comment",
                "documentation",
                "annotation",
                "describe",
                "label",
                "readme",
                "explain",
            ),
        ),
        NodeType(
            key="Template/template_in",
            description="An input of a template, fed by what is wired to it where the template is used. Only for building a template.",
            inputs=(),
            settings=TemplatePortSettings,
            fields=("label",),
            tone="tmpl",
            width=180,
        ),
        NodeType(
            key="Template/template_out",
            description="An output of a template. Only for building a template.",
            has_output=False,
            settings=TemplatePortSettings,
            fields=("label",),
            tone="tmpl",
            width=180,
        ),
        NodeType(
            key="Template/template_ref",
            description="Runs a saved template as one node. Its inputs are the template's, in the order listed, and its second output is wired as name.1.",
            inputs=(),
            repeats=True,
            settings=TemplateSettings,
            fields=("name",),
            title="Template",
            tone="tmpl",
            widgets={"name": Widget(kind="template")},
            actions=("open_lab",),
        ),
    )
}
"""Every node that can be built, by its name. Nodes that older labs hold, such as `stat_mean`, are in `LEGACY_NODE_TYPES`: they still run."""


def _legacy(
    key: str, title: str, tone: Tone, inputs: tuple[str, ...] = ("signal",)
) -> NodeType:
    return NodeType(
        key=key, description="", title=title, tone=tone, inputs=inputs, width=180
    )


LEGACY_NODE_TYPES: dict[str, NodeType] = {
    node.name: node
    for node in (
        *(
            _legacy(f"Trigonometry/{name}", title, "trig")
            for name, title in (
                ("sin", "Sin"),
                ("cos", "Cos"),
                ("tan", "Tan"),
                ("asin", "Arcsin"),
                ("acos", "Arccos"),
                ("atan", "Arctan"),
                ("sinh", "Sinh"),
                ("cosh", "Cosh"),
                ("tanh", "Tanh"),
                ("degrees", "Degrees (rad→°)"),
                ("radians", "Radians (°→rad)"),
            )
        ),
        *(
            _legacy(f"Comparison/{name}", title, "comp", _PAIR)
            for name, title in (
                ("gt", "Greater Than  (a > b)"),
                ("gte", "Grt. or Equal  (a >= b)"),
                ("lt", "Less Than  (a < b)"),
                ("lte", "Less or Equal  (a <= b)"),
                ("eq", "Equal  (a == b)"),
                ("neq", "Not Equal  (a != b)"),
            )
        ),
        *(
            _legacy(f"Statistics/stat_{name}", title, "math")
            for name, title in (
                ("max", "Max"),
                ("min", "Min"),
                ("mean", "Mean"),
                ("median", "Median"),
                ("mode", "Mode"),
                ("standard_deviation", "Standard Deviation"),
                ("first", "First"),
                ("last", "Last"),
            )
        ),
        NodeType(
            key="Arithmetic/norm",
            description="",
            title="Norm  ‖x‖₂",
            tone="math",
            inputs=("x0", "x1"),
            repeats=True,
            width=180,
        ),
    )
}
"""Nodes that older labs hold, by name. They open and run, but are not offered."""


CHOICE_DOCS: dict[tuple[str, str], dict[str, str]] = {
    ("compare", "operator"): {
        "gt": "a is greater than b",
        "gte": "a is greater than or equal to b",
        "lt": "a is less than b",
        "lte": "a is less than or equal to b",
        "eq": "a equals b",
        "neq": "a does not equal b",
    },
    ("logic", "operator"): {
        "and": "true where every input is",
        "or": "true where any input is",
        "xor": "true where an odd number of the inputs are",
    },
    ("timing", "mode"): {
        "latch": "true from the first time the signal is",
        "held": "true once the signal has been true for the seconds set, without a break",
        "edge": "true only on the sample where the signal turns true",
    },
    ("over_time", "statistic"): {
        "mean": "the average of the whole trial",
        "median": "the middle value of the trial",
        "min": "the smallest value of the trial",
        "max": "the largest value of the trial, such as a peak",
        "standard_deviation": "how far the values spread from their mean",
        "mode": "the most common value",
        "first": "the value at the first sample",
        "last": "the value at the last sample, such as a final value",
    },
    ("across_signals", "statistic"): {
        "mean": "the average of the inputs at each time step",
        "sum": "the inputs added together at each time step",
        "median": "the middle of the inputs at each time step",
        "min": "the smallest of the inputs at each time step",
        "max": "the largest of the inputs at each time step",
        "standard_deviation": "how far the inputs spread from their mean at each time step",
        "norm": "the length of the vector the inputs make, such as a speed from its components",
    },
    ("rolling_stat", "statistic"): {
        "rms": "the root mean square over the window, which follows the size of an oscillation",
        "std": "the standard deviation over the window, which follows how much the signal varies",
    },
    ("trig", "func"): {
        "sin": "sine",
        "cos": "cosine",
        "tan": "tangent",
        "asin": "inverse sine (arcsin)",
        "acos": "inverse cosine (arccos)",
        "atan": "inverse tangent (arctan)",
        "sinh": "hyperbolic sine",
        "cosh": "hyperbolic cosine",
        "tanh": "hyperbolic tangent",
        "degrees": "radians converted to degrees",
        "radians": "degrees converted to radians",
    },
    ("round", "method"): {
        "round": "to the nearest value",
        "floor": "down, to the value below",
        "ceil": "up, to the value above",
    },
    ("frequency_filter", "mode"): {
        "low_pass": "keeps the frequencies below the cutoff and removes the ones above",
        "high_pass": "keeps the frequencies above the cutoff and removes the ones below",
        "band_pass": "keeps the frequencies between the cutoff and the upper edge",
        "band_stop": "removes the frequencies between the cutoff and the upper edge, such as a notch for a hum",
    },
    ("fft", "window"): {
        "hann": "a smooth taper, a good default",
        "hamming": "like hann, but it leaves a little of the signal at its ends",
        "blackman": "a stronger taper, with less leakage and wider peaks",
        "none": "no taper, so the cut ends of the signal can smear the peaks",
    },
    ("inspector", "style"): {
        "lines": "each signal as a line",
        "points": "each signal as separate points",
        "both": "each signal as a line with its points marked",
    },
    ("signal_out", "transform_type"): {
        "point": "a position, moved and rotated by a change of frame",
        "vector": "a velocity, force or direction, rotated but not moved by a change of frame",
        "quaternion": "an orientation, composed with the frame's",
        "scalar": "a value a change of frame leaves as it is, such as an energy, distance or angle",
    },
}
"""What each choice of a setting does, for the settings of `NODE_TYPES` that take one of several values, by node and setting. `tests/utils/lab_graph_test.py` fails for a choice with none."""


def is_bypassed(kind: str, flags: Mapping[str, Any] | None) -> bool:
    """Whether a node of `kind` with these flags hands its first input straight on."""
    node_type = NODE_TYPES.get(kind)
    return bool(flags and flags.get("bypass")) and bool(
        node_type and node_type.bypassable
    )


def _holds(annotation: Any, kind: type) -> bool:
    """Whether an annotation is `kind`, looking through `Optional` and `Annotated`."""
    # a container's arguments say what is in it, not what the setting is
    if get_origin(annotation) in (Union, UnionType, Annotated):
        return any(_holds(arg, kind) for arg in get_args(annotation))
    return annotation is kind


def _widget_kind(node_type: NodeType, field: str) -> WidgetKind:
    annotation = node_type.settings.model_fields[field].annotation
    if node_type.choices(field):
        return "choice"
    if _holds(annotation, bool):
        return "toggle"
    if _holds(annotation, int) or _holds(annotation, float):
        return "number"
    return "text"


def _setting(node_type: NodeType, field: str) -> dict[str, Any]:
    info = node_type.settings.model_fields[field]
    default = info.get_default(call_default_factory=True)
    widget = node_type.widgets.get(field, Widget())
    kind = widget.kind or _widget_kind(node_type, field)
    if default is PydanticUndefined:
        default = None
    # a box of text starts empty, not missing
    if default is None and kind not in ("number", "hidden"):
        default = ""
    return {
        "name": field,
        "description": info.description or "",
        "default": to_jsonable_python(default),
        "choices": list(node_type.choices(field)),
        "choice_docs": node_type.choice_docs(field),
        "widget": kind,
        "min": widget.min,
        "max": widget.max,
        "step": widget.step,
        "precision": widget.precision,
    }


def _entry(node: NodeType) -> dict[str, Any]:
    return {
        "type": node.key,
        "title": node.title,
        "tone": node.tone,
        "width": node.width,
        "description": node.description,
        "keywords": list(node.keywords),
        "inputs": list(node.inputs),
        "outputs": list(node.output_names) if node.has_output else [],
        "names": list(node.slot_names),
        "prefix": node.slot_prefix,
        "required": node.min_inputs,
        "repeats": node.repeats,
        "bypass": node.bypassable,
        "actions": list(node.actions),
        "settings": [_setting(node, field) for field in node.fields],
    }


def node_catalog() -> list[dict[str, Any]]:
    """What each node does, takes and can be set to, as plain data, for searching the nodes and SensAI."""
    return [
        _entry(node)
        for node in NODE_TYPES.values()
        # template nodes are found through their templates
        if not node.key.startswith("Template/")
    ]


def editor_catalog() -> list[dict[str, Any]]:
    """Everything the Lab's editor needs to draw any node, `offered` being whether it can be added."""
    return [
        {**_entry(node), "offered": offered}
        for types, offered in ((NODE_TYPES, True), (LEGACY_NODE_TYPES, False))
        for node in types.values()
    ]
