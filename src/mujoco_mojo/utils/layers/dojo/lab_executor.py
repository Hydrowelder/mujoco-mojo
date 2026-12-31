# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""Lab graph executor.

Takes a saved lab's graph and executes it against a Polars DataFrame, returning
the output series keyed by their Signal Out labels.

Link format:
    links: [[link_id, from_node_id, from_slot, to_node_id, to_slot, type], ...]
"""

from __future__ import annotations

from collections import defaultdict, deque
from typing import Any

import polars as pl
from pydantic import BaseModel, ConfigDict, ValidationError

from mujoco_mojo.utils.filters.calculus import derivative, integral
from mujoco_mojo.utils.filters.expression import (
    INPUT_NAMES,
    TIME_NAME,
    ExpressionError,
    check_labels,
    evaluate,
    input_slots,
    names,
    parse,
    unknown_name,
)
from mujoco_mojo.utils.filters.filters import (
    AbsoluteValueFilter,
    ClipFilter,
    ComparisonFilter,
    DeadbandFilter,
    DetrendFilter,
    ExpFilter,
    FirstFilter,
    FrequencyFilter,
    GaussianFilter,
    HampelFilter,
    HighPassFilter,
    LastFilter,
    LogFilter,
    LowPassFilter,
    MaxFilter,
    MeanFilter,
    MedianFilter,
    MinFilter,
    ModeFilter,
    NormalizeFilter,
    PowerFilter,
    ReverseFilter,
    RollingMeanFilter,
    RollingMedianFilter,
    RollingStatFilter,
    RotationFilter,
    RoundFilter,
    SavitzkyGolayFilter,
    ScaleFilter,
    SignFilter,
    SortFilter,
    StandardDeviationFilter,
    TaringFilter,
    TranslationFilter,
    TrigFilter,
    TrimFilter,
    WrapFilter,
    is_trig_func,
)
from mujoco_mojo.utils.filters.frequency import padded_spectrum
from mujoco_mojo.utils.filters.logic import (
    combine,
    edge,
    held,
    invert,
    latch,
    match,
    parse_cases,
    select,
    trim,
)
from mujoco_mojo.utils.filters.signals import (
    ARITHMETIC,
    COMPARISONS,
    across,
    arithmetic,
    compare,
    constant,
)
from mujoco_mojo.utils.defaults import TIME_COLUMN_NAME
from mujoco_mojo.utils.layers.dojo.lab_graph import (
    ExpressionSettings,
    LabGraph,
    LogicSettings,
    MatchSettings,
    TimingSettings,
    is_bypassed,
)
from mujoco_mojo.utils.layers.dojo.validation import validation_summary
from mujoco_mojo.utils.layers.dojo.lab_variables import (
    TRIAL_NUMBER,
    variable_column,
)
from mujoco_mojo.utils.log import get_logger
from mujoco_mojo.utils.signal_metadata import ColumnMetadata

logger = get_logger(__name__)


class Wired(BaseModel):
    """A signal that reached an Inspector: the node output it left and its values."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    node: int
    """The id of the node the wire comes from."""
    slot: int
    """The output slot of that node."""
    values: pl.Series
    """The values on the wire."""


class InspectorLine(BaseModel):
    """One line of an Inspector's plot."""

    y: Wired
    """The values plotted."""
    x: Wired | None = None
    """What it is plotted against, or None for time."""


# Map node type string → filter class (single-input filters only)
FILTER_NODES = {
    "low_pass": LowPassFilter,
    "high_pass": HighPassFilter,
    "scale": ScaleFilter,
    "rolling_mean": RollingMeanFilter,
    "median": RollingMedianFilter,
    "savitzky_golay": SavitzkyGolayFilter,
    "frequency_filter": FrequencyFilter,
    "gaussian": GaussianFilter,
    "hampel": HampelFilter,
    "detrend": DetrendFilter,
    "rolling_stat": RollingStatFilter,
    "clip": ClipFilter,
    "deadband": DeadbandFilter,
    "wrap": WrapFilter,
    "taring": TaringFilter,
    "normalize": NormalizeFilter,
    "absolute_value": AbsoluteValueFilter,
    "log": LogFilter,
    "exp": ExpFilter,
    "power": PowerFilter,
    "round": RoundFilter,
    "trig": TrigFilter,
    "sign": SignFilter,
    "comparison": ComparisonFilter,
    "stat_max": MaxFilter,
    "stat_min": MinFilter,
    "stat_mean": MeanFilter,
    "stat_median": MedianFilter,
    "stat_mode": ModeFilter,
    "stat_standard_deviation": StandardDeviationFilter,
    "stat_first": FirstFilter,
    "stat_last": LastFilter,
    "sort": SortFilter,
    "reverse": ReverseFilter,
}


class LabExecutor:
    """Execute a lab's filter graph against a Polars DataFrame.

    Usage::

        executor = LabExecutor(graph_dict)
        outputs  = executor.execute(df)   # {label: pl.Series}

    Without `inspectors`, the Inspectors and whatever feeds only them are left out, so what only shows a plot on the canvas is neither run nor needed. That is how a lab runs for anything but the canvas.
    """

    def __init__(self, graph: dict[str, Any], inspectors: bool = True) -> None:
        """Prepares a saved graph to be run."""
        # refuses a malformed graph; settings stay as written, so older labs still run
        LabGraph.model_validate(graph)
        self.graph = graph
        """The graph as it was given, Inspectors included."""
        self._raw_nodes: list[dict[str, Any]] = graph.get("nodes", [])
        self.nodes: dict[int, dict[str, Any]] = {n["id"]: n for n in self._raw_nodes}
        # links keyed by link_id → [link_id, from_node, from_slot, to_node, to_slot, type]
        self.links: dict[int, list[Any]] = {
            lnk[0]: lnk for lnk in graph.get("links", [])
        }
        self.running: int | None = None
        """The node the last run got to, which is the one at fault when it raised."""
        self.passed_through: dict[int, str] = {}
        """The nodes that passed their input through in the last run instead of working, and why."""
        self.inspected: dict[int, list[InspectorLine]] = {}
        """What reached each Inspector node in the last run."""
        self.spectral_outputs: set[str] = set()
        """The outputs of the last run that came from an FFT, so their rows are frequencies and not times."""
        self.trimmed_outputs: set[str] = set()
        """The outputs of the last run that came from a Trim, so they have gaps on purpose."""
        self.pulse_outputs: set[str] = set()
        """The outputs of the last run that came from an edge, so they are true for single samples."""
        self.time: pl.Series | None = None
        """The times of the samples of the last run."""
        if not inspectors:
            self._drop_inspectors()

    def _drop_inspectors(self) -> None:
        feeds: dict[int, list[int]] = defaultdict(list)
        for _, from_node, _, to_node, *_ in self.links.values():
            feeds[from_node].append(to_node)
        dropped = {
            nid
            for nid, node in self.nodes.items()
            if self._bare_type(node) == "inspector"
        }
        # from the ends back, so what a node feeds is settled before the node is
        for nid in reversed(self._topo_sort()):
            if (
                feeds[nid]
                and dropped.issuperset(feeds[nid])
                and self._bare_type(self.nodes[nid])
                not in ("signal_out", "template_out")
            ):
                dropped.add(nid)
        self.nodes = {k: v for k, v in self.nodes.items() if k not in dropped}
        self.links = {
            k: v
            for k, v in self.links.items()
            if v[1] not in dropped and v[3] not in dropped
        }

    def _skip(self, reason: str | Exception) -> None:
        """Notes why the node being run is passing its input through."""
        if isinstance(reason, ValidationError):
            reason = validation_summary(reason)
        if self.running is not None:
            self.passed_through[self.running] = str(reason)

    # ── public helpers ────────────────────────────────────────────────────────

    @staticmethod
    def _bare_type(node: dict[str, Any]) -> str:
        """Strip the category prefix, e.g. 'Signal/signal_in' → 'signal_in'."""
        return str(node.get("type", "")).split("/")[-1]

    @classmethod
    def _bypassed(cls, node: dict[str, Any]) -> bool:
        return is_bypassed(cls._bare_type(node), node.get("flags"))

    @property
    def _inside(self) -> list[LabExecutor]:
        """The graphs that Template and Group nodes hold, each as an executor, since what they read the lab reads."""
        return [
            LabExecutor(graph, inspectors=False)
            for n in self.nodes.values()
            if self._bare_type(n) == "template_ref"
            if (graph := n.get("properties", {}).get("graph"))
        ]

    @property
    def signal_in_columns(self) -> list[str]:
        """Column names used by all Signal In nodes, those inside held graphs included - used for validation."""
        return [
            n.get("properties", {}).get("column", "")
            for n in self.nodes.values()
            if self._bare_type(n) == "signal_in"
        ] + [column for inner in self._inside for column in inner.signal_in_columns]

    @property
    def frame_columns(self) -> list[str]:
        """The quaternion and origin signals that Rotation and Translation nodes name, those inside held graphs included."""
        return [
            column
            for n in self.nodes.values()
            if self._bare_type(n) in ("rotation", "translation")
            and not self._bypassed(n)
            for key in ("quat_col", "origin_col")
            if (column := n.get("properties", {}).get(key))
        ] + [column for inner in self._inside for column in inner.frame_columns]

    @property
    def variable_names(self) -> set[str]:
        """The trial values that Variable nodes give, those of held templates included."""
        names: set[str] = set()
        for n in self.nodes.values():
            if self._bare_type(n) == "variable":
                names.add(str(n.get("properties", {}).get("name") or TRIAL_NUMBER))
        for inner in self._inside:
            names |= inner.variable_names
        return names

    @property
    def notes(self) -> list[str]:
        """What the lab's Notes say, those inside held graphs included, so the lab list can search them."""
        return [
            text
            for n in self.nodes.values()
            if self._bare_type(n) == "note"
            if (text := str(n.get("properties", {}).get("text") or "").strip())
        ] + [text for inner in self._inside for text in inner.notes]

    @property
    def template_names(self) -> list[str]:
        """The saved templates that Template nodes were picked from."""
        return [
            name
            for n in self.nodes.values()
            if self._bare_type(n) == "template_ref"
            if (name := n.get("properties", {}).get("name"))
        ] + [name for inner in self._inside for name in inner.template_names]

    @property
    def frame_dependencies(self) -> set[str]:
        """Parquet columns required by any Rotation or Translation node in this graph: the quaternion's x/y/z/w components (Rotation only, when set), the origin's x/y/z components (when set), and the x/y/z siblings of the vector feeding the node's input (which must come directly from a Signal In node - see the rotation/translation handling note in `_apply`)."""
        deps: set[str] = set()
        for node in self.nodes.values():
            if self._bare_type(node) not in (
                "rotation",
                "translation",
            ) or self._bypassed(node):
                continue

            quat_col = node.get("properties", {}).get("quat_col")
            if quat_col:
                deps.update(f"{quat_col}:{k}" for k in ("x", "y", "z", "w"))

            origin_col = node.get("properties", {}).get("origin_col")
            if origin_col:
                deps.update(f"{origin_col}:{k}" for k in ("x", "y", "z"))

            link_id = node.get("inputs", [{}])[0].get("link")
            lnk = self.links.get(link_id) if link_id is not None else None
            if lnk is None:
                continue
            from_node = self.nodes.get(lnk[1])
            if from_node is None or self._bare_type(from_node) != "signal_in":
                continue
            column = from_node.get("properties", {}).get("column", "")
            if ":" not in column:
                continue
            base = column.rsplit(":", 1)[0]
            deps.update(f"{base}:{k}" for k in ("x", "y", "z"))

        for inner in self._inside:
            deps |= inner.frame_dependencies
        return deps

    @property
    def output_labels(self) -> list[str]:
        """Labels produced by all Signal Out nodes."""
        return [
            n.get("properties", {}).get("label") or f"out_{n['id']}"
            for n in self.nodes.values()
            if self._bare_type(n) == "signal_out"
        ]

    @property
    def output_metadata(self) -> dict[str, ColumnMetadata]:
        """Metadata declared on each Signal Out node, keyed by output label.

        Only the fields `ColumnMetadata` declares are read (taken from `ColumnMetadata.model_fields`), so a new field needs no change here. Empty values are ignored, and metadata that fails validation (for example an unknown unit) is skipped with a warning.
        """
        result: dict[str, ColumnMetadata] = {}
        for node in self.nodes.values():
            if self._bare_type(node) != "signal_out":
                continue
            props = node.get("properties", {})
            raw = {
                name: props[name]
                for name in ColumnMetadata.model_fields
                if props.get(name) not in (None, "")
            }
            if not raw:
                continue
            label = props.get("label") or f"out_{node['id']}"
            try:
                result[label] = ColumnMetadata.validated(raw)
            except ValidationError as e:
                logger.warning(
                    f"Ignoring invalid metadata on Signal Out '{label}': {e}"
                )
        return result

    @property
    def template_in_labels(self) -> list[str]:
        """Template In port labels in graph-definition order."""
        return [
            n.get("properties", {}).get("label") or f"in_{n['id']}"
            for n in self._raw_nodes
            if self._bare_type(n) == "template_in"
        ]

    @property
    def template_out_labels(self) -> list[str]:
        """Template Out port labels in graph-definition order."""
        return [
            n.get("properties", {}).get("label") or f"out_{n['id']}"
            for n in self._raw_nodes
            if self._bare_type(n) == "template_out"
        ]

    def execute(
        self,
        df: pl.DataFrame,
        template_inputs: dict[str, pl.Series] | None = None,
    ) -> dict[str, pl.Series]:
        """Run the graph and return {output_label: series}."""
        # slot_data[node_id][slot_index] = computed series
        slot_data: dict[int, dict[int, pl.Series]] = defaultdict(dict)
        self.passed_through = {}
        self.inspected = {}
        self.time = df[TIME_COLUMN_NAME] if TIME_COLUMN_NAME in df.columns else None
        # the nodes that are, or come after, one that changes what a sample means
        spectral: set[int] = set()
        trimmed: set[int] = set()
        pulsed: set[int] = set()

        for nid in self._topo_sort():
            self.running = nid
            node = self.nodes[nid]
            ntype = self._bare_type(node)
            props = node.get("properties", {})
            bypassed = self._bypassed(node)
            # a bypassed node does nothing of its own, and reads only its first input
            sources = {
                self.links[port["link"]][1]
                for port in node.get("inputs", [])[: 1 if bypassed else None]
                if port.get("link") in self.links
            }
            for marked, starts_here in (
                (spectral, ntype == "fft"),
                (trimmed, ntype == "trim"),
                (pulsed, ntype == "timing" and props.get("mode") == "edge"),
            ):
                if (starts_here and not bypassed) or sources & marked:
                    marked.add(nid)

            if bypassed:
                signal = self._get_input(node, 0, slot_data)
                if signal is not None:
                    slot_data[nid][0] = signal

            elif ntype == "signal_in":
                col = props.get("column", "")
                series = (
                    df[col].cast(pl.Float64)
                    if col in df.columns
                    else pl.Series(name=col, values=[0.0] * len(df))
                )
                slot_data[nid][0] = series

            elif ntype == "template_in":
                label = props.get("label", "")
                if template_inputs and label in template_inputs:
                    slot_data[nid][0] = template_inputs[label]
                else:
                    slot_data[nid][0] = pl.Series(
                        name=label or "_tmpl_in",
                        values=[0.0] * len(df),
                        dtype=pl.Float64,
                    )

            elif ntype == "constant":
                slot_data[nid][0] = constant(float(props.get("value", 0.0)), len(df))

            elif ntype == "variable":
                column = variable_column(str(props.get("name") or TRIAL_NUMBER))
                # a value the trial lacks is missing, not zero
                slot_data[nid][0] = (
                    df[column]
                    if column in df.columns
                    else pl.Series(
                        name=column, values=[None] * len(df), dtype=pl.Float64
                    )
                )

            elif ntype in ("signal_out", "template_out"):
                signal = self._get_input(node, 0, slot_data)
                if signal is not None:
                    slot_data[nid][0] = signal

            elif ntype == "template_ref":
                template_graph = props.get("graph")
                if not template_graph:
                    continue
                sub = LabExecutor(template_graph, inspectors=False)
                # map parent input slots to Template In labels by position
                sub_inputs: dict[str, pl.Series] = {}
                for i, label in enumerate(sub.template_in_labels):
                    s = self._get_input(node, i, slot_data)
                    if s is not None:
                        sub_inputs[label] = s
                sub_outputs = sub.execute(df, template_inputs=sub_inputs)
                if reasons := list(sub.passed_through.values()):
                    self.passed_through[nid] = f"Inside the template: {reasons[0]}"
                if sub.spectral_outputs:
                    spectral.add(nid)
                if sub.trimmed_outputs:
                    trimmed.add(nid)
                if sub.pulse_outputs:
                    pulsed.add(nid)
                # map Template Out labels to parent output slots by position
                for i, label in enumerate(sub.template_out_labels):
                    if label in sub_outputs:
                        slot_data[nid][i] = sub_outputs[label]

            elif ntype == "expression":
                result = self._expression(node, slot_data, len(df))
                if result is not None:
                    slot_data[nid][0] = result

            elif ntype == "trim":
                signal = self._get_input(node, 0, slot_data)
                condition = self._get_input(node, 1, slot_data)
                # a condition that is wired but has no value gives no value either
                ports = node.get("inputs", [])
                wired = len(ports) > 1 and ports[1].get("link") in self.links
                if signal is None or (wired and condition is None):
                    continue
                slot_data[nid][0] = self._trim(props, signal, condition)

            elif ntype == "select":
                found = self._wired_signals(node, slot_data)
                if len(found) < 3:
                    continue
                slot_data[nid][0] = select(found[0], found[1], found[2])

            elif ntype == "match":
                result = self._match(node, slot_data)
                if result is not None:
                    slot_data[nid][0] = result

            elif ntype == "logic":
                inputs = self._wired_signals(node, slot_data)
                if not inputs:
                    continue
                try:
                    joined = LogicSettings(**props)
                except ValidationError as exc:
                    self._skip(exc)
                    slot_data[nid][0] = inputs[0]
                    continue
                slot_data[nid][0] = combine(joined.operator, inputs)

            elif ntype == "not":
                signal = self._get_input(node, 0, slot_data)
                if signal is not None:
                    slot_data[nid][0] = invert(signal)

            elif ntype == "timing":
                signal = self._get_input(node, 0, slot_data)
                if signal is not None:
                    slot_data[nid][0] = self._timing(props, signal)

            elif ntype in ("across_signals", "norm"):
                inputs = self._wired_signals(node, slot_data)
                if not inputs:
                    continue
                statistic = (
                    "norm" if ntype == "norm" else props.get("statistic") or "mean"
                )
                slot_data[nid][0] = across(str(statistic), inputs)

            elif ntype == "fft":
                signal = self._get_input(node, 0, slot_data)
                if signal is None:
                    continue
                if self.time is None:
                    self._skip("It needs the time signal.")
                    continue
                try:
                    padded = padded_spectrum(
                        signal,
                        self.time,
                        str(props.get("window") or "hann"),
                        bool(props.get("remove_mean", True)),
                    )
                except ValueError as exc:
                    self._skip(exc)
                    continue
                for slot, values in enumerate(padded):
                    slot_data[nid][slot] = values

            elif ntype == "inspector":
                self._inspect(nid, slot_data)

            elif ntype == "note":
                continue

            else:
                signal = self._get_input(node, 0, slot_data)
                if signal is None:
                    continue
                wrt = self._get_input(node, 1, slot_data)
                slot_data[nid][0] = self._apply(ntype, props, signal, wrt, df)

        # when called as a template sub-execution (template_inputs provided), collect
        # template_out nodes; otherwise collect signal_out nodes for regular lab execution
        terminal = "template_out" if template_inputs is not None else "signal_out"
        outputs: dict[str, pl.Series] = {}
        self.spectral_outputs, self.trimmed_outputs, self.pulse_outputs = (
            set(),
            set(),
            set(),
        )
        for nid, node in self.nodes.items():
            if self._bare_type(node) == terminal:
                series = slot_data.get(nid, {}).get(0)
                if series is not None:
                    label = node.get("properties", {}).get("label") or f"out_{nid}"
                    outputs[label] = series
                    for marked, labels in (
                        (spectral, self.spectral_outputs),
                        (trimmed, self.trimmed_outputs),
                        (pulsed, self.pulse_outputs),
                    ):
                        if nid in marked:
                            labels.add(label)
        return outputs

    # ── internals ─────────────────────────────────────────────────────────────

    def _topo_sort(self) -> list[int]:
        in_degree: dict[int, int] = {nid: 0 for nid in self.nodes}
        adj: dict[int, list[int]] = defaultdict(list)
        for _, from_node, _, to_node, _, *_ in self.links.values():
            adj[from_node].append(to_node)
            in_degree[to_node] += 1
        queue = deque(nid for nid, deg in in_degree.items() if deg == 0)
        order: list[int] = []
        while queue:
            nid = queue.popleft()
            order.append(nid)
            for nxt in adj[nid]:
                in_degree[nxt] -= 1
                if in_degree[nxt] == 0:
                    queue.append(nxt)
        return order

    def _wired_signals(
        self, node: dict[str, Any], slot_data: dict[int, dict[int, pl.Series]]
    ) -> list[pl.Series]:
        """The signals that reach a node, in the order of its inputs."""
        return [
            s
            for i in range(len(node.get("inputs", [])))
            if (s := self._get_input(node, i, slot_data)) is not None
        ]

    def _match(
        self, node: dict[str, Any], slot_data: dict[int, dict[int, pl.Series]]
    ) -> pl.Series | None:
        """What a Match node gives, or its first signal after the selector when it cannot be worked out."""
        selector = self._get_input(node, 0, slot_data)
        results = [
            self._get_input(node, slot, slot_data)
            for slot in range(1, len(node.get("inputs", [])))
        ]
        while results and results[-1] is None:
            results.pop()
        if selector is None or not results:
            return None
        try:
            settings = MatchSettings(**node.get("properties", {}))
            return match(
                selector, parse_cases(settings.cases), results, settings.otherwise
            )
        except (ValidationError, ValueError) as exc:
            self._skip(exc)
            return next((r for r in results if r is not None), None)

    def _expression(
        self,
        node: dict[str, Any],
        slot_data: dict[int, dict[int, pl.Series]],
        rows: int,
    ) -> pl.Series | None:
        """What an Expression node gives, or its first input when it cannot be worked out."""
        labels = [slot.get("label") for slot in node.get("inputs", [])]
        slots = input_slots(labels)
        variables = {
            name: series
            for name, slot in slots.items()
            if (series := self._get_input(node, slot, slot_data)) is not None
        }
        if self.time is not None:
            variables[TIME_NAME] = self.time
        try:
            settings = ExpressionSettings(**node.get("properties", {}))
            tree = parse(settings.expression)
            check_labels(tree, labels)
            for name in sorted(names(tree) - set(variables)):
                if name == TIME_NAME:
                    raise ExpressionError("It needs the time signal.")
                if name in slots or name in INPUT_NAMES:
                    raise ExpressionError(f"It uses {name}, which is not wired.")
                raise ExpressionError(unknown_name(name))
            return evaluate(tree, variables, rows)
        except (ValidationError, ExpressionError) as exc:
            self._skip(exc)
            return next(iter(self._wired_signals(node, slot_data)), None)

    def _trim(
        self, props: dict[str, Any], signal: pl.Series, condition: pl.Series | None
    ) -> pl.Series:
        # an empty box is a setting that is not set
        clean = {k: v for k, v in props.items() if v not in (None, "")}
        try:
            settings = TrimFilter(**clean)
        except ValidationError as exc:
            self._skip(exc)
            return signal
        bounded = settings.start is not None or settings.end is not None
        if bounded and self.time is None:
            self._skip("It needs the time signal.")
            return signal
        return trim(
            signal,
            self.time,
            settings.start,
            settings.end,
            condition,
            settings.equals,
        )

    def _timing(self, props: dict[str, Any], signal: pl.Series) -> pl.Series:
        try:
            settings = TimingSettings(**props)
        except ValidationError as exc:
            self._skip(exc)
            return signal
        if settings.mode == "edge":
            return edge(signal)
        if settings.mode == "latch":
            return latch(signal)
        if self.time is None:
            self._skip("It needs the time signal.")
            return signal
        return held(signal, self.time, settings.seconds)

    def _inspect(self, nid: int, slot_data: dict[int, dict[int, pl.Series]]) -> None:
        """Keeps what reaches an Inspector, each signal with what it is plotted against."""
        node = self.nodes[nid]
        against = None
        wired: list[Wired] = []
        for slot, port in enumerate(node.get("inputs", [])):
            series = self._get_input(node, slot, slot_data)
            link = self.links.get(port.get("link"))
            if series is None or link is None:
                continue
            found = Wired(node=link[1], slot=link[2], values=series)
            if port.get("name") == "x":
                against = found
            else:
                wired.append(found)

        lines: list[InspectorLine] = []
        for line in wired:
            x = against
            # an FFT's amplitudes are drawn against its frequencies unless x says otherwise
            source = self.nodes[line.node]
            if x is None and line.slot == 0 and self._bare_type(source) == "fft":
                x = Wired(node=line.node, slot=1, values=slot_data[line.node][1])
            lines.append(InspectorLine(y=line, x=x))
        self.inspected[nid] = lines

    def _get_input(
        self,
        node: dict[str, Any],
        slot: int,
        slot_data: dict[int, dict[int, pl.Series]],
    ) -> pl.Series | None:
        inputs = node.get("inputs", [])
        if slot >= len(inputs):
            return None
        link_id = inputs[slot].get("link")
        if link_id is None or link_id not in self.links:
            return None
        lnk = self.links[link_id]
        from_node, from_slot = lnk[1], lnk[2]
        return slot_data.get(from_node, {}).get(from_slot)

    def _apply(
        self,
        ntype: str,
        props: dict[str, Any],
        signal: pl.Series,
        wrt: pl.Series | None,
        df: pl.DataFrame,
    ) -> pl.Series:
        # a node with a choice runs as the one operation chosen
        if ntype == "compare":
            operator = str(props.get("operator") or "gt")
            ntype = operator if operator in COMPARISONS else ""
        elif ntype == "over_time":
            ntype = f"stat_{props.get('statistic') or 'mean'}"
            props = {}

        # older labs hold one trig node per function
        if is_trig_func(ntype):
            return TrigFilter(func=ntype).filtered(signal.cast(pl.Float64), df)

        # signal against signal, 1 or 0
        if ntype in COMPARISONS:
            return signal if wrt is None else compare(ntype, signal, wrt)

        # two signals, and a zero denominator is a missing sample
        if ntype in ARITHMETIC:
            return signal if wrt is None else arithmetic(ntype, signal, wrt)

        # with nothing wired to wrt these go by time, and by `dt` only when a trial has none
        if ntype in ("derivative", "integral"):
            operation = derivative if ntype == "derivative" else integral
            dt = float(props.get("dt", 0.001)) or 0.001
            return operation(signal, wrt=wrt, time=self.time, dt=dt)

        # Rotation and Translation both need the full dataframe and the signal's
        # original column name (to find its x/y/z siblings and the quaternion/
        # origin columns), so they are applied directly rather than via the
        # renamed "_s" tmp column.
        if ntype == "rotation":
            clean = {k: v for k, v in props.items() if v is not None}
            try:
                filt = RotationFilter(**clean)
            except Exception as exc:
                self._skip(exc)
                return signal
            ctx = filt.apply_with_context(signal.cast(pl.Float64), df)
            if ctx is not None:
                return ctx
            self._skip(
                "It needs a quaternion or origin, and an x, y or z signal wired straight from a Signal In."
            )
            return signal

        if ntype == "translation":
            clean = {k: v for k, v in props.items() if v is not None}
            try:
                filt = TranslationFilter(**clean)
            except Exception as exc:
                self._skip(exc)
                return signal
            ctx = filt.apply_with_context(signal.cast(pl.Float64), df)
            if ctx is not None:
                return ctx
            self._skip(
                "It needs an origin, and an x, y or z signal wired straight from a Signal In."
            )
            return signal

        cls = FILTER_NODES.get(ntype)
        if cls is None:
            self._skip("It has no operation to run.")
            return signal

        # an unset box is null, or empty, and leaves the filter's own default
        clean = {k: v for k, v in props.items() if v not in (None, "")}
        try:
            filt = cls(**clean)
        except Exception as exc:
            self._skip(exc)
            return signal

        try:
            return filt.filtered(signal.cast(pl.Float64), df)
        except ValueError as exc:
            self._skip(exc)
            return signal
