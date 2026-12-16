"""
Lab graph executor.

Takes a LiteGraph-serialised graph (from graph.serialize() in the browser)
and executes it against a Polars DataFrame, returning the output series keyed
by their Signal Out labels.

LiteGraph link format:
    links: [[link_id, from_node_id, from_slot, to_node_id, to_slot, type], ...]
"""

from __future__ import annotations

from collections import defaultdict, deque
from typing import Any

import polars as pl
from pydantic import BaseModel, ConfigDict, ValidationError

from mujoco_mojo.utils.filters.calculus import derivative, integral
from mujoco_mojo.utils.filters.filters import (
    AbsoluteValueFilter,
    ClipFilter,
    ComparisonFilter,
    DeadbandFilter,
    ExpFilter,
    FirstFilter,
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
    WrapFilter,
    is_trig_func,
)
from mujoco_mojo.utils.defaults import TIME_COLUMN_NAME
from mujoco_mojo.utils.layers.dojo.lab_graph import LabGraph
from mujoco_mojo.utils.layers.dojo.lab_spectrum import spectrum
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
    slot: int
    values: pl.Series


class InspectorLine(BaseModel):
    """One line of an Inspector's plot."""

    y: Wired
    x: Wired | None = None
    """What it is plotted against, or None for time."""


# Map node type string → filter class (single-input filters only)
_FILTER_MAP = {
    "low_pass": LowPassFilter,
    "high_pass": HighPassFilter,
    "scale": ScaleFilter,
    "rolling_mean": RollingMeanFilter,
    "median": RollingMedianFilter,
    "savitzky_golay": SavitzkyGolayFilter,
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


_COMPARISONS = ("gt", "gte", "lt", "lte", "eq", "neq")


def _across(statistic: str, signals: list[pl.Series]) -> pl.Series:
    """One statistic of several signals at each sample. A sample missing from any of them is missing from the result."""
    names = [f"_{i}" for i in range(len(signals))]
    frame = pl.DataFrame(
        [s.cast(pl.Float64).alias(n) for n, s in zip(names, signals, strict=True)]
    )
    values = pl.concat_list(names)
    match statistic:
        case "mean":
            result = values.list.mean()
        case "sum":
            result = values.list.sum()
        case "median":
            result = values.list.median()
        case "min":
            result = values.list.min()
        case "max":
            result = values.list.max()
        case "standard_deviation":
            result = values.list.std()
        case "norm":
            result = pl.sum_horizontal(pl.col(n).pow(2) for n in names).sqrt()
        case _:
            result = pl.col(names[0])
    missing = pl.any_horizontal(pl.col(n).is_null() for n in names)
    return frame.select(
        pl.when(missing).then(None).otherwise(result).alias("_s")
    ).to_series()


class LabExecutor:
    """
    Execute a LiteGraph filter graph against a Polars DataFrame.

    Usage::

        executor = LabExecutor(graph_dict)
        outputs  = executor.execute(df)   # {label: pl.Series}
    """

    def __init__(self, graph: dict[str, Any]) -> None:
        # refuses a malformed graph; settings stay as written, so older labs still run
        LabGraph.model_validate(graph)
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
        self.time: pl.Series | None = None
        """The times of the samples of the last run."""

    def _skip(self, reason: str | Exception) -> None:
        """Notes why the node being run is passing its input through."""
        if isinstance(reason, ValidationError):
            reason = "; ".join(
                f"{'.'.join(map(str, error['loc']))}: {error['msg']}"
                for error in reason.errors()
            )
        if self.running is not None:
            self.passed_through[self.running] = str(reason)

    # ── public helpers ────────────────────────────────────────────────────────

    @staticmethod
    def _bare_type(node: dict[str, Any]) -> str:
        """Strip the LiteGraph category prefix, e.g. 'Signal/signal_in' → 'signal_in'."""
        return str(node.get("type", "")).split("/")[-1]

    @property
    def signal_in_columns(self) -> list[str]:
        """Column names used by all Signal In nodes - used for validation."""
        return [
            n.get("properties", {}).get("column", "")
            for n in self.nodes.values()
            if self._bare_type(n) == "signal_in"
        ]

    @property
    def frame_columns(self) -> list[str]:
        """The quaternion and origin signals that Rotation and Translation nodes name."""
        return [
            column
            for n in self.nodes.values()
            if self._bare_type(n) in ("rotation", "translation")
            for key in ("quat_col", "origin_col")
            if (column := n.get("properties", {}).get(key))
        ]

    @property
    def variable_names(self) -> set[str]:
        """The trial values that Variable nodes give, those of held templates included."""
        names: set[str] = set()
        for n in self.nodes.values():
            props = n.get("properties", {})
            if self._bare_type(n) == "variable":
                names.add(str(props.get("name") or TRIAL_NUMBER))
            elif self._bare_type(n) == "template_ref" and props.get("graph"):
                names |= LabExecutor(props["graph"]).variable_names
        return names

    @property
    def template_names(self) -> list[str]:
        """The saved templates that Template nodes were picked from."""
        return [
            name
            for n in self.nodes.values()
            if self._bare_type(n) == "template_ref"
            if (name := n.get("properties", {}).get("name"))
        ]

    @property
    def frame_dependencies(self) -> set[str]:
        """
        Parquet columns required by any Rotation or Translation node in this
        graph: the quaternion's x/y/z/w components (Rotation only, when set),
        the origin's x/y/z components (when set), and the x/y/z siblings of
        the vector feeding the node's input (which must come directly from a
        Signal In node - see the rotation/translation handling note in
        `_apply`).
        """
        deps: set[str] = set()
        for node in self.nodes.values():
            if self._bare_type(node) not in ("rotation", "translation"):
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
        """
        Metadata declared on each Signal Out node, keyed by output label.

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
        spectral: set[int] = set()

        for nid in self._topo_sort():
            self.running = nid
            node = self.nodes[nid]
            ntype = self._bare_type(node)
            props = node.get("properties", {})
            if ntype == "fft" or any(
                self.links[port["link"]][1] in spectral
                for port in node.get("inputs", [])
                if port.get("link") in self.links
            ):
                spectral.add(nid)

            if ntype == "signal_in":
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
                value = float(props.get("value", 0.0))
                slot_data[nid][0] = pl.Series(
                    name="const", values=[value] * len(df), dtype=pl.Float64
                )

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
                sub = LabExecutor(template_graph)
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
                # map Template Out labels to parent output slots by position
                for i, label in enumerate(sub.template_out_labels):
                    if label in sub_outputs:
                        slot_data[nid][i] = sub_outputs[label]

            elif ntype in ("across_signals", "norm"):
                inputs = [
                    s
                    for i in range(len(node.get("inputs", [])))
                    if (s := self._get_input(node, i, slot_data)) is not None
                ]
                if not inputs:
                    continue
                statistic = (
                    "norm" if ntype == "norm" else props.get("statistic") or "mean"
                )
                slot_data[nid][0] = _across(str(statistic), inputs)

            elif ntype == "fft":
                signal = self._get_input(node, 0, slot_data)
                if signal is None:
                    continue
                if self.time is None:
                    self._skip("It needs the time signal.")
                    continue
                try:
                    frequencies, amplitudes = spectrum(
                        signal,
                        self.time,
                        str(props.get("window") or "hann"),
                        bool(props.get("remove_mean", True)),
                    )
                except ValueError as exc:
                    self._skip(exc)
                    continue
                # a spectrum has fewer rows than the trial, and a signal needs one for each
                for slot, values in enumerate((amplitudes, frequencies)):
                    slot_data[nid][slot] = values.extend_constant(
                        None, len(df) - len(values)
                    )

            elif ntype == "inspector":
                self._inspect(nid, slot_data)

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
        self.spectral_outputs = set()
        for nid, node in self.nodes.items():
            if self._bare_type(node) == terminal:
                series = slot_data.get(nid, {}).get(0)
                if series is not None:
                    label = node.get("properties", {}).get("label") or f"out_{nid}"
                    outputs[label] = series
                    if nid in spectral:
                        self.spectral_outputs.add(label)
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
            ntype = operator if operator in _COMPARISONS else ""
        elif ntype == "over_time":
            ntype = f"stat_{props.get('statistic') or 'mean'}"
            props = {}

        # older labs hold one trig node per function
        if is_trig_func(ntype):
            filt = TrigFilter(func=ntype)
            tmp = pl.DataFrame({"_s": signal.cast(pl.Float64)})
            return tmp.with_columns(filt.apply(pl.col("_s")).alias("_s"))["_s"]

        # Individual comparison nodes - signal vs signal, returns 1.0/0.0
        if ntype in _COMPARISONS:
            if wrt is None:
                return signal
            a = signal.cast(pl.Float64)
            b = wrt.cast(pl.Float64)
            if ntype == "gt":
                return (a > b).cast(pl.Float64)
            if ntype == "gte":
                return (a >= b).cast(pl.Float64)
            if ntype == "lt":
                return (a < b).cast(pl.Float64)
            if ntype == "lte":
                return (a <= b).cast(pl.Float64)
            if ntype == "eq":
                return (a == b).cast(pl.Float64)
            return (a != b).cast(pl.Float64)

        # Two-input arithmetic (signal a op signal b)
        if ntype in ("add", "subtract", "multiply", "divide"):
            if wrt is None:
                return signal
            a = signal.cast(pl.Float64)
            b = wrt.cast(pl.Float64)
            if ntype == "add":
                return a + b
            if ntype == "subtract":
                return a - b
            if ntype == "multiply":
                return a * b
            # divide: propagate zero denominator as null (will become NaN in JSON)
            tmp = pl.DataFrame({"_a": a, "_b": b})
            return tmp.select(
                pl.when(pl.col("_b") != 0)
                .then(pl.col("_a") / pl.col("_b"))
                .otherwise(None)
                .cast(pl.Float64)
            ).to_series()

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

        cls = _FILTER_MAP.get(ntype)
        if cls is None:
            self._skip("It has no operation to run.")
            return signal

        # Strip None values so Pydantic uses field defaults
        clean = {k: v for k, v in props.items() if v is not None}
        try:
            filt = cls(**clean)
        except Exception as exc:
            self._skip(exc)
            return signal

        tmp = pl.DataFrame({"_s": signal.cast(pl.Float64)})
        ctx = filt.apply_with_context(tmp["_s"], df)
        if ctx is not None:
            return ctx
        tmp = tmp.with_columns(filt.apply(pl.col("_s")).alias("_s"))
        return tmp["_s"]
