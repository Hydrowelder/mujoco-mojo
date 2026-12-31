# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""A Signal Lab written as Python: one function for each lab, `<lab>_signals(df, column_metadata)`, that adds the lab's outputs to a trial's telemetry as `Lab/<lab>/<label>`, so a script can use them as the Dojo does.

It is a snippet to paste into a `post_process.py` that has `import mujoco_mojo as mojo`, so it has no imports and reaches Mojo through `mojo`. Each node becomes one statement that calls what the Lab itself calls: the filter classes, `calculus`, `logic`, `expression`, `signals` and `frequency` of `mojo.utils.filters`.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Callable, Collection, Iterable, Mapping
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ValidationError

from mujoco_mojo.utils.defaults import TIME_COLUMN_NAME
from mujoco_mojo.utils.filters import expression
from mujoco_mojo.utils.filters.filters import (
    BaseFilter,
    RotationFilter,
    TranslationFilter,
    TrigFilter,
    TrimFilter,
    is_trig_func,
)
from mujoco_mojo.utils.filters.logic import parse_cases
from mujoco_mojo.utils.filters.signals import ARITHMETIC, COMPARISONS
from mujoco_mojo.utils.layers.dojo import lab_run
from mujoco_mojo.utils.layers.dojo.lab_executor import FILTER_NODES, LabExecutor
from mujoco_mojo.utils.layers.dojo.lab_graph import (
    ExpressionSettings,
    LabGraph,
    LabNode,
    LogicSettings,
    MatchSettings,
    TimingSettings,
)
from mujoco_mojo.utils.layers.dojo.script_source import literal, nest
from mujoco_mojo.utils.layers.dojo.validation import validation_summary
from mujoco_mojo.utils.signal_metadata import ColumnMetadata

__all__ = [
    "LabScriptError",
    "call_statement",
    "function_name",
    "read_graphs",
    "render_lab_functions",
]

_FILTERS = "mojo.utils.filters"
_TIME = f"df[{literal(TIME_COLUMN_NAME)}]"

_FRAME_FILTERS: dict[str, type[BaseFilter]] = {
    "rotation": RotationFilter,
    "translation": TranslationFilter,
}


class LabScriptError(ValueError):
    """Why a lab cannot be written as a script, in words for the person who built it."""


def function_name(lab: str) -> str:
    """The name of the function that holds the lab `lab`: its name as an identifier, and `_signals`."""
    tag = re.sub(r"[^a-z0-9]+", "_", lab.lower()).strip("_") or "lab"
    return f"{'lab_' if tag[0].isdigit() else ''}{tag}_signals"


def call_statement(lab: str) -> str:
    """The statement that adds the lab's outputs to `df` and their metadata to `column_metadata`."""
    return f"df, column_metadata = {function_name(lab)}(df, column_metadata)"


def _clean(properties: Mapping[str, Any]) -> dict[str, Any]:
    """What a node sets: an empty box is a setting that is not set."""
    return {k: v for k, v in properties.items() if v not in (None, "")}


def _built[M: BaseModel](node: LabNode, model: type[M]) -> M:
    """The settings of `node` as `model`, or a refusal that says what is wrong."""
    try:
        return model(**_clean(node.properties))
    except ValidationError as exc:
        raise LabScriptError(
            f"n{node.id} ({node.kind}) has a setting that is not valid, {validation_summary(exc)}."
        ) from None


class _Source:
    """The statements and reads of one lab's function, which its templates add to."""

    def __init__(self) -> None:
        self.lines: list[str] = []
        self.reads: list[str] = []
        """The labs whose outputs it reads, which its function calls first."""

    def say(
        self, target: str, head: str, args: list[str] | None = None, tail: str = ""
    ) -> str:
        """Writes `target = head(args)tail`, wrapped when it is long, and gives `target`."""
        call = head if args is None else nest(head, args, 4, f"{target} = ", tail)
        first, *rest = f"{target} = {call}{tail}".split("\n")
        self.lines.extend([f"    {first}", *rest])
        return target


class _Writer:
    """Writes the nodes of one graph, a lab or a template, that reach its outputs."""

    def __init__(
        self,
        graph: LabGraph,
        source: _Source,
        prefix: str = "",
        ports: Mapping[str, str | None] | None = None,
    ) -> None:
        self.graph = graph
        self.source = source
        self.prefix = prefix
        self.ports = ports
        """The variable for each Template In label, when this is a template."""
        self.values: dict[tuple[int, int], str] = {}
        self.outputs: dict[str, str] = {}
        """The variable of each output, by label."""
        self.out_nodes: dict[str, LabNode] = {}

    def write(self) -> None:
        terminal = "signal_out" if self.ports is None else "template_out"
        ends = [node for node in self.graph.nodes if node.kind == terminal]
        for node in self._in_order(self._reaching(ends)):
            if node.bypassed:
                self.values[node.id, 0] = self._needs(node, 0)
            else:
                self._node(node)

    def _slots(self, node: LabNode) -> list[int]:
        """The inputs a node reads: a bypassed one reads only its first."""
        return list(range(len(node.inputs)))[: 1 if node.bypassed else None]

    def _origin(self, node: LabNode, slot: int) -> int | None:
        if slot >= len(node.inputs) or (link_id := node.inputs[slot].link) is None:
            return None
        link = self.graph.link(link_id)
        return None if link is None else link.origin

    def _reaching(self, ends: list[LabNode]) -> set[int]:
        """The nodes whose values reach one of `ends`, so what only an Inspector looks at is left out."""
        found: set[int] = set()
        waiting = [node.id for node in ends]
        while waiting:
            node_id = waiting.pop()
            node = self.graph.node(node_id)
            if node is None or node_id in found:
                continue
            found.add(node_id)
            waiting.extend(
                origin
                for slot in self._slots(node)
                if (origin := self._origin(node, slot)) is not None
            )
        return found

    def _in_order(self, wanted: set[int]) -> list[LabNode]:
        """The wanted nodes, each after the ones it reads."""
        placed: list[LabNode] = []
        done: set[int] = set()
        visiting: set[int] = set()

        def place(node_id: int) -> None:
            node = self.graph.node(node_id)
            if node is None or node_id in done:
                return
            if node_id in visiting:
                raise LabScriptError(
                    "The lab has a loop, so it has no order to run in."
                )
            visiting.add(node_id)
            for slot in self._slots(node):
                if (origin := self._origin(node, slot)) is not None:
                    place(origin)
            visiting.discard(node_id)
            done.add(node_id)
            placed.append(node)

        for node_id in sorted(wanted):
            place(node_id)
        return placed

    def _wired(self, node: LabNode, slot: int) -> str | None:
        if slot >= len(node.inputs) or (link_id := node.inputs[slot].link) is None:
            return None
        link = self.graph.link(link_id)
        if link is None:
            return None
        return self.values.get((link.origin, link.origin_slot))

    def _needs(self, node: LabNode, slot: int) -> str:
        found = self._wired(node, slot)
        if found is None:
            raise LabScriptError(
                f"n{node.id} ({node.kind}) has an input that is not wired."
            )
        return found

    def _every(self, node: LabNode) -> list[str]:
        found = [
            value
            for slot in range(len(node.inputs))
            if (value := self._wired(node, slot))
        ]
        if not found:
            raise LabScriptError(f"n{node.id} ({node.kind}) has nothing wired in.")
        return found

    def _node(self, node: LabNode) -> None:
        kind, properties = node.kind, node.properties
        name = f"{self.prefix}{kind}_{node.id}"
        say = self.source.say
        out = self.values

        if kind == "signal_in":
            column = str(properties.get("column") or "")
            if not column:
                raise LabScriptError(f"n{node.id} (signal_in) has no signal chosen.")
            if read := lab_run.split_lab_column(column):
                self.source.reads.append(read[0])
            out[node.id, 0] = say(name, f"df[{literal(column)}].cast(float)")
        elif kind == "constant":
            value = float(properties.get("value", 0.0))
            args = [literal(value), "len(df)"]
            out[node.id, 0] = say(name, f"{_FILTERS}.signals.constant", args)
        elif kind == "variable":
            raise LabScriptError(
                f"n{node.id} (variable) reads a value of the trial, which a script does not have yet."
            )
        elif kind == "template_in":
            label = str(properties.get("label") or f"in_{node.id}")
            found = (self.ports or {}).get(label)
            args = ["0.0", "len(df)"]
            out[node.id, 0] = found or say(name, f"{_FILTERS}.signals.constant", args)
        elif kind in ("signal_out", "template_out"):
            label = str(properties.get("label") or f"out_{node.id}")
            self.outputs[label] = self._needs(node, 0)
            self.out_nodes[label] = node
        elif kind == "template_ref":
            self._template(node, name)
        elif kind == "expression":
            out[node.id, 0] = self._expression(node, name)
        elif kind == "trim":
            out[node.id, 0] = self._trim(node, name)
        elif kind == "select":
            args = self._every(node)
            if len(args) < 3:
                raise LabScriptError(f"n{node.id} (select) needs three inputs wired.")
            out[node.id, 0] = say(name, f"{_FILTERS}.logic.select", args[:3])
        elif kind == "match":
            settings = _built(node, MatchSettings)
            # a result left unwired in the middle never matches
            results = [self._wired(node, slot) for slot in range(1, len(node.inputs))]
            while results and results[-1] is None:
                results.pop()
            if not results:
                raise LabScriptError(
                    f"n{node.id} (match) has no signal wired to match."
                )
            try:
                cases = parse_cases(settings.cases)
            except ValueError as exc:
                raise LabScriptError(f"n{node.id} (match) {exc}") from None
            args = [
                self._needs(node, 0),
                literal(cases),
                f"[{', '.join(r or 'None' for r in results)}]",
                literal(settings.otherwise),
            ]
            out[node.id, 0] = say(name, f"{_FILTERS}.logic.match", args)
        elif kind == "logic":
            operator = _built(node, LogicSettings).operator
            args = [literal(operator), f"[{', '.join(self._every(node))}]"]
            out[node.id, 0] = say(name, f"{_FILTERS}.logic.combine", args)
        elif kind == "not":
            args = [self._needs(node, 0)]
            out[node.id, 0] = say(name, f"{_FILTERS}.logic.invert", args)
        elif kind == "timing":
            out[node.id, 0] = self._timing(node, name)
        elif kind in ("across_signals", "norm"):
            statistic = "norm" if kind == "norm" else properties.get("statistic")
            args = [
                literal(str(statistic or "mean")),
                f"[{', '.join(self._every(node))}]",
            ]
            out[node.id, 0] = say(name, f"{_FILTERS}.signals.across", args)
        elif kind == "fft":
            self._fft(node, name)
        elif kind not in ("inspector", "note"):
            out[node.id, 0] = self._operation(node, name)

    def _template(self, node: LabNode, name: str) -> None:
        held = node.properties.get("graph")
        if not held:
            raise LabScriptError(f"n{node.id} (template_ref) holds no template.")
        inner = LabGraph.model_validate(held)
        in_labels = [
            str(n.properties.get("label") or f"in_{n.id}")
            for n in inner.nodes
            if n.kind == "template_in"
        ]
        out_labels = [
            str(n.properties.get("label") or f"out_{n.id}")
            for n in inner.nodes
            if n.kind == "template_out"
        ]
        ports = {label: self._wired(node, slot) for slot, label in enumerate(in_labels)}
        writer = _Writer(inner, self.source, f"{name}_", ports)
        writer.write()
        for slot, label in enumerate(out_labels):
            if label in writer.outputs:
                self.values[node.id, slot] = writer.outputs[label]

    def _expression(self, node: LabNode, name: str) -> str:
        text = _built(node, ExpressionSettings).expression
        labels = [slot.label for slot in node.inputs]
        try:
            tree = expression.parse(text)
            expression.check_labels(tree, labels)
            used = sorted(expression.names(tree))
        except expression.ExpressionError as exc:
            raise LabScriptError(f"n{node.id} (expression): {exc}") from None
        slots = expression.input_slots(labels)
        variables: list[str] = []
        for read in used:
            if read == expression.TIME_NAME:
                variables.append(f'"{read}": {_TIME}')
            elif read in slots:
                found = self._wired(node, slots[read])
                if found is None:
                    raise LabScriptError(
                        f"n{node.id} (expression) uses {read}, which is not wired."
                    )
                variables.append(f'"{read}": {found}')
            else:
                raise LabScriptError(f'n{node.id} (expression) has no "{read}".')
        args = [
            f"{_FILTERS}.expression.parse({literal(text)})",
            "{" + ", ".join(variables) + "}",
            "len(df)",
        ]
        return self.source.say(name, f"{_FILTERS}.expression.evaluate", args)

    def _trim(self, node: LabNode, name: str) -> str:
        settings = _built(node, TrimFilter)
        args = [self._needs(node, 0)]
        if settings.start is not None or settings.end is not None:
            args.append(f"time={_TIME}")
        if settings.start is not None:
            args.append(f"start={literal(settings.start)}")
        if settings.end is not None:
            args.append(f"end={literal(settings.end)}")
        if (condition := self._wired(node, 1)) is not None:
            args.append(f"where={condition}")
        if settings.equals is not None:
            args.append(f"equals={literal(settings.equals)}")
        return self.source.say(name, f"{_FILTERS}.logic.trim", args)

    def _timing(self, node: LabNode, name: str) -> str:
        settings = _built(node, TimingSettings)
        args = [self._needs(node, 0)]
        if settings.mode == "held":
            args += [_TIME, literal(settings.seconds)]
        return self.source.say(name, f"{_FILTERS}.logic.{settings.mode}", args)

    def _fft(self, node: LabNode, name: str) -> None:
        args = [self._needs(node, 0), _TIME]
        if (window := str(node.properties.get("window") or "hann")) != "hann":
            args.append(f"window={literal(window)}")
        if not node.properties.get("remove_mean", True):
            args.append("remove_mean=False")
        amplitude, frequency = f"{name}_amplitude", f"{name}_frequency"
        self.source.say(
            f"{amplitude}, {frequency}", f"{_FILTERS}.frequency.padded_spectrum", args
        )
        self.values[node.id, 0], self.values[node.id, 1] = amplitude, frequency

    def _operation(self, node: LabNode, name: str) -> str:
        """What a node that does one operation writes: a filter, a comparison, arithmetic or a rate."""
        kind, properties = node.kind, node.properties
        signal = self._needs(node, 0)
        # a node with a choice is the one operation chosen
        if kind == "compare":
            kind = str(properties.get("operator") or "gt")
            if kind not in COMPARISONS:
                raise LabScriptError(f'n{node.id} (compare) has no operator "{kind}".')
        elif kind == "over_time":
            kind = f"stat_{properties.get('statistic') or 'mean'}"
            properties = {}

        if kind in COMPARISONS or kind in ARITHMETIC:
            other = self._wired(node, 1)
            if other is None:
                return signal
            module = "compare" if kind in COMPARISONS else "arithmetic"
            args = [literal(kind), signal, other]
            return self.source.say(name, f"{_FILTERS}.signals.{module}", args)

        if kind in ("derivative", "integral"):
            args = [signal, f"time={_TIME}"]
            if (wrt := self._wired(node, 1)) is not None:
                args.append(f"wrt={wrt}")
            dt = float(properties.get("dt", 0.001)) or 0.001
            if not math.isclose(dt, 0.001):
                args.append(f"dt={literal(dt)}")
            return self.source.say(name, f"{_FILTERS}.calculus.{kind}", args)

        if is_trig_func(kind):
            filt: BaseFilter = TrigFilter(func=kind)
        else:
            cls = FILTER_NODES.get(kind) or _FRAME_FILTERS.get(kind)
            if cls is None:
                raise LabScriptError(f"n{node.id} ({kind}) has no script yet.")
            try:
                filt = cls(**_clean(properties))
            except ValidationError as exc:
                raise LabScriptError(
                    f"n{node.id} ({kind}) has a setting that is not valid, {validation_summary(exc)}."
                ) from None
        given = filt.model_dump(
            mode="json",
            by_alias=False,
            exclude={"type", "enabled"},
            exclude_defaults=True,
        )
        args = [f"{key}={literal(value)}" for key, value in given.items()]
        return self.source.say(
            name,
            f"{_FILTERS}.{type(filt).__name__}",
            args,
            tail=f".filtered({signal}, df)",
        )


def _function(lab: str, graph: Mapping[str, Any]) -> str:
    """The source of the function that holds one lab."""
    source = _Source()
    writer = _Writer(LabGraph.model_validate(graph), source)
    writer.write()
    if not writer.outputs:
        raise LabScriptError(f'"{lab}" has no Signal Out wired, so it makes nothing.')

    title = lab.replace('"', "'").replace("`", "'")
    lines = [
        f"def {function_name(lab)}(",
        "    df: mojo.utils.MojoDataFrame,",
        "    column_metadata: dict[str, mojo.utils.ColumnMetadata],",
        ") -> tuple[mojo.utils.MojoDataFrame, dict[str, mojo.utils.ColumnMetadata]]:",
        f'    """The signals of the Signal Lab `{title}`, added to `df` as `Lab/{title}/<label>`."""',
        *(
            f"    {call_statement(read)}"
            for read in dict.fromkeys(source.reads)
            if read != lab
        ),
        *source.lines,
        "    df = df.with_columns(",
        *(
            f"        {var}.alias({literal(lab_run.lab_column(lab, label))}),"
            for label, var in writer.outputs.items()
        ),
        "    )",
    ]

    # only the metadata the executor would keep, as the node holds it
    kept = LabExecutor(dict(graph)).output_metadata
    described = {
        label: {
            key: node.properties[key]
            for key in ColumnMetadata.model_fields
            if node.properties.get(key) not in (None, "")
        }
        for label, node in writer.out_nodes.items()
        if label in kept
    }
    if described:
        lines += ["    column_metadata = {", "        **column_metadata,"]
        for label, raw in described.items():
            column = literal(lab_run.lab_column(lab, label))
            call = nest(
                "mojo.utils.ColumnMetadata.validated", [literal(raw)], 8, f"{column}: "
            )
            lines.append(f"        {column}: {call},")
        lines.append("    }")
    lines.append("    return df, column_metadata")
    return "\n".join(lines) + "\n"


class LabFunctions(BaseModel):
    """The functions of the labs a script uses, and the labs it could not write."""

    source: str = ""
    """The functions, each lab once, each after the labs it calls."""

    written: list[str] = []
    """The labs that have a function, as the script calls them."""

    refused: dict[str, str] = {}
    """Why each of the other labs has none."""


def lab_functions(
    names: Collection[str], resolve: Callable[[str], Path]
) -> LabFunctions:
    """The functions of the saved labs `names`, and for each that cannot be written, why: it is not saved, or it has a node a script cannot do."""
    graphs: dict[str, Mapping[str, Any]] = {}
    written: list[str] = []
    refused: dict[str, str] = {}
    for name in dict.fromkeys(names):
        try:
            found = read_graphs([name], resolve)
            render_lab_functions([name], found)
        except LabScriptError as exc:
            refused[name] = str(exc)
            continue
        graphs.update(found)
        written.append(name)
    source = render_lab_functions(written, graphs) if written else ""
    return LabFunctions(source=source, written=written, refused=refused)


def labs_read(columns: Iterable[str]) -> list[str]:
    """The labs whose outputs `columns` hold, in the order they are first read."""
    return list(
        dict.fromkeys(read[0] for c in columns if (read := lab_run.split_lab_column(c)))
    )


def _signals_read(graph: Mapping[str, Any]) -> list[str]:
    """The signals the Signal In nodes of a lab read."""
    return [
        str(node.get("properties", {}).get("column", ""))
        for node in graph.get("nodes", [])
        if str(node.get("type", "")).endswith("/signal_in")
    ]


def read_graphs(
    names: Collection[str],
    resolve: Callable[[str], Path],
    given: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Mapping[str, Any]]:
    """The graphs of the labs `names` and of every lab whose outputs they read, saved ones read from `resolve(name)`.

    `given` holds graphs that stand in for the saved ones, such as the one on the canvas.

    Returns:
        The graphs, by lab name.

    Raises:
        LabScriptError: If a lab is not saved or cannot be read.

    """
    found: dict[str, Mapping[str, Any]] = {}
    waiting = list(names)
    while waiting:
        name = waiting.pop()
        if name in found:
            continue
        if given and name in given:
            found[name] = given[name]
        else:
            path = resolve(name)
            if not path.exists():
                raise LabScriptError(f'The lab "{name}" is not saved.')
            try:
                found[name] = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                raise LabScriptError(
                    f'The lab "{name}" cannot be read: {exc}'
                ) from None
        waiting.extend(
            read[0]
            for column in _signals_read(found[name])
            if (read := lab_run.split_lab_column(column))
        )
    return found


def render_lab_functions(
    names: Collection[str], graphs: Mapping[str, Mapping[str, Any]]
) -> str:
    """The source of the functions of the labs `names` and of every lab whose outputs they read, each after the ones it calls.

    `graphs` has every saved lab by name.

    Returns:
        The source.

    Raises:
        LabScriptError: If a lab cannot be written, or one is not in `graphs`.

    """
    for name in names:
        if name not in graphs:
            raise LabScriptError(f'There is no saved lab "{name}".')
    reads = {name: _signals_read(graph) for name, graph in graphs.items()}
    wanted: set[str] = set()
    waiting = list(names)
    while waiting:
        name = waiting.pop()
        if name in wanted:
            continue
        wanted.add(name)
        waiting.extend(
            read[0]
            for column in reads[name]
            if (read := lab_run.split_lab_column(column)) and read[0] in graphs
        )
    order = [name for name in lab_run.dependency_order(reads) if name in wanted]

    taken: dict[str, str] = {}
    for name in order:
        if (other := taken.setdefault(function_name(name), name)) != name:
            raise LabScriptError(
                f'The labs "{other}" and "{name}" would both be the function {function_name(name)}.'
            )
    return "\n\n".join(_function(name, graphs[name]) for name in order)
