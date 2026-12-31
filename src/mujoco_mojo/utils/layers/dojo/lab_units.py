# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""The units of what a Signal Lab makes, worked out from the units of the signals it reads.

Each node output is given a pint unit, only a dimension, or nothing when it cannot be told. No value is ever converted: a lab that adds `m` to `mm` adds the numbers, so its result has no unit, and that is reported.
"""

from __future__ import annotations

import ast
import math
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import pint
from pydantic import BaseModel, ConfigDict

from mujoco_mojo.stochas import ureg
from mujoco_mojo.utils.defaults import TIME_COLUMN_NAME
from mujoco_mojo.utils.filters import expression
from mujoco_mojo.utils.layers.dojo.lab_graph import NODE_TYPES, LabGraph, LabNode
from mujoco_mojo.utils.layers.dojo.lab_variables import TRIAL_NUMBER, variable_column
from mujoco_mojo.utils.signal_metadata import ColumnMetadata

__all__ = [
    "RULES",
    "Measure",
    "UnitWarning",
    "agrees",
    "current_unit",
    "derive",
    "fed",
    "mismatches",
]


class Measure(BaseModel):
    """What is known of the units of one node output: a unit, or only its dimension."""

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    unit: Any = None
    """The pint unit, or None when only the dimension is known."""

    dimensionality: Any
    """The pint dimensionality."""

    @classmethod
    def of(cls, unit: Any) -> Measure:
        """The measure of a unit."""
        return cls(unit=unit, dimensionality=unit.dimensionality)

    @property
    def unit_text(self) -> str | None:
        """The unit as it is written into metadata, or None when only the dimension is known."""
        if self.unit is None:
            return None
        if self.unit == ureg.dimensionless:
            return "dimensionless"
        compact = f"{self.unit:~C}"
        return compact if compact.isascii() else str(self.unit)

    @property
    def text(self) -> str:
        """The unit as written, else its dimension."""
        return self.unit_text or str(self.dimensionality)


class UnitWarning(BaseModel):
    """Units that did not agree somewhere in a graph."""

    node: int
    """The node of the graph it is about. For one inside a template, the template's node."""

    message: str
    """What is wrong, to be shown on that node."""

    text: str
    """What is wrong, naming the node."""


def _read(meta: ColumnMetadata | None) -> Measure | None:
    """The measure a signal's metadata gives it."""
    if meta is None:
        return None
    try:
        if meta.unit:
            return Measure.of(ureg.parse_units(meta.unit))
        if meta.dimension:
            return Measure(dimensionality=ureg.get_dimensionality(meta.dimension))
    except (pint.PintError, ValueError):
        return None
    return None


def _frequency(metadata: Mapping[str, ColumnMetadata]) -> Measure:
    """The measure of a spectrum's frequencies: one over the unit of the trial's time."""
    time = _read(metadata.get(TIME_COLUMN_NAME))
    unit = ureg.second if time is None or time.unit is None else time.unit
    return Measure.of(ureg.hertz if unit == ureg.second else unit**-1)


_Inputs = Sequence[Measure | None]
_Rule = Callable[[LabNode, _Inputs], Measure | None]

_DIMENSIONLESS = Measure.of(ureg.dimensionless)


def _keep(node: LabNode, inputs: _Inputs) -> Measure | None:
    return inputs[0] if inputs else None


def _pure(node: LabNode, inputs: _Inputs) -> Measure | None:
    return _DIMENSIONLESS


def _unknown(node: LabNode, inputs: _Inputs) -> Measure | None:
    return None


def _combine(inputs: _Inputs, operation: Callable[[Any, Any], Any]) -> Measure | None:
    if len(inputs) < 2 or inputs[0] is None or inputs[1] is None:
        return None
    a, b = inputs[0], inputs[1]
    dimensionality = operation(a.dimensionality, b.dimensionality)
    if a.unit is None or b.unit is None:
        return Measure(dimensionality=dimensionality)
    return Measure(unit=operation(a.unit, b.unit), dimensionality=dimensionality)


def _product(node: LabNode, inputs: _Inputs) -> Measure | None:
    return _combine(inputs, lambda a, b: a * b)


def _quotient(node: LabNode, inputs: _Inputs) -> Measure | None:
    return _combine(inputs, lambda a, b: a / b)


def _power(node: LabNode, inputs: _Inputs) -> Measure | None:
    base = inputs[0] if inputs else None
    if base is None:
        return None
    try:
        exponent = float(node.properties.get("exponent", 2.0))
    except (TypeError, ValueError):
        return None
    return Measure(
        unit=None if base.unit is None else base.unit**exponent,
        dimensionality=base.dimensionality**exponent,
    )


def _scaled(node: LabNode, inputs: _Inputs) -> Measure | None:
    # a factor may be a unit conversion, such as 57.3 from rad to deg, so only a shift keeps the unit
    try:
        factor = float(node.properties.get("factor", 1.0))
    except (TypeError, ValueError):
        return None
    return _keep(node, inputs) if math.isclose(factor, 1.0) else None


def _trig(node: LabNode, inputs: _Inputs) -> Measure | None:
    func = str(node.properties.get("func") or "sin")
    if func in ("asin", "acos", "atan", "radians"):
        return Measure.of(ureg.radian)
    if func == "degrees":
        return Measure.of(ureg.degree)
    return _DIMENSIONLESS


RULES: dict[str, _Rule] = {
    "signal_in": _unknown,
    "signal_out": _keep,
    "constant": _unknown,
    "variable": _unknown,
    "low_pass": _keep,
    "high_pass": _keep,
    "rolling_mean": _keep,
    "median": _keep,
    "savitzky_golay": _keep,
    "frequency_filter": _keep,
    "gaussian": _keep,
    "hampel": _keep,
    "detrend": _keep,
    "rolling_stat": _keep,
    "scale": _scaled,
    "absolute_value": _keep,
    "log": _pure,
    "exp": _pure,
    "power": _power,
    "trig": _trig,
    "sign": _pure,
    "compare": _pure,
    "clip": _keep,
    "deadband": _keep,
    "wrap": _keep,
    "taring": _keep,
    "normalize": _pure,
    "round": _keep,
    "trim": _keep,
    "select": _keep,
    "match": _keep,
    # worked out from its text in `derive`
    "expression": _unknown,
    "logic": _pure,
    "not": _pure,
    "timing": _pure,
    "over_time": _keep,
    "across_signals": _keep,
    "sort": _keep,
    "reverse": _keep,
    "rotation": _keep,
    "translation": _keep,
    "add": _keep,
    "subtract": _keep,
    "multiply": _product,
    "divide": _quotient,
    "derivative": _quotient,
    "integral": _product,
    "fft": _keep,
    "inspector": _unknown,
    "note": _unknown,
    "template_in": _unknown,
    "template_out": _keep,
    "template_ref": _unknown,
}
"""How each node's output follows from its inputs. `signal_in` is read from metadata instead, and `add`, `subtract` and `across_signals` also need their inputs to agree (`_AGREEING`), as `select` needs of its `then` and `else`."""

_AGREEING = ("add", "subtract", "across_signals")


def _agreed(
    node: LabNode,
    inputs: _Inputs,
    constants: Sequence[bool],
    warnings: list[UnitWarning],
) -> Measure | None:
    """The measure shared by the inputs of a sum or the like. A constant takes the others' measure."""
    known = [m for m, constant in zip(inputs, constants) if not constant]
    present = [m for m in known if m is not None]
    if not present or len(present) != len(known):
        return None
    first = present[0]
    for other in present[1:]:
        same = (
            first.dimensionality == other.dimensionality
            if first.unit is None or other.unit is None
            else first.unit == other.unit
        )
        if not same:
            found = (
                f"combines {first.text} with {other.text}, and no value is converted."
            )
            warnings.append(
                UnitWarning(
                    node=node.id,
                    message=f"It {found}",
                    text=f"n{node.id} ({node.kind}) {found}",
                )
            )
            return None
    return first


_Term = tuple[Measure | None, bool]
"""What part of an expression measures, and whether it is made of numbers alone."""

# functions whose result measures what their argument does
_KEEPS_UNIT = ("abs", "floor", "ceil", "round")


def _raised(base: _Term, exponent: ast.expr) -> _Term:
    """The measure of `base` to the power of `exponent`, known only for a number."""
    measure, constant = base
    if measure is None or measure.dimensionality == _DIMENSIONLESS.dimensionality:
        return measure, constant and not expression.names(exponent)
    if expression.names(exponent):
        return None, False
    power = expression.evaluate(exponent, {}, 1)[0]
    if power is None:
        return None, False
    dimensionality = measure.dimensionality**power
    unit = None if measure.unit is None else measure.unit**power
    return Measure(unit=unit, dimensionality=dimensionality), constant


def _term(
    node: LabNode,
    tree: ast.expr,
    variables: Mapping[str, _Term],
    warnings: list[UnitWarning],
) -> _Term:
    """The measure of a parsed expression, from those of the names it reads."""

    def of(part: ast.expr) -> _Term:
        return _term(node, part, variables, warnings)

    def agreed(terms: list[_Term]) -> _Term:
        if all(constant for _, constant in terms):
            return _DIMENSIONLESS, True
        measures, constants = zip(*terms)
        return _agreed(node, measures, constants, warnings), False

    def product(a: _Term, b: _Term, operation: Callable[[Any, Any], Any]) -> _Term:
        return _combine((a[0], b[0]), operation), a[1] and b[1]

    match tree:
        case ast.Constant():
            return _DIMENSIONLESS, True
        case ast.Name(id=name):
            if name in expression.CONSTANTS:
                return _DIMENSIONLESS, True
            return variables.get(name, (None, False))
        case ast.UnaryOp(operand=operand):
            return of(operand)
        case ast.BinOp(left=left, op=ast.Mult(), right=right):
            return product(of(left), of(right), lambda a, b: a * b)
        case ast.BinOp(left=left, op=ast.Div(), right=right):
            return product(of(left), of(right), lambda a, b: a / b)
        case ast.BinOp(left=left, op=ast.Pow(), right=right):
            return _raised(of(left), right)
        case ast.BinOp(left=left, right=right):
            return agreed([of(left), of(right)])
        case ast.Call(func=ast.Name(id="sqrt"), args=[value]):
            return _raised(of(value), ast.Constant(0.5))
        case ast.Call(func=ast.Name(id="cbrt"), args=[value]):
            return _raised(of(value), ast.Constant(1 / 3))
        case ast.Call(func=ast.Name(id="pow"), args=[base, exponent]):
            return _raised(of(base), exponent)
        case ast.Call(func=ast.Name(id="max" | "min"), args=args):
            return agreed([of(arg) for arg in args])
        case ast.Call(func=ast.Name(id=name), args=[value]) if name in _KEEPS_UNIT:
            return of(value)
    # comparisons, and functions of a pure number
    return _DIMENSIONLESS, False


def _expression(
    node: LabNode,
    variables: Mapping[str, _Term],
    warnings: list[UnitWarning],
) -> Measure | None:
    """The measure of what an Expression node gives, or None when its text cannot be read."""
    try:
        tree = expression.parse(str(node.properties.get("expression", "a")))
        return _term(node, tree, variables, warnings)[0]
    except (expression.ExpressionError, pint.PintError, ValueError, OverflowError):
        return None


def derive(
    graph: LabGraph,
    metadata: Mapping[str, ColumnMetadata],
    template_inputs: Mapping[str, Measure | None] | None = None,
) -> tuple[dict[tuple[int, int], Measure | None], list[UnitWarning]]:
    """The measure of every node output of `graph`, by node id and output slot, and what did not agree.

    `template_inputs` gives the measures wired into the Template In nodes, by label, when `graph` is a template that another lab holds.

    Returns:
        The measures and the warnings.

    """
    measures: dict[tuple[int, int], Measure | None] = {}
    warnings: list[UnitWarning] = []
    by_id = {node.id: node for node in graph.nodes}
    waiting = {node.id: 0 for node in graph.nodes}
    for link in graph.links:
        waiting[link.target] += 1
    ready = [node_id for node_id, count in waiting.items() if count == 0]

    while ready:
        node = by_id[ready.pop()]
        inputs: list[Measure | None] = []
        constants: list[bool] = []
        for slot in node.inputs:
            link = None if slot.link is None else graph.link(slot.link)
            if link is None:
                continue
            measure = measures.get((link.origin, link.origin_slot))
            inputs.append(measure)
            kind = by_id[link.origin].kind
            # a value with no unit, such as the trial number, is as good as a constant
            constants.append(
                kind == "constant" or (kind == "variable" and measure is None)
            )

        if node.bypassed:
            link = (
                None
                if not node.inputs or node.inputs[0].link is None
                else graph.link(node.inputs[0].link)
            )
            measures[node.id, 0] = (
                None if link is None else measures.get((link.origin, link.origin_slot))
            )
        elif node.kind == "signal_in":
            column = str(node.properties.get("column", ""))
            measure = _read(metadata.get(column))
            if measure is None and column == TIME_COLUMN_NAME:
                measure = Measure.of(ureg.second)
            measures[node.id, 0] = measure
        elif node.kind == "variable":
            name = str(node.properties.get("name") or TRIAL_NUMBER)
            measures[node.id, 0] = _read(metadata.get(variable_column(name)))
        elif node.kind == "template_in":
            label = str(node.properties.get("label", ""))
            measures[node.id, 0] = (template_inputs or {}).get(label)
        elif node.kind == "template_ref":
            for slot, measure in enumerate(_through(node, inputs, metadata, warnings)):
                measures[node.id, slot] = measure
        elif node.kind == "template_out":
            measures[node.id, 0] = _keep(node, inputs)
        elif node.kind == "fft":
            measures[node.id, 0] = _keep(node, inputs)
            measures[node.id, 1] = _frequency(metadata)
        elif node.kind == "expression":
            time = _read(metadata.get(TIME_COLUMN_NAME)) or Measure.of(ureg.second)
            read: dict[str, _Term] = {expression.TIME_NAME: (time, False)}
            # by slot, since an input left unwired keeps its name from the next
            labels = [slot.label for slot in node.inputs]
            for name, index in expression.input_slots(labels).items():
                slot = node.inputs[index]
                link = None if slot.link is None else graph.link(slot.link)
                if link is not None:
                    measure = measures.get((link.origin, link.origin_slot))
                    kind = by_id[link.origin].kind
                    read[name] = (
                        measure or (_DIMENSIONLESS if kind == "constant" else None),
                        kind == "constant",
                    )
            measures[node.id, 0] = _expression(node, read, warnings)
        elif node.kind in _AGREEING:
            measures[node.id, 0] = _agreed(node, inputs, constants, warnings)
        elif node.kind == "select":
            # the condition only chooses, so its own measure does not matter
            measures[node.id, 0] = (
                _agreed(node, inputs[1:], constants[1:], warnings)
                if len(inputs) == 3
                else None
            )
        elif node.kind == "match":
            # the selector only chooses, so the signals after it are what must agree
            wired = bool(node.inputs) and node.inputs[0].link is not None
            measures[node.id, 0] = (
                _agreed(node, inputs[1:], constants[1:], warnings)
                if wired and len(inputs) > 1
                else None
            )
        else:
            rule = RULES.get(node.kind, _unknown) if node.kind in NODE_TYPES else None
            try:
                measures[node.id, 0] = rule(node, inputs) if rule else None
            except (pint.PintError, ValueError, OverflowError):
                measures[node.id, 0] = None

        for link in graph.links:
            if link.origin == node.id:
                waiting[link.target] -= 1
                if waiting[link.target] == 0:
                    ready.append(link.target)

    return measures, warnings


def _through(
    node: LabNode,
    inputs: _Inputs,
    metadata: Mapping[str, ColumnMetadata],
    warnings: list[UnitWarning],
) -> list[Measure | None]:
    """The measures of a template node's outputs, worked out through the graph it holds."""
    held = node.properties.get("graph")
    if not held:
        return []
    template = LabGraph.model_validate(held)
    labels = [
        str(n.properties.get("label", ""))
        for n in template.nodes
        if n.kind == "template_in"
    ]
    measures, found = derive(template, metadata, dict(zip(labels, inputs)))
    warnings.extend(
        UnitWarning(
            node=node.id,
            message=f"Inside the template: {warning.message}",
            text=f"Inside n{node.id}: {warning.text}",
        )
        for warning in found
    )
    return [measures.get((n.id, 0)) for n in template.nodes if n.kind == "template_out"]


def current_unit(node: LabNode) -> tuple[str, str]:
    """The unit and dimension a Signal Out holds now."""
    return (
        str(node.properties.get("unit") or ""),
        str(node.properties.get("dimension") or ""),
    )


def agrees(current: tuple[str, str], derived: Measure) -> bool:
    """Whether a Signal Out's unit and dimension say the same as what was worked out."""
    unit, dimension = current
    try:
        if unit:
            parsed = ureg.parse_units(unit)
            if derived.unit is not None:
                return parsed == derived.unit
            return parsed.dimensionality == derived.dimensionality
        return bool(ureg.get_dimensionality(dimension) == derived.dimensionality)
    except (pint.PintError, ValueError):
        return False


def fed(
    graph: LabGraph, node: LabNode, measures: Mapping[tuple[int, int], Measure | None]
) -> Measure | None:
    """The measure of what is wired into the first input of `node`."""
    link = graph.link(node.inputs[0].link or 0) if node.inputs else None
    return None if link is None else measures.get((link.origin, link.origin_slot))


def mismatches(
    graph: LabGraph, measures: Mapping[tuple[int, int], Measure | None]
) -> list[UnitWarning]:
    """The Signal Outs that state a unit or dimension their inputs do not give."""
    found: list[UnitWarning] = []
    for node in graph.nodes:
        if node.kind != "signal_out":
            continue
        current = current_unit(node)
        derived = fed(graph, node, measures)
        if not any(current) or derived is None or agrees(current, derived):
            continue
        said = f"{current[0] or current[1]}, but its inputs give {derived.text}."
        found.append(
            UnitWarning(
                node=node.id,
                message=f"It says {said}",
                text=f"n{node.id} ({node.kind}) says {said}",
            )
        )
    return found
