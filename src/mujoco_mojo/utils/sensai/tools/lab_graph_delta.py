# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""Building and editing a Signal Lab graph, the way SensAI changes a lab.

The agent adds, edits and removes several nodes in one call, and either all of them change or none do. A node's settings are edited as `model_patch` describes, against that node's own model, so only what is sent changes. This module adds what is particular to a graph: what may feed what, and where a new node is put.

`LabExecutor` does not report mistakes (a signal that is not there reads as zeros, and a node with a bad setting passes its input through), so everything is checked here. Every function returns a new `LabDraft` and leaves the one it is given alone.
"""

from __future__ import annotations

import json
import re
from collections.abc import Collection, Mapping, Sequence
from enum import Enum
from typing import Any

import polars as pl
from pydantic import BaseModel, ConfigDict, Field

from mujoco_mojo.utils.defaults import TIME_COLUMN_NAME
from mujoco_mojo.utils.filters import expression
from mujoco_mojo.utils.filters.filters import ClipFilter
from mujoco_mojo.utils.layers.dojo.lab_executor import LabExecutor
from mujoco_mojo.utils.layers.dojo.lab_variables import variable_column
from mujoco_mojo.utils.signal_metadata import ColumnMetadata
from mujoco_mojo.utils.layers.dojo.lab_graph import (
    NODE_TYPES,
    LabGraph,
    LabInput,
    LabLink,
    LabNode,
    LabOutput,
    NodeType,
)

from .model_patch import PatchError, check_keys, patch_data, validate
from .plot_config_catalog import field_line, find_signals

__all__ = [
    "LabDraft",
    "NewNode",
    "NodeEdit",
    "add_node",
    "add_nodes",
    "describe_lab",
    "describe_operations",
    "edit_node",
    "edit_nodes",
    "make_template",
    "operation_list",
    "remove_nodes",
]

# the nodes SensAI may add, by name
_OFFERED = dict(NODE_TYPES)
_NODE_REF = re.compile(r"^n(\d+)(?:\.(\d+))?$")
_DECORATED_REF = re.compile(r"^(n\d+(?:\.\d+)?)?\s*\(([^()]+)\)$")
_NODE_NAME = re.compile(r"^[A-Za-z_][\w \-]*$")
_VECTOR_PARTS = ("x", "y", "z")
# the node that runs a saved template, and what a model may also call it
_TEMPLATE = "template_ref"
_TEMPLATE_ALIAS = "template"
# nodes that nothing is wired from
_ENDS = ("signal_out", "template_out")
_QUATERNION_PARTS = ("x", "y", "z", "w")

# where new nodes go, in canvas units
_LEFT = 40.0
_TOP = 40.0
_GAP_X = 60.0
_GAP_Y = 40.0

_TRIAL_RUN_ROWS = 2048

# a setting with more choices than this is not spelled out in the agent's list
_MAX_CHOICES = 12


class LabDraft(BaseModel):
    """A lab being worked on for one chat message."""

    graph: LabGraph = Field(default_factory=LabGraph)
    """The lab as it is now."""

    names: dict[str, int] = Field(default_factory=dict)
    """The names the agent gave the nodes it added, and their ids."""

    new: bool = False
    """Whether this is a lab of its own, and not an edit of the open one."""

    name: str = ""
    """The name the agent gave the lab, folders included, or empty to leave its name as it is."""


def _ref(node_id: int, draft: LabDraft) -> str:
    name = next((n for n, i in draft.names.items() if i == node_id), None)
    return f"n{node_id} ({name})" if name else f"n{node_id}"


def _known(draft: LabDraft) -> str:
    refs = ", ".join(_ref(n.id, draft) for n in draft.graph.nodes)
    return f"The nodes are: {refs}." if refs else "The lab has no nodes."


def _find(draft: LabDraft, ref: str) -> tuple[LabNode, int] | None:
    """The node `ref` names (`n3`, or a name given to one, with `.1` for a later output) and the output slot, or None."""
    slot = 0
    # the lab is listed as `n12 (mag)`, so a model may send the whole of it, or only `(mag)`
    decorated = _DECORATED_REF.match(ref)
    if decorated is not None:
        ref = decorated[1] or decorated[2].strip()
    node_id = draft.names.get(ref)
    if node_id is None:
        match = _NODE_REF.match(ref)
        if match is None:
            return None
        node_id = int(match[1])
        slot = int(match[2] or 0)
    node = draft.graph.node(node_id)
    return None if node is None else (node, slot)


def _node(draft: LabDraft, ref: str) -> LabNode:
    found = _find(draft, ref.strip())
    if found is None:
        raise PatchError(f'There is no node "{ref}". {_known(draft)}')
    return found[0]


def _parse_settings(settings: Sequence[str]) -> dict[str, str | None]:
    parsed: dict[str, str | None] = {}
    for entry in settings:
        key, separator, value = entry.partition("=")
        if not separator or not key.strip():
            raise PatchError(
                f'"{entry}" is not a setting. Write each as name=value, such as "alpha=0.05".'
            )
        value = value.strip()
        parsed[key.strip()] = None if value.lower() in ("null", "none") else value
    return parsed


def _stored(value: Any, node_type: NodeType) -> Any:
    """A setting as the Lab's node holds it."""
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, Mapping):
        return json.dumps(value)
    # an unset clip bound is null; every other unset field is an empty box
    if value is None and node_type.settings is not ClipFilter:
        return ""
    return value


def _set_values(node: LabNode, node_type: NodeType) -> dict[str, Any]:
    """The node's settings that are set, leaving out the empty boxes."""
    return {
        field: node.properties[field]
        for field in node_type.fields
        if node.properties.get(field) not in (None, "")
    }


def _apply_settings(
    node: LabNode, node_type: NodeType, settings: Mapping[str, Any], where: str
) -> None:
    patch = check_keys(
        settings,
        node_type.settings,
        where,
        by_alias=False,
        fields=node_type.fields,
    )
    checked = patch_data(
        node_type.settings,
        _set_values(node, node_type),
        patch,
        where,
        by_alias=False,
        fields=node_type.fields,
    )
    for field in patch:
        node.properties[field] = _stored(getattr(checked, field), node_type)
    # the browser restores its widgets from the properties when these are gone
    if node.model_extra is not None:
        node.model_extra.pop("widgets_values", None)


def _default_properties(node_type: NodeType) -> dict[str, Any]:
    defaults = validate(node_type.settings, {})
    return {
        field: _stored(getattr(defaults, field), node_type)
        for field in node_type.fields
    }


def _size(node_type: NodeType, inputs: int) -> list[float]:
    if node_type.name == "signal_in":
        return [240.0, 78.0]
    # an Inspector draws its plot under the inputs, as the Lab makes it
    if node_type.name == "inspector":
        return [360.0, max(260.0, 40.0 + 20.0 * inputs + 200.0)]
    if node_type.name == "note":
        return [260.0, 120.0]
    height = 32.0 + 24.0 * len(node_type.fields)
    # a Signal Out has a plot button under its settings
    if node_type.name == "signal_out":
        height += 24.0
    # inputs that grow push the widgets down, above the Lab's line about wiring more
    if node_type.repeats:
        height += 20.0 * inputs + 14.0
    return [200.0, max(55.0, height)]


def _overlaps(graph: LabGraph, pos: list[float], size: list[float]) -> bool:
    return any(
        pos[0] < other.pos[0] + other.size[0]
        and other.pos[0] < pos[0] + size[0]
        and pos[1] < other.pos[1] + other.size[1] + _GAP_Y / 2
        and other.pos[1] < pos[1] + size[1] + _GAP_Y / 2
        for other in graph.nodes
    )


def _position(
    graph: LabGraph, size: list[float], sources: Sequence[LabNode]
) -> list[float]:
    """To the right of what feeds the node, or below everything else for one that nothing feeds."""
    if sources:
        pos = [
            max(s.pos[0] + s.size[0] for s in sources) + _GAP_X,
            sources[0].pos[1],
        ]
    else:
        pos = [
            min((n.pos[0] for n in graph.nodes), default=_LEFT),
            max((n.pos[1] + n.size[1] + _GAP_Y for n in graph.nodes), default=_TOP),
        ]
    while _overlaps(graph, pos, size):
        pos[1] += _GAP_Y
    return pos


def _create(
    graph: LabGraph, node_type: NodeType, inputs: int, sources: Sequence[LabNode]
) -> LabNode:
    graph.last_node_id = max([graph.last_node_id, *(n.id for n in graph.nodes)]) + 1
    size = _size(node_type, max(inputs, len(node_type.inputs)))
    node = LabNode.model_validate(
        {
            "id": graph.last_node_id,
            "type": node_type.key,
            "pos": _position(graph, size, sources),
            "size": size,
            "flags": {},
            "order": len(graph.nodes),
            "mode": 0,
            "inputs": [
                {"name": n, "type": "series", "link": None}
                for n in (node_type.input_names(inputs) if node_type.inputs else [])
            ],
            "outputs": [
                {"name": name, "type": "series", "links": []}
                for name in node_type.output_names
            ]
            if node_type.has_output
            else [],
            "properties": _default_properties(node_type),
        }
    )
    graph.nodes = [*graph.nodes, node]
    return node


def _unwire(graph: LabGraph, link_id: int) -> None:
    for node in graph.nodes:
        for slot in node.inputs:
            if slot.link == link_id:
                slot.link = None
        for output in node.outputs:
            if output.links and link_id in output.links:
                output.links = [i for i in output.links if i != link_id]
    graph.links = [link for link in graph.links if link.id != link_id]


def _wire(
    graph: LabGraph, origin: LabNode, slot: int, target: LabNode, target_slot: int
) -> None:
    graph.last_link_id = (
        max([graph.last_link_id, *(link.id for link in graph.links)]) + 1
    )
    link_id = graph.last_link_id
    while len(origin.outputs) <= slot:
        origin.outputs = [*origin.outputs, LabOutput(name="signal", links=[])]
    origin.outputs[slot].links = [*(origin.outputs[slot].links or []), link_id]
    while len(target.inputs) <= target_slot:
        target.inputs = [*target.inputs, LabInput(name="signal")]
    target.inputs[target_slot].link = link_id
    graph.links = [
        *graph.links,
        LabLink((link_id, origin.id, slot, target.id, target_slot, "series")),
    ]


def _source(
    draft: LabDraft,
    token: str,
    columns: Collection[str],
    variables: Collection[str] = (),
) -> tuple[LabNode, int]:
    """The node and output slot that `token` stands for: a node, a signal of the trial (read by a Signal In node, made if none reads it yet), a value of the trial (a Variable node) or a number (a Constant node)."""
    graph = draft.graph
    token = token.strip()
    found = _find(draft, token)
    if found is not None:
        node, slot = found
        node_type = NODE_TYPES.get(node.kind)
        ends = node.kind in _ENDS or (
            node_type is not None and not node_type.has_output
        )
        if ends or (node.outputs and slot >= len(node.outputs)):
            raise PatchError(f"{_ref(node.id, draft)} has no output to wire from.")
        return node, slot

    try:
        number = float(token)
    except ValueError:
        number = None
    if number is not None:
        for node in graph.nodes:
            if node.kind == "constant" and node.properties.get("value") == number:
                return node, 0
        node = _create(graph, NODE_TYPES["constant"], 0, [])
        node.properties["value"] = number
        return node, 0

    if token in variables:
        for node in graph.nodes:
            if node.kind == "variable" and node.properties.get("name") == token:
                return node, 0
        node = _create(graph, NODE_TYPES["variable"], 0, [])
        node.properties["name"] = token
        return node, 0

    if token != TIME_COLUMN_NAME and token not in columns:
        if not columns:
            raise PatchError(
                "No trial is open, so there are no signals to read. Ask the user to open a trial."
            )
        # a name written as a value's is looked for among the values
        among_values = variables and token.startswith(("Trial/", "Named/", "Metric/"))
        close = find_signals(variables if among_values else columns, token, limit=8)
        kind = "values" if among_values else "signals"
        hint = f" Closest {kind}: {', '.join(close)}." if close else ""
        raise PatchError(
            f'"{token}" is not a node, a signal or value of this trial, or a number.{hint} {_known(draft)}'
        )
    for node in graph.nodes:
        if node.kind == "signal_in" and node.properties.get("column") == token:
            return node, 0
    node = _create(graph, NODE_TYPES["signal_in"], 0, [])
    node.properties["column"] = token
    return node, 0


def _check_inputs(node_type: NodeType, count: int) -> None:
    """Whether `count` inputs are right for the node, not counting the ones SensAI leaves unwired."""
    skipped = node_type.unwired_inputs
    low = max(node_type.min_inputs - skipped, 1 if skipped else 0)
    high = None if node_type.repeats else len(node_type.inputs) - skipped
    if count >= low and (high is None or count <= high):
        return
    names = ", ".join(node_type.inputs[skipped:]) or "nothing"
    if high is None:
        wanted = f"at least {low}"
    elif low == high:
        wanted = str(low)
    else:
        wanted = f"{low} to {high}"
    message = f"{node_type.name} takes {wanted} inputs ({names}), not {count}."
    if node_type.name == "over_time" and count > 1:
        message += " It reduces one signal over the whole trial to one value. To combine several signals, use across_signals."
    raise PatchError(message)


def _connect(
    draft: LabDraft,
    node: LabNode,
    node_type: NodeType,
    sources: Sequence[tuple[LabNode, int]],
) -> None:
    graph = draft.graph
    # what the user wired to an input SensAI leaves alone stays wired
    skipped = node_type.unwired_inputs
    for slot in node.inputs[skipped:]:
        if slot.link is not None:
            _unwire(graph, slot.link)
    # a template's ports are its own, however many inputs it repeats to
    if node_type.repeats and node_type.name != _TEMPLATE:
        names = node_type.input_names(len(sources) + skipped)
        node.inputs = [
            *node.inputs[:skipped],
            *(LabInput(name=n) for n in names[skipped:]),
        ]
    for index, (origin, slot) in enumerate(sources):
        _wire(graph, origin, slot, node, index + skipped)


def _with_time(
    draft: LabDraft, node_type: NodeType, inputs: Sequence[str]
) -> list[str]:
    """A derivative or integral given no `wrt` gets time, since its fixed step is rarely the trial's."""
    tokens = list(inputs)
    if node_type.name in ("derivative", "integral") and len(tokens) == 1:
        tokens.append(TIME_COLUMN_NAME)
    return tokens


def _columns_of(base: str, parts: Sequence[str]) -> list[str]:
    return [f"{base}:{part}" for part in parts]


def _check_node(
    draft: LabDraft,
    node: LabNode,
    node_type: NodeType,
    columns: Collection[str],
    variables: Collection[str] = (),
) -> None:
    """What the node's own model cannot know: the signals and values that exist, the other outputs and what feeds it."""
    where = _ref(node.id, draft)
    props = node.properties
    if node_type.name == "variable":
        name = str(props.get("name", ""))
        if not variables:
            raise PatchError(
                "No trial is open, so it has no values to read. Ask the user to open a trial."
            )
        if name not in variables:
            close = find_signals(variables, name, limit=8)
            hint = f" Closest values: {', '.join(close)}." if close else ""
            raise PatchError(f'"{name}" is not a value of this trial.{hint}')
    elif node_type.name == "signal_in":
        column = str(props.get("column", ""))
        if column != TIME_COLUMN_NAME and column not in columns:
            close = find_signals(columns, column, limit=8)
            hint = f" Closest signals: {', '.join(close)}." if close else ""
            raise PatchError(f'"{column}" is not a signal of this trial.{hint}')
    elif node_type.name == "signal_out":
        label = str(props.get("label", ""))
        if not label or "/" in label:
            raise PatchError(
                f'{where} needs a label without "/", such as "label=box_speed".'
            )
        if any(
            other.id != node.id
            and other.kind == "signal_out"
            and other.properties.get("label") == label
            for other in draft.graph.nodes
        ):
            raise PatchError(f'Another output is already labeled "{label}".')
    elif node_type.name in ("template_in", "template_out"):
        label = str(props.get("label", ""))
        if not label:
            raise PatchError(f'{where} needs a label, such as "label=position".')
        if any(
            other.id != node.id
            and other.kind == node.kind
            and other.properties.get("label") == label
            for other in draft.graph.nodes
        ):
            raise PatchError(f'Another {node.kind} is already labeled "{label}".')
    elif node_type.name == "expression":
        _check_expression(where, node)
    elif node_type.name in ("rotation", "translation"):
        _check_vector(draft, node, node_type, columns)


def _check_expression(where: str, node: LabNode) -> None:
    labels = [slot.label for slot in node.inputs]
    wired = [
        name
        for name, index in expression.input_slots(labels).items()
        if node.inputs[index].link is not None
    ]
    try:
        tree = expression.parse(str(node.properties.get("expression", "")))
        expression.check_labels(tree, labels)
    except expression.ExpressionError as exc:
        raise PatchError(f"{where}: {exc}") from None
    if unknown := expression.names(tree) - {*wired, expression.TIME_NAME}:
        has = ", ".join(wired) or "none"
        raise PatchError(
            f"{where} uses {', '.join(sorted(unknown))}, but its wired inputs are {has}. Its inputs are named in the order given, and t is time."
        )


def _check_vector(
    draft: LabDraft, node: LabNode, node_type: NodeType, columns: Collection[str]
) -> None:
    graph = draft.graph
    where = _ref(node.id, draft)
    link = graph.link(node.inputs[0].link or 0) if node.inputs else None
    origin = None if link is None else graph.node(link.origin)
    column = (
        str(origin.properties.get("column", ""))
        if origin is not None and origin.kind == "signal_in"
        else ""
    )
    base, _, part = column.rpartition(":")
    if part not in _VECTOR_PARTS or not all(
        c in columns for c in _columns_of(base, _VECTOR_PARTS)
    ):
        raise PatchError(
            f"{where} has to be fed by a signal itself that is one of x, y or z of a vector, such as Bodies/box/xpos:x."
        )
    quaternion = str(node.properties.get("quat_col", "") or "")
    position = str(node.properties.get("origin_col", "") or "")
    if node_type.name == "translation" and not position:
        raise PatchError(f"{where} needs origin_col, a position such as Bodies/a/xpos.")
    if not quaternion and not position:
        raise PatchError(f"{where} needs quat_col or origin_col.")
    for field, name, parts in (
        ("quat_col", quaternion, _QUATERNION_PARTS),
        ("origin_col", position, _VECTOR_PARTS),
    ):
        if name and not all(c in columns for c in _columns_of(name, parts)):
            raise PatchError(
                f'{field} "{name}" is not a group of this trial: it needs {", ".join(_columns_of(name, parts))}.'
            )


def _check_loops(graph: LabGraph) -> None:
    waiting = {node.id: 0 for node in graph.nodes}
    for link in graph.links:
        waiting[link.target] += 1
    ready = [node_id for node_id, count in waiting.items() if count == 0]
    done = 0
    while ready:
        current = ready.pop()
        done += 1
        for link in graph.links:
            if link.origin == current:
                waiting[link.target] -= 1
                if waiting[link.target] == 0:
                    ready.append(link.target)
    if done < len(waiting):
        raise PatchError("That would make a loop: a node cannot feed itself.")


def _run(graph: LabGraph) -> str | None:
    """Why the graph cannot be run on a made-up frame, or None when it can."""
    executor = LabExecutor(graph.model_dump(mode="json"))
    needed = {
        *executor.signal_in_columns,
        *executor.frame_dependencies,
        *(variable_column(name) for name in executor.variable_names),
    }
    ramp = [(i + 1) / _TRIAL_RUN_ROWS for i in range(_TRIAL_RUN_ROWS)]
    frame = pl.DataFrame(
        {column: ramp for column in [*needed, TIME_COLUMN_NAME] if column}
    )
    # a template has inputs of its own to feed, and gives its Template Outs
    ports = {
        str(n.properties.get("label", "")): pl.Series(ramp)
        for n in graph.nodes
        if n.kind == "template_in"
    }
    is_template = bool(ports) or any(n.kind == "template_out" for n in graph.nodes)
    try:
        executor.execute(frame, template_inputs=ports if is_template else None)
    except Exception as exc:
        return str(exc).split("\n")[0]
    return None


def _checked(before: LabDraft, after: LabDraft) -> LabDraft:
    _check_loops(after.graph)
    validate(LabGraph, after.graph.model_dump(mode="json"))
    error = _run(after.graph)
    # a lab that already could not run may still be edited, or nobody could mend it
    if error is not None and _run(before.graph) is None:
        raise PatchError(f"The lab could not be run after that change: {error}")
    return after


def _port_labels(graph: LabGraph, kind: str) -> list[str]:
    """A template's port names, in the order the Lab gives them."""
    return [
        str(n.properties.get("label") or ("in" if kind == "template_in" else "out"))
        for n in graph.nodes
        if n.kind == kind
    ]


def _add_template(
    draft: LabDraft,
    name: str,
    inputs: Sequence[str],
    settings: Sequence[str],
    columns: Collection[str],
    templates: Mapping[str, Mapping[str, Any]],
    variables: Collection[str] = (),
) -> LabDraft:
    """The draft with a node that runs a saved template, holding a copy of its graph as one picked in the Lab does."""
    values = _parse_settings(settings)
    wanted = str(values.pop("name", None) or "")
    saved = f"The saved templates are: {', '.join(sorted(templates))}."
    if not templates:
        raise PatchError("There are no saved templates.")
    if wanted not in templates:
        raise PatchError(
            f'Give the template as name=value. "{wanted}" is none. {saved}'
        )
    if values:
        raise PatchError(f"A template node has only name, not {', '.join(values)}.")

    held = dict(templates[wanted])
    template = LabGraph.model_validate(held)
    ins = _port_labels(template, "template_in")
    outs = _port_labels(template, "template_out")
    if len(inputs) != len(ins):
        listed = ", ".join(ins) or "none"
        raise PatchError(
            f'The template "{wanted}" takes {len(ins)} inputs ({listed}), not {len(inputs)}.'
        )

    after = draft.model_copy(deep=True)
    sources = [_source(after, token, columns, variables) for token in inputs]
    node = _create(after.graph, NODE_TYPES[_TEMPLATE], 0, [s for s, _ in sources])
    node.inputs = [LabInput(name=label) for label in ins]
    node.outputs = [LabOutput(name=label, links=[]) for label in outs]
    node.properties = {"name": wanted, "graph": held}
    # the size the Lab gives a template node with these ports
    node.size = [
        max(200.0, *(len(text) * 7.0 + 80 for text in (wanted, *ins, *outs))),
        max(102.0, 80.0 + max(len(ins), len(outs), 1) * 20.0),
    ]
    for index, (origin, slot) in enumerate(sources):
        _wire(after.graph, origin, slot, node, index)
    after.names[name] = node.id
    return _checked(draft, after)


def add_node(
    draft: LabDraft,
    name: str,
    operation: str,
    inputs: Sequence[str],
    settings: Sequence[str],
    columns: Collection[str],
    templates: Mapping[str, Mapping[str, Any]] | None = None,
    variables: Collection[str] = (),
) -> LabDraft:
    """The draft with one more node, wired and set.

    Args:
        draft: The lab as it is.
        name: What to call the node, so later calls can name it. The label of an output that is given none.
        operation: A node type's name, such as `low_pass`.
        inputs: What feeds it, in order: nodes, signals or values of the trial, or numbers.
        settings: Settings as `name=value`.
        columns: The signals of the trial.
        templates: The saved templates' graphs by name, for a node that runs one.
        variables: The names of the trial's values.

    Returns:
        The new draft.

    Raises:
        PatchError: If the node cannot be added as asked. The message says what to fix.

    """
    operation = operation.strip()
    if operation == _TEMPLATE_ALIAS:
        operation = _TEMPLATE
    node_type = _OFFERED.get(operation)
    if node_type is None:
        raise PatchError(
            f'There is no operation "{operation}". The operations are: {", ".join(_OFFERED)}.'
        )
    name = name.strip()
    if not _NODE_NAME.match(name) or _NODE_REF.match(name) or name in columns:
        raise PatchError(
            f'"{name}" cannot name a node. Use a short word such as "smooth", not a signal name or n followed by a number.'
        )
    if name in draft.names:
        raise PatchError(f'A node is already called "{name}".')
    if node_type.name == _TEMPLATE:
        return _add_template(
            draft, name, inputs, settings, columns, templates or {}, variables
        )

    after = draft.model_copy(deep=True)
    tokens = _with_time(after, node_type, inputs)
    _check_inputs(node_type, len(tokens))
    sources = [_source(after, token, columns, variables) for token in tokens]
    slots = len(tokens) + node_type.unwired_inputs
    node = _create(after.graph, node_type, slots, [s for s, _ in sources])
    after.names[name] = node.id
    _connect(after, node, node_type, sources)

    values: dict[str, Any] = dict(_parse_settings(settings))
    if node_type.name in ("signal_out", "template_in", "template_out"):
        values.setdefault("label", name)
    if values:
        _apply_settings(node, node_type, values, f"{name} ({node_type.name})")
    _check_node(after, node, node_type, columns, variables)
    return _checked(draft, after)


def edit_node(
    draft: LabDraft,
    ref: str,
    inputs: Sequence[str] | None,
    settings: Sequence[str],
    columns: Collection[str],
    variables: Collection[str] = (),
) -> LabDraft:
    """The draft with one node rewired, set or both. Whatever is not sent stays as it is.

    Returns:
        The new draft.

    Raises:
        PatchError: If the node cannot be changed as asked. The message says what to fix.

    """
    after = draft.model_copy(deep=True)
    node = _node(after, ref)
    node_type = NODE_TYPES.get(node.kind)
    if node_type is None:
        raise PatchError(
            f"{_ref(node.id, after)} is a {node.kind} node, which can only be changed in the Lab."
        )
    values = _parse_settings(settings)
    if not inputs and not values:
        raise PatchError("Give inputs, settings or both.")
    if node_type.name == _TEMPLATE:
        if values:
            raise PatchError(
                f"{_ref(node.id, after)} runs a saved template. To run another, remove it and add one."
            )
        if inputs and len(inputs) != len(node.inputs):
            names = ", ".join(slot.name for slot in node.inputs) or "none"
            raise PatchError(
                f"{_ref(node.id, after)} takes {len(node.inputs)} inputs ({names}), not {len(inputs)}."
            )
    if inputs:
        tokens = _with_time(after, node_type, inputs)
        _check_inputs(node_type, len(tokens))
        sources = [_source(after, t, columns, variables) for t in tokens]
        _connect(after, node, node_type, sources)
    if values:
        _apply_settings(
            node, node_type, values, f"{_ref(node.id, after)} ({node_type.name})"
        )
    _check_node(after, node, node_type, columns, variables)
    return _checked(draft, after)


class NewNode(BaseModel):
    """One node to add to the lab."""

    model_config = ConfigDict(extra="forbid", use_attribute_docstrings=True)

    name: str
    """A short name for the node, such as "smooth", which other nodes and later calls can use. An output is labeled with it unless you set a label."""

    operation: str
    """One of the listed operations, such as "low_pass" or "signal_out"."""

    inputs: list[str]
    """What feeds the node, in order: ids or names of nodes, exact signal names or numbers, such as ["Bodies/box1/xpos:x"] or ["vel", "100"]."""

    settings: list[str] | None = None
    """The node's settings as name=value, such as ["alpha=0.05"]. Leave it out for the defaults. A signal_out should always say what it is: ["label=box_speed", "quantity=speed", "description=Speed of box1, smoothed"]."""


class NodeEdit(BaseModel):
    """The change to one node of the lab."""

    model_config = ConfigDict(extra="forbid", use_attribute_docstrings=True)

    node: str
    """The id or name of the node, such as "n3"."""

    inputs: list[str] | None = None
    """All of the node's inputs, in order, such as ["n2", "time"]. Leave it out to keep them."""

    settings: list[str] | None = None
    """Only the settings to change, as name=value, such as ["alpha=0.2"]."""


def _in_batch(error: PatchError, name: str, total: int, done: str) -> PatchError:
    """The refusal of one node of several, saying that the others were dropped with it."""
    if total == 1:
        return error
    return PatchError(
        f'{error} That was for "{name}", so none of the {total} nodes were {done}.'
    )


def add_nodes(
    draft: LabDraft,
    nodes: Sequence[NewNode],
    columns: Collection[str],
    templates: Mapping[str, Mapping[str, Any]] | None = None,
    variables: Collection[str] = (),
) -> LabDraft:
    """The draft with every node added, in order, so that one may be fed by an earlier one.

    Returns:
        The new draft.

    Raises:
        PatchError: If any node cannot be added, in which case none are.

    """
    if not nodes:
        raise PatchError("Give at least one node to add.")
    after = draft
    for new in nodes:
        try:
            after = add_node(
                after,
                new.name,
                new.operation,
                new.inputs,
                new.settings or [],
                columns,
                templates,
                variables,
            )
        except PatchError as exc:
            # raised by name, or the docstring check takes the helper for the exception
            error = _in_batch(exc, new.name, len(nodes), "added")
            raise error from exc
    return after


def edit_nodes(
    draft: LabDraft,
    edits: Sequence[NodeEdit],
    columns: Collection[str],
    variables: Collection[str] = (),
) -> LabDraft:
    """The draft with every edit made, in order.

    Returns:
        The new draft.

    Raises:
        PatchError: If any edit cannot be made, in which case none are.

    """
    if not edits:
        raise PatchError("Give at least one node to change.")
    after = draft
    for edit in edits:
        try:
            after = edit_node(
                after,
                edit.node,
                edit.inputs,
                edit.settings or [],
                columns,
                variables,
            )
        except PatchError as exc:
            error = _in_batch(exc, edit.node, len(edits), "changed")
            raise error from exc
    return after


def remove_nodes(draft: LabDraft, refs: Sequence[str]) -> tuple[LabDraft, list[str]]:
    """The draft without the nodes named, and the nodes that lost an input by it.

    Returns:
        `(draft, cut)`, where `cut` names the nodes that lost an input.

    Raises:
        PatchError: If no node is named, or one does not exist.

    """
    if not refs:
        raise PatchError(f"Name at least one node to remove. {_known(draft)}")
    after = draft.model_copy(deep=True)
    gone = {_node(after, ref).id for ref in refs}
    cut: set[int] = set()
    for link in list(after.graph.links):
        if link.origin in gone or link.target in gone:
            if link.target not in gone:
                cut.add(link.target)
            _unwire(after.graph, link.id)
    after.graph.nodes = [n for n in after.graph.nodes if n.id not in gone]
    after.names = {k: v for k, v in after.names.items() if v not in gone}
    return _checked(draft, after), [_ref(i, after) for i in sorted(cut)]


def make_template(draft: LabDraft) -> LabDraft:
    """A new draft that is a template made from the lab: every signal it reads, time aside, becomes an input, and every output becomes an output of the template.

    Returns:
        The template's draft.

    Raises:
        PatchError: If the lab has no output, already is a template, or has a node that cannot read a template's input.

    """
    graph = draft.graph
    if any(n.kind in ("template_in", "template_out") for n in graph.nodes):
        raise PatchError("This lab already is a template.")
    if not any(n.kind == "signal_out" for n in graph.nodes):
        raise PatchError("A template needs an output: add a signal_out node first.")
    read = [
        n
        for n in graph.nodes
        if n.kind == "signal_in" and n.properties.get("column") != TIME_COLUMN_NAME
    ]
    for node in graph.nodes:
        if node.kind not in ("rotation", "translation"):
            continue
        link = graph.link(node.inputs[0].link or 0) if node.inputs else None
        if link is not None and any(n.id == link.origin for n in read):
            raise PatchError(
                f"{_ref(node.id, draft)} has to read a signal itself, so this lab cannot be a template."
            )

    after = draft.model_copy(deep=True)
    after.new = True
    # a name given to the lab is not the template's
    after.name = ""
    columns = [str(n.properties.get("column", "")) for n in read]
    short = [column.rsplit("/", 1)[-1] for column in columns]
    for node in after.graph.nodes:
        if node.id in {n.id for n in read}:
            column = str(node.properties.get("column", ""))
            last = column.rsplit("/", 1)[-1]
            # the whole name only where the last part of it would be shared
            label = last if short.count(last) == 1 else column
            node.type = NODE_TYPES["template_in"].key
            node.size = [180.0, 55.0]
        elif node.kind == "signal_out":
            label = str(node.properties.get("label") or f"out_{node.id}")
            node.type = NODE_TYPES["template_out"].key
            node.size = [180.0, 55.0]
            node.inputs = node.inputs[:1]
        else:
            continue
        node.properties = {"label": label}
        # the browser titles and fills its widgets from the type and properties
        if node.model_extra is not None:
            node.model_extra.pop("widgets_values", None)
            node.model_extra.pop("title", None)
    return _checked(draft, after)


def _units_note(column: object, metadata: Mapping[str, ColumnMetadata]) -> str:
    """` [unit=m/s, quantity=speed]` for a signal, so what a lab makes from it can be given a unit, or an empty string when nothing is known."""
    meta = metadata.get(str(column))
    if meta is None:
        return ""
    known = {
        "unit": meta.unit,
        "dimension": meta.dimension,
        "quantity": meta.quantity,
    }
    shown = [f"{key}={value}" for key, value in known.items() if value]
    return f" [{', '.join(shown)}]" if shown else ""


def describe_lab(
    draft: LabDraft, metadata: Mapping[str, ColumnMetadata] | None = None
) -> str:
    """The lab, one node a line: what it is, what feeds it and the settings that are set. A signal in is followed by its unit and quantity when `metadata` has them."""
    graph = draft.graph
    if not graph.nodes:
        return "The lab is empty."
    lines: list[str] = []
    for node in graph.nodes:
        feeds: list[str] = []
        node_type = NODE_TYPES.get(node.kind)
        skipped = node_type.unwired_inputs if node_type else 0
        for index, slot in enumerate(node.inputs):
            link = None if slot.link is None else graph.link(slot.link)
            # an input SensAI leaves alone is shown only when the user wired it
            if link is None and index < skipped:
                continue
            if link is None:
                feeds.append("-")
                continue
            suffix = f".{link.origin_slot}" if link.origin_slot else ""
            # an expression can use an input's new name, so it is shown
            named = f"{slot.label}=" if slot.label and node.kind == "expression" else ""
            feeds.append(f"{named}n{link.origin}{suffix}")
        line = f"{_ref(node.id, draft)} {node.kind}"
        words = None
        if feeds:
            line += f"({', '.join(feeds)})"
        if node_type is None:
            name = node.properties.get("name") or node.properties.get("label")
            line += f" {name}" if name else ""
            line += " [changed only in the Lab]"
        else:
            values = _set_values(node, node_type)
            if node.bypassed:
                line += " [bypassed, so it hands its first input straight on]"
            # listed under the node as written: the agent writes a Note back from this, so joined lines would be lost
            if node.kind == "note":
                words = values.pop("text", None)
            line += "".join(
                f" {key}={' '.join(value.split()) if isinstance(value, str) else value}"
                for key, value in values.items()
            )
            if node.kind == "signal_in" and metadata:
                line += _units_note(values.get("column"), metadata)
            if node.kind == "variable" and metadata:
                line += _units_note(variable_column(str(values.get("name"))), metadata)
            if len(node.outputs) > 1:
                ports = ", ".join(
                    f"n{node.id}.{i}={o.name}" for i, o in enumerate(node.outputs)
                )
                line += f" [outputs {ports}]"
        # where the node sits, so "the filter above the subtraction" can be told
        x, y = (round(v) for v in node.pos[:2]) if len(node.pos) >= 2 else (0, 0)
        lines.append(f"{line} @({x},{y})")
        if words:
            lines.append(f"<text>\n{words}\n</text>")
    return "\n".join(lines)


def _listed(node_type: NodeType, field: str) -> str:
    """A setting's name, with its choices when they are few enough to list."""
    choices = node_type.choices(field)
    if not choices or len(choices) > _MAX_CHOICES:
        return field
    return f"{field}={'|'.join(choices)}"


def operation_list() -> str:
    """One line per operation: its inputs, what it does and the names of its settings."""
    lines: list[str] = []
    for node_type in _OFFERED.values():
        names = list(node_type.inputs[node_type.unwired_inputs :])
        if node_type.repeats:
            names.append("...")
        line = f"- {node_type.name}({', '.join(names)}): {node_type.description}"
        if node_type.keywords:
            line += f" Also: {', '.join(node_type.keywords[:4])}."
        if node_type.fields:
            settings = [_listed(node_type, field) for field in node_type.fields]
            line += f" Settings: {', '.join(settings)}."
        lines.append(line)
    return "\n".join(lines)


def describe_operations(operation: str) -> str:
    """What one operation does and what each of its settings means, built from its model."""
    node_type = _OFFERED.get(operation.strip())
    if node_type is None:
        return f'There is no operation "{operation}". The operations are: {", ".join(_OFFERED)}.'
    lines = [f"{node_type.name}: {node_type.description}"]
    if node_type.keywords:
        lines.append(f"Also looked for as: {', '.join(node_type.keywords)}.")
    if node_type.fields:
        lines.append("Settings, each written as name=value:")
        for field in node_type.fields:
            line = field_line(node_type.settings, field, by_alias=False)
            if (choices := node_type.choices(field)) and len(choices) <= _MAX_CHOICES:
                docs = node_type.choice_docs(field)
                spelled = [f"{c} ({docs[c]})" if c in docs else c for c in choices]
                line += f". One of: {', '.join(spelled)}"
            lines.append(line)
    else:
        lines.append("It has no settings.")
    return "\n".join(lines)
