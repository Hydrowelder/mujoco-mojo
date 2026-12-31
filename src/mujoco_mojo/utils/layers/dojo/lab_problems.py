# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""What is wrong with a lab, for the Signal Lab to show on its nodes.

`LabExecutor` does not report mistakes: a missing signal reads as zeros and a node that cannot work passes its input through. These are found from the wiring, the units and a run on the open trial.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import Path

from pydantic import BaseModel

from mujoco_mojo.utils.layers.dojo import lab_run, lab_units
from mujoco_mojo.utils.layers.dojo.lab_executor import LabExecutor
from mujoco_mojo.utils.layers.dojo.lab_graph import NODE_TYPES, LabGraph, LabNode
from mujoco_mojo.utils.layers.dojo.lab_variables import TRIAL_NUMBER, read_variables
from mujoco_mojo.utils.log import get_logger
from mujoco_mojo.utils.signal_metadata import ColumnMetadata

__all__ = ["LabProblem", "find_problems"]

logger = get_logger(__name__)


class LabProblem(BaseModel):
    """Something wrong with a lab."""

    node: int | None = None
    """The node it is about, or None when it is about the lab as a whole."""

    message: str
    """What is wrong."""


def _feeding_outputs(graph: LabGraph) -> list[LabNode]:
    """The outputs, Signal Outs and a template's, the Inspectors, and every node wired into one, however far back. A node left loose on the canvas matters to none of them."""
    by_id = {node.id: node for node in graph.nodes}
    waiting = [
        node.id
        for node in graph.nodes
        if node.kind in ("signal_out", "template_out", "inspector")
    ]
    seen: set[int] = set()
    while waiting:
        node_id = waiting.pop()
        if node_id in seen or node_id not in by_id:
            continue
        seen.add(node_id)
        for slot in by_id[node_id].inputs:
            if slot.link is not None and (link := graph.link(slot.link)):
                waiting.append(link.origin)
    return [node for node in graph.nodes if node.id in seen]


def _unnamed(nodes: list[LabNode]) -> list[LabProblem]:
    """A problem for each Signal Out with no name, saying what its output is called instead."""
    return [
        LabProblem(
            node=node.id,
            message=f"It has no name, so its output is called out_{node.id}.",
        )
        for node in nodes
        if node.kind == "signal_out" and not node.properties.get("label")
    ]


def _unwired(nodes: list[LabNode]) -> list[LabProblem]:
    found = []
    for node in nodes:
        kind = NODE_TYPES.get(node.kind)
        if node.kind in ("signal_out", "template_out"):
            if not node.inputs or node.inputs[0].link is None:
                found.append(
                    LabProblem(node=node.id, message="Nothing is wired into it.")
                )
        elif node.kind == "template_ref":
            found.extend(
                LabProblem(
                    node=node.id,
                    message=f'Its "{slot.name}" input is not wired, so it reads as zeros.',
                )
                for slot in node.inputs
                if slot.link is None
            )
        elif kind is not None:
            needed = 1 if node.bypassed else kind.min_inputs
            for index, name in enumerate(kind.inputs[:needed]):
                if index >= len(node.inputs) or node.inputs[index].link is None:
                    found.append(
                        LabProblem(
                            node=node.id, message=f'Its "{name}" input is not wired.'
                        )
                    )
    return found


def _run(
    graph: LabGraph,
    telemetry: Path,
    resolve: Callable[[str], Path],
    unwired: bool,
) -> list[LabProblem]:
    """What a run of the lab on a trial shows."""
    executor: LabExecutor | None = None
    try:
        executor = LabExecutor(graph.model_dump(mode="json"))
        absent, outputs = lab_run.run_on_trial(executor, telemetry, resolve)
    except Exception as exc:
        logger.info(f"The lab failed on {telemetry}: {exc}")
        return [
            LabProblem(
                node=None if executor is None else executor.running,
                message=f"The lab failed on this trial: {str(exc).split(chr(10))[0]}",
            )
        ]

    found = []
    known = read_variables(telemetry.parent)
    for node in graph.nodes:
        if (
            node.kind == "variable"
            and str(node.properties.get("name") or TRIAL_NUMBER) not in known
        ):
            found.append(
                LabProblem(node=node.id, message="This trial has no such value.")
            )
        if node.kind == "signal_in" and node.properties.get("column") in absent:
            found.append(
                LabProblem(
                    node=node.id,
                    message="This trial has no such signal, so it reads as zeros.",
                )
            )
        if reason := executor.passed_through.get(node.id):
            found.append(
                LabProblem(
                    node=node.id,
                    message=f"It passes its input through unchanged. {reason}",
                )
            )
        if node.kind != "signal_out":
            continue
        label = node.properties.get("label") or f"out_{node.id}"
        if label in outputs:
            found.extend(
                LabProblem(node=node.id, message=f"{flaw[0].upper()}{flaw[1:]}.")
                for flaw in lab_run.flaws(
                    outputs[label],
                    label in executor.spectral_outputs,
                    label in executor.trimmed_outputs,
                )
            )
        # a loose end is already reported where it is
        elif not unwired:
            found.append(
                LabProblem(
                    node=node.id,
                    message="It has no value, since something before it is not wired.",
                )
            )
    return found


def find_problems(
    graph: LabGraph,
    telemetry: Path | None,
    resolve: Callable[[str], Path],
    metadata: Mapping[str, ColumnMetadata],
) -> list[LabProblem]:
    """Everything found wrong with a lab, in the order of its nodes.

    Without the `telemetry` of a trial only the wiring and the units are looked at. `resolve` finds the saved labs it reads from, and `metadata` gives the units of the signals it reads.

    Returns:
        The problems.

    """
    unwired = _unwired(_feeding_outputs(graph))
    found = [*unwired, *_unnamed(graph.nodes)]
    try:
        measures, warnings = lab_units.derive(graph, metadata)
        found.extend(
            LabProblem(node=w.node, message=w.message)
            for w in [*warnings, *lab_units.mismatches(graph, measures)]
        )
    except Exception as exc:
        logger.warning(f"Could not work out the units of a lab: {exc}")
    if telemetry is not None and any(n.kind == "signal_out" for n in graph.nodes):
        found.extend(_run(graph, telemetry, resolve, unwired=bool(unwired)))
    order = {node.id: index for index, node in enumerate(graph.nodes)}
    return sorted(found, key=lambda p: order.get(p.node or 0, -1))
