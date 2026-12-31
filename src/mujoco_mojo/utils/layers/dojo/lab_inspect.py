# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""What reaches a lab's Inspector nodes on a trial, for the Signal Lab to draw."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from itertools import pairwise
from pathlib import Path

import numpy as np
import polars as pl
from pydantic import BaseModel, Field

from mujoco_mojo.utils.defaults import TIME_COLUMN_NAME
from mujoco_mojo.utils.log import get_logger
from mujoco_mojo.utils.signal_metadata import ColumnMetadata

from . import lab_run, lab_units
from .lab_executor import LabExecutor, Wired
from .lab_graph import LabGraph, LabNode

__all__ = ["InspectorData", "InspectorTrace", "extreme_rows", "inspect"]

logger = get_logger(__name__)


class InspectorTrace(BaseModel):
    """One line of an Inspector's plot."""

    label: str
    """The name of the line."""
    x: list[float]
    """The x values."""
    y: list[float | None]
    """None where there is no finite value."""
    unit: str = ""
    """The unit of the values."""


class InspectorData(BaseModel):
    """What one Inspector node has to draw."""

    node: int
    """The id of the Inspector node."""
    x_label: str = "time"
    """What runs along the x axis."""
    x_unit: str = ""
    """The unit of the x axis."""
    traces: list[InspectorTrace] = Field(default_factory=list)
    """The lines to draw."""
    message: str = ""
    """Why there is nothing, or not everything, to draw."""


def extreme_rows(y: np.ndarray, max_points: int) -> list[int]:
    """At most `max_points` rows of a line, the lowest and highest of each stretch of it, so that spikes and noise still show."""
    if len(y) <= max_points:
        return list(range(len(y)))
    edges = np.linspace(0, len(y), max_points // 2 + 1).astype(int)
    kept: list[int] = []
    for start, end in pairwise(edges):
        stretch = y[start:end]
        if np.isfinite(stretch).any():
            ends = {np.nanargmin(stretch), np.nanargmax(stretch)}
            kept.extend(sorted(int(start + i) for i in ends))
        else:
            kept.append(int(start))
    return kept


def _trace(
    label: str, x: pl.Series, y: pl.Series, unit: str, max_points: int
) -> InspectorTrace:
    xs = x.cast(pl.Float64).to_numpy().astype(float)
    ys = y.cast(pl.Float64).to_numpy().astype(float)
    # a row with no x has no place on the plot, such as those past the end of a spectrum
    placed = np.isfinite(xs)
    xs, ys = xs[placed], np.where(np.isfinite(ys[placed]), ys[placed], np.nan)
    rows = extreme_rows(ys, max_points)
    return InspectorTrace(
        label=label,
        x=xs[rows].tolist(),
        y=[None if np.isnan(v) else float(v) for v in ys[rows]],
        unit=unit,
    )


def _name(graph: LabGraph, node: LabNode, slot: int = 0, depth: int = 0) -> str:
    """What the output of a node is called in a legend, such as `low_pass(box:x)`."""
    if node.kind == "signal_in":
        return str(node.properties.get("column", "")).rsplit("/", 1)[-1]
    kind = "frequency" if node.kind == "fft" and slot == 1 else node.kind
    link = graph.link(node.inputs[0].link or 0) if node.inputs else None
    source = None if link is None else graph.node(link.origin)
    # past a few nodes the name is longer than it is useful
    if link is None or source is None or depth > 2:
        return f"{kind} n{node.id}"
    # a bypassed node changes nothing, so it is not part of the name
    if node.bypassed:
        return _name(graph, source, link.origin_slot, depth)
    return f"{kind}({_name(graph, source, link.origin_slot, depth + 1)})"


def _x_name(graph: LabGraph, x: Wired | None) -> str:
    """What an x axis is called: time, frequency, or the signal wired to it."""
    source = None if x is None else graph.node(x.node)
    if x is None or source is None:
        return "time"
    if source.kind == "fft" and x.slot == 1:
        return "frequency"
    return _name(graph, source, x.slot)


def inspect(
    graph: LabGraph,
    telemetry: Path,
    resolve: Callable[[str], Path],
    metadata: Mapping[str, ColumnMetadata],
    max_points: int,
) -> list[InspectorData]:
    """Every Inspector of a lab with the lines it has to draw on a trial.

    `resolve` finds the saved labs it reads from, and `metadata` gives the units of the signals it reads.

    Returns:
        The data of each Inspector.

    """
    inspectors = [node for node in graph.nodes if node.kind == "inspector"]
    if not inspectors:
        return []

    try:
        executor = LabExecutor(graph.model_dump(mode="json"))
        lab_run.run_on_trial(executor, telemetry, resolve)
    except Exception as exc:
        logger.info(f"The lab failed on {telemetry}: {exc}")
        message = f"The lab failed on this trial: {str(exc).split(chr(10))[0]}"
        return [InspectorData(node=node.id, message=message) for node in inspectors]

    try:
        measures, _ = lab_units.derive(graph, metadata)
    except Exception as exc:
        logger.warning(f"Could not work out the units of a lab: {exc}")
        measures = {}

    def unit_of(wired: Wired) -> str:
        measure = measures.get((wired.node, wired.slot))
        return "" if measure is None else str(measure.unit_text or "")

    time = metadata.get(TIME_COLUMN_NAME)
    time_unit = (time.unit if time else None) or "s"
    found = []
    for inspector in inspectors:
        data = InspectorData(node=inspector.id)
        for line in executor.inspected.get(inspector.id, []):
            source = graph.node(line.y.node)
            if source is None:
                continue
            name = _x_name(graph, line.x)
            if data.traces and name != data.x_label:
                data.message = "Lines against different x axes cannot share a plot."
                continue
            x = executor.time if line.x is None else line.x.values
            if x is None:
                data.message = "It needs the time signal."
                continue
            data.x_label = name
            data.x_unit = time_unit if line.x is None else unit_of(line.x)
            label = _name(graph, source, line.y.slot)
            data.traces.append(
                _trace(label, x, line.y.values, unit_of(line.y), max_points)
            )
        found.append(data)
    return found
