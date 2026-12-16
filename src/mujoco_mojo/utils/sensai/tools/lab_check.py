"""
What SensAI reads from disk for a lab: the open trial and the saved templates.

`LabExecutor` does not report mistakes, so SensAI is told what each output came to on the open trial after each edit. The recorded signals are read from the trial's own file, and only the ones the lab needs.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import polars as pl

from mujoco_mojo.utils.dataframe import MojoDataFrame
from mujoco_mojo.utils.defaults import TIME_COLUMN_NAME
from mujoco_mojo.utils.layers.dojo import lab_run
from mujoco_mojo.utils.layers.dojo.lab_executor import LabExecutor
from mujoco_mojo.utils.layers.dojo.lab_graph import LabGraph
from mujoco_mojo.utils.layers.dojo.routers.mosaic import (
    _get_lab_dir,
    _lab_column_metadata_cached,
    _lab_dir_mtime,
    _resolve_lab_path,
)
from mujoco_mojo.utils.log import get_logger
from mujoco_mojo.utils.signal_metadata import ColumnMetadata
from mujoco_mojo.utils.statusing import JobStatus

__all__ = ["check_outputs", "input_metadata", "saved_templates", "trial_telemetry"]

logger = get_logger(__name__)


def saved_templates() -> dict[str, dict[str, Any]]:
    """The graph of every saved lab that is a template, by name. One that cannot be read is left out."""
    folder = _get_lab_dir()
    found: dict[str, dict[str, Any]] = {}
    for path in sorted(folder.rglob("*.json")):
        try:
            graph = json.loads(path.read_text(encoding="utf-8"))
            nodes = LabGraph.model_validate(graph).nodes
        except Exception as exc:
            logger.warning(f"Could not read the lab {path}: {exc}")
            continue
        if any(n.kind in ("template_in", "template_out") for n in nodes):
            found[path.relative_to(folder).with_suffix("").as_posix()] = graph
    return found


def trial_telemetry(job: JobStatus | None, trial_num: int | None) -> Path | None:
    """The recorded signals of the open trial, or None when no trial is open or it saved none."""
    from mujoco_mojo.runtime.signal_manager import SignalManager

    if job is None or trial_num is None:
        return None
    try:
        path = job.trial_num_to_path(trial_num) / SignalManager.default_output_name()
        return path if path.exists() else None
    except (OSError, ValueError) as exc:
        logger.warning(f"Could not find the telemetry of trial {trial_num}: {exc}")
        return None


def input_metadata(
    telemetry: Path | None, browser: Mapping[str, ColumnMetadata]
) -> dict[str, ColumnMetadata]:
    """
    The metadata of the signals a lab may read, as they are recorded.

    What the browser sent may be in the units the viewer shows, so the trial's file and the saved labs come first and it only fills in what they do not have.
    """
    found = dict(browser)
    try:
        if telemetry is not None:
            found.update(MojoDataFrame.read_column_metadata(telemetry))
        found.update(_lab_column_metadata_cached(_lab_dir_mtime()))
    except Exception as exc:
        logger.warning(f"Could not read signal metadata: {exc}")
    return found


def _summary(label: str, series: pl.Series) -> str:
    values = series.cast(pl.Float64)
    finite = values.filter(values.is_finite().fill_null(False))
    if finite.is_empty():
        return f'"{label}": WARNING, it has no values at all, only missing or infinite ones.'
    low, high, mean = finite.min(), finite.max(), finite.mean()
    line = f'"{label}": min {low:.4g}, max {high:.4g}, mean {mean:.4g}.'
    if low == high:
        line += (
            " WARNING: all zeros."
            if low == 0
            else " WARNING: flat, the same at every sample."
        )
    missing = len(values) - len(finite)
    if missing:
        line += f" WARNING: {missing} of {len(values)} samples are missing or infinite."
    return line


def check_outputs(graph: LabGraph, telemetry: Path | None) -> list[str]:
    """One line for each output of the lab on the open trial, or why it was not run."""
    executor = LabExecutor(graph.model_dump(mode="json"))
    if not executor.output_labels:
        return []
    if telemetry is None:
        return ["The lab was not run on data, since no trial is open."]
    try:
        available = pl.read_parquet_schema(telemetry)
        read = [lab_run.split_lab_column(c) for c in executor.signal_in_columns]
        others = lab_run.load_executors(
            (lab[0] for lab in read if lab), _resolve_lab_path
        )
        needed = lab_run.lab_inputs([executor, *others.values()], available)
        frame = MojoDataFrame.read_parquet(telemetry, columns=sorted(needed))
        frame = lab_run.run_labs(frame, others)
        absent = [
            column
            for column in executor.signal_in_columns
            if column not in frame.columns and column != TIME_COLUMN_NAME
        ]
        outputs = executor.execute(frame)
    except Exception as exc:
        logger.warning(f"Could not check the lab on {telemetry}: {exc}")
        return [f"The lab failed on the open trial: {str(exc).split(chr(10))[0]}"]

    lines = ["On the open trial:"]
    if absent:
        lines.append(
            f"WARNING: this trial has no {', '.join(absent)}, which reads as zeros."
        )
    for label in executor.output_labels:
        if label in outputs:
            lines.append(_summary(label, outputs[label]))
        else:
            lines.append(
                f'"{label}": has no value, since something before it is not wired.'
            )
    return lines
