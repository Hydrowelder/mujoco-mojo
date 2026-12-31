# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""What SensAI reads from disk for a lab: the open trial and the saved templates.

`LabExecutor` does not report mistakes, so SensAI is told what each output came to on the open trial after each edit. The recorded signals are read from the trial's own file, and only the ones the lab needs.
"""

from __future__ import annotations

import copy
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import polars as pl
from fastapi import HTTPException

from mujoco_mojo.utils.dataframe import ColumnManifest, MojoDataFrame
from mujoco_mojo.utils.layers.dojo import (
    lab_index,
    lab_move,
    lab_problems,
    lab_run,
    lab_variables,
)
from mujoco_mojo.utils.layers.dojo.lab_executor import LabExecutor
from mujoco_mojo.utils.layers.dojo.lab_graph import LabGraph
from mujoco_mojo.utils.layers.dojo.lab_move import LabMove
from mujoco_mojo.utils.layers.dojo.routers.mosaic import (
    _get_lab_dir,
    _resolve_lab_path,
    _sanitize_lab_name,
    _sanitize_lab_path,
)
from mujoco_mojo.utils.log import get_logger
from mujoco_mojo.utils.signal_metadata import ColumnMetadata
from mujoco_mojo.utils.statusing import JobStatus

from . import lab_graph_delta as engine
from .model_patch import PatchError

__all__ = [
    "check_outputs",
    "free_lab_name",
    "input_metadata",
    "inspect_labs",
    "is_saved",
    "proposed_move",
    "saved_lab",
    "saved_names",
    "saved_templates",
    "trial_telemetry",
    "usable_name",
    "with_lab_signals",
]

logger = get_logger(__name__)

_MOST_LISTED = 20
"""How many labs with problems are shown in full when all are checked."""

_MOST_NAMED = 50
"""How many saved labs are named when one asked for is not there."""


def _load(name: str) -> lab_index.SavedLab | str | None:
    """The saved lab `name`, why it cannot be read, or None when no saved lab has that name. Files are read through `lab_index`, which reads one again only when it changed."""
    try:
        path = _resolve_lab_path(name)
        if not path.is_file():
            return None
        return lab_index.read_graph(path)
    except HTTPException:
        return None
    except (ValueError, OSError) as exc:
        return str(exc).split("\n")[0]


def _no_lab(name: str) -> str:
    known = ", ".join(saved_names()[0][:_MOST_NAMED]) or "none"
    return f'No saved lab is named "{name}". The saved labs are: {known}.'


def saved_names() -> tuple[list[str], list[str]]:
    """The names of the saved labs, and their folders, the empty ones included."""
    folder = _get_lab_dir()
    labs = sorted(
        p.relative_to(folder).with_suffix("").as_posix() for p in folder.rglob("*.json")
    )
    folders = sorted(
        p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_dir()
    )
    return labs, folders


def with_lab_signals(manifest: ColumnManifest) -> ColumnManifest:
    """The manifest with the `Lab/<name>/<output>` signals of every saved lab that can run on its recorded ones.

    The browser leaves them out of a message, so it does not grow with every lab, and the labs are read here instead, where a file that did not change costs nothing. With no trial open there is nothing to run them on, so nothing is added.

    Returns:
        The manifest.

    """
    recorded = manifest["all"]
    if not recorded:
        return manifest
    labs = lab_index.read_labs(_get_lab_dir())
    known = set(recorded)
    made = [c for c in lab_index.lab_columns(labs, recorded) if c not in known]
    if not made:
        return manifest
    declared = lab_index.column_metadata(labs)
    return {
        **manifest,
        "all": [*recorded, *made],
        "column_metadata": {
            **manifest["column_metadata"],
            **{c: declared[c] for c in made if c in declared},
        },
    }


def saved_lab(name: str) -> LabGraph:
    """The graph of the saved lab `name`.

    Returns:
        The graph.

    Raises:
        PatchError: If no saved lab has that name or it cannot be read, saying which and what the saved labs are.

    """
    found = _load(name)
    if found is None:
        raise PatchError(_no_lab(name))
    if isinstance(found, str):
        raise PatchError(f'The saved lab "{name}" cannot be read: {found}')
    return found.graph


def is_saved(name: str) -> bool:
    """Whether a saved lab has this name."""
    return _resolve_lab_path(name).exists()


def free_lab_name(name: str) -> str:
    """`name` made safe to save under, folders included, with a number added while a saved lab has it, so saving cannot overwrite one."""
    base = _sanitize_lab_name(name)
    free = base
    number = 2
    while is_saved(free):
        free = f"{base}_{number}"
        number += 1
    return free


def usable_name(name: str) -> bool:
    """Whether anything is left of a name once it is made safe, for the lab itself and not only its folders."""
    return bool(_sanitize_lab_path(name.rpartition("/")[2]))


def proposed_move(source: str, into: str) -> LabMove:
    """The move of a saved lab or folder into the folder `into`, checked against the labs as they are. Nothing is changed.

    `source` may be the last part of a name when only one lab or folder ends in it.

    Returns:
        The move.

    Raises:
        ValueError: If the move cannot be made.
        OSError: If there is nothing to move, or something is in the way.

    """
    source = source.strip().strip("/")
    labs, folders = saved_names()
    if source not in labs and source not in folders:
        found = [n for n in (*labs, *folders) if n.rpartition("/")[2] == source]
        if len(found) > 1:
            raise ValueError(
                f'Several are named "{source}": {", ".join(found)}. Say which.'
            )
        source = found[0] if found else source
    safe = _sanitize_lab_path(into)
    if into.strip("/ ") and not safe:
        raise ValueError(f'"{into}" cannot be the name of a folder.')
    is_folder = source not in labs and source in folders
    lab_move.plan_move(_get_lab_dir(), source, safe, is_folder)
    if lab_move.moved_path(source, safe) == source:
        raise ValueError(f'"{source}" is already there.')
    return LabMove(source=source, into=safe, is_folder=is_folder)


def saved_templates() -> dict[str, dict[str, Any]]:
    """The graph of every saved lab that is a template, by name, each a copy to change. One that cannot be read is left out."""
    folder = _get_lab_dir()
    found: dict[str, dict[str, Any]] = {}
    # the index knows which files are templates, so only those are read
    for summary in lab_index.read_labs(folder):
        if not summary.is_template:
            continue
        template = _load(summary.name)
        if isinstance(template, lab_index.SavedLab):
            found[summary.name] = copy.deepcopy(template.raw)
    return dict(sorted(found.items()))


def _problem_lines(
    graph: LabGraph,
    telemetry: Path | None,
    metadata: Mapping[str, ColumnMetadata],
) -> list[str]:
    """One line for each thing wrong with a lab, naming the node, as the Lab's problems list finds them."""
    lines = []
    for problem in lab_problems.find_problems(
        graph, telemetry, _resolve_lab_path, metadata
    ):
        node = None if problem.node is None else graph.node(problem.node)
        if node is None:
            lines.append(f"- {problem.message}")
            continue
        what = node.properties.get("column") or node.properties.get("label")
        named = f' "{what}"' if what else ""
        lines.append(f"- n{node.id} ({node.kind}{named}): {problem.message}")
    kinds = {n.kind for n in graph.nodes}
    if "signal_out" not in kinds:
        lines.append(
            "- It is a template, so it was not run. Check a lab that uses it."
            if "template_out" in kinds
            else "- It has no output yet."
        )
    return lines


def inspect_labs(
    open_lab: engine.LabDraft,
    open_name: str,
    saved: Sequence[str],
    every_saved: bool,
    telemetry: Path | None,
    metadata: Mapping[str, ColumnMetadata],
) -> str:
    """What is wrong with the open lab, or with `saved` labs or `every_saved` one.

    A saved lab asked for by name is shown with its nodes, since the model cannot see it otherwise. When all are checked, only the ones with problems are listed, up to `_MOST_LISTED`.

    Returns:
        The report.

    """
    text = [
        "Checked on the open trial."
        if telemetry is not None
        else "No trial is open, so nothing was run and only the wiring and units were checked."
    ]

    if not saved and not every_saved:
        if not open_lab.graph.nodes:
            return "The open lab is empty. To check saved labs, name them in saved_labs or set every_saved_lab."
        title = f'The open lab "{open_name}"' if open_name else "The open lab"
        lines = _problem_lines(open_lab.graph, telemetry, metadata)
        text += [f"{title}:", *(lines or ["No problems found."])]
        return "\n".join(text)

    # only the labs asked for are read, and a lab that did not change since the last time is not read again
    names = saved_names()[0] if every_saved else list(saved)
    if not names:
        return "There are no saved labs."
    fine: list[str] = []
    more: list[str] = []
    listed = 0
    for name in names:
        found = _load(name)
        if found is None:
            text.append(_no_lab(name))
            continue
        if isinstance(found, str):
            lines = [f"- It cannot be read: {found}"]
        else:
            lines = _problem_lines(found.graph, telemetry, metadata)
        if every_saved and not lines:
            fine.append(name)
        elif every_saved and listed == _MOST_LISTED:
            more.append(name)
        else:
            listed += 1
            text.append(f'Saved lab "{name}":')
            if not every_saved and not isinstance(found, str):
                text.append(
                    engine.describe_lab(engine.LabDraft(graph=found.graph), metadata)
                )
                text.append("Problems:")
            text += lines or ["No problems found."]
    if more:
        text.append(f"These have problems too: {', '.join(more)}.")
    if fine:
        text.append(f"No problems found in: {', '.join(fine)}.")
    return "\n".join(text)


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
    """The metadata of the signals a lab may read, as they are recorded.

    What the browser sent may be in the units the viewer shows, so the trial's file and the saved labs come first and it only fills in what they do not have.

    Returns:
        The metadata, by signal name.

    """
    found = dict(browser)
    try:
        if telemetry is not None:
            found.update(MojoDataFrame.read_column_metadata(telemetry))
            found.update(lab_variables.variable_metadata(telemetry.parent))
        found.update(lab_index.column_metadata(lab_index.read_labs(_get_lab_dir())))
    except Exception as exc:
        logger.warning(f"Could not read signal metadata: {exc}")
    return found


def _summary(
    label: str, series: pl.Series, by_frequency: bool = False, trimmed: bool = False
) -> str:
    values = series.cast(pl.Float64)
    finite = values.filter(values.is_finite().fill_null(False))
    found = lab_run.flaws(series, by_frequency, trimmed)
    if finite.is_empty():
        return f'"{label}": WARNING, {found[0]}.'
    low, high, mean = finite.min(), finite.max(), finite.mean()
    line = f'"{label}": min {low:.4g}, max {high:.4g}, mean {mean:.4g}.'
    return line + "".join(f" WARNING: {flaw}." for flaw in found)


def check_outputs(graph: LabGraph, telemetry: Path | None) -> list[str]:
    """One line for each output of the lab on the open trial, or why it was not run."""
    executor = LabExecutor(graph.model_dump(mode="json"))
    if not executor.output_labels:
        return []
    if telemetry is None:
        return ["The lab was not run on data, since no trial is open."]
    try:
        absent, outputs = lab_run.run_on_trial(executor, telemetry, _resolve_lab_path)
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
            by_frequency = label in executor.spectral_outputs
            trimmed = label in executor.trimmed_outputs
            lines.append(_summary(label, outputs[label], by_frequency, trimmed))
        else:
            lines.append(
                f'"{label}": has no value, since something before it is not wired.'
            )
    return lines
