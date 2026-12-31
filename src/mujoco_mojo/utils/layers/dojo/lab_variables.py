# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""The values a trial has one of: its number, its named values and its metrics.

The Signal Lab's Variable node reads one as a signal that holds it at every sample, through a `Variable/<name>` column added to the trial's data.
"""

from __future__ import annotations

from collections.abc import Collection
from pathlib import Path

import polars as pl
from pydantic import BaseModel, ValidationError

from mujoco_mojo.utils.dataframe import MojoDataFrame
from mujoco_mojo.utils.job_table import MAX_INPUT_SIZE
from mujoco_mojo.utils.log import get_logger
from mujoco_mojo.utils.signal_metadata import ColumnMetadata
from mujoco_mojo.utils.statusing import TRIAL_STATUS_FNAME, TrialStatus

from .trial_dists import extract_sampled_values, read_named_values, stored_unit

__all__ = [
    "TRIAL_NUMBER",
    "TrialVariable",
    "add_variables",
    "read_variables",
    "variable_column",
    "variable_metadata",
]

logger = get_logger(__name__)

TRIAL_NUMBER = "Trial/number"
_PREFIX = "Variable/"


class TrialVariable(BaseModel):
    """A value a trial has one of."""

    name: str
    """`Trial/number`, `Named/<name>` (with `[i]` for one of several numbers) or `Metric/<name>`."""

    value: float
    """The value in this trial."""
    unit: str | None = None
    """The unit of the value."""
    description: str = ""
    """What the value is."""


def variable_column(name: str) -> str:
    """The column that holds a variable."""
    return f"{_PREFIX}{name}"


def _named(trial_dir: Path) -> list[TrialVariable]:
    raw = read_named_values(trial_dir)
    entries = raw.get("root", raw)
    found: list[TrialVariable] = []
    for name, entry in entries.items():
        # text and other draws that are not numbers give nothing
        values = extract_sampled_values(raw, name)
        if values is None or len(values) > MAX_INPUT_SIZE:
            continue
        for index, value in enumerate(values):
            suffix = f"[{index}]" if len(values) > 1 else ""
            found.append(
                TrialVariable(
                    name=f"Named/{name}{suffix}",
                    value=value,
                    unit=stored_unit(raw, name),
                    description=entry.get("comment") or "",
                )
            )
    return found


def _from_status(trial_dir: Path) -> list[TrialVariable]:
    path = trial_dir / TRIAL_STATUS_FNAME
    try:
        status = TrialStatus.model_validate_json(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        logger.debug(f"No trial status from {path}: {exc}")
        return []
    found = [TrialVariable(name=TRIAL_NUMBER, value=status.trial_num)]
    found.extend(
        TrialVariable(
            name=f"Metric/{metric.name}",
            value=metric.value,
            unit=None if metric.unit is None else str(metric.unit.name),
            description=metric.comment,
        )
        for metric in status.metrics
        if metric.value is not None
    )
    return found


def read_variables(trial_dir: Path) -> dict[str, TrialVariable]:
    """Every variable of a trial, by name. What a trial did not save is left out."""
    return {v.name: v for v in [*_from_status(trial_dir), *_named(trial_dir)]}


def variable_metadata(trial_dir: Path) -> dict[str, ColumnMetadata]:
    """The metadata of the variable columns that have a unit or a description."""
    found: dict[str, ColumnMetadata] = {}
    for name, variable in read_variables(trial_dir).items():
        raw = {"unit": variable.unit, "description": variable.description}
        given = {key: value for key, value in raw.items() if value}
        if not given:
            continue
        try:
            found[variable_column(name)] = ColumnMetadata.validated(given)
        except ValidationError as exc:
            logger.warning(f"Ignoring invalid metadata of '{name}': {exc}")
    return found


def add_variables(
    df: MojoDataFrame, trial_dir: Path, names: Collection[str]
) -> MojoDataFrame:
    """`df` with a column for each of `names` the trial has."""
    if not names:
        return df
    known = read_variables(trial_dir)
    columns = [
        pl.Series(
            variable_column(name), [known[name].value] * len(df), dtype=pl.Float64
        )
        for name in sorted(names)
        if name in known
    ]
    return MojoDataFrame.from_pl(df.hstack(columns)) if columns else df
