# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""Running saved labs on a trial's data, including labs that read other labs' outputs.

The trial data route and SensAI's check of a lab both go through here, so they cannot differ on what a lab gives.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Collection, Iterable, Mapping
from pathlib import Path

import polars as pl

from mujoco_mojo.typing import SignalCategory
from mujoco_mojo.utils.dataframe import MojoDataFrame
from mujoco_mojo.utils.defaults import TIME_COLUMN_NAME
from mujoco_mojo.utils.log import get_logger

from .lab_executor import LabExecutor
from .lab_variables import add_variables

__all__ = [
    "dependency_order",
    "flaws",
    "lab_column",
    "lab_inputs",
    "load_executors",
    "run_labs",
    "run_on_trial",
    "split_lab_column",
    "variable_names",
]

logger = get_logger(__name__)

_PREFIX = f"{SignalCategory.LAB}/"


def lab_column(name: str, output: str) -> str:
    """The signal a lab's output is, `Lab/<name>/<output>`."""
    return f"{_PREFIX}{name}/{output}"


def split_lab_column(column: str) -> tuple[str, str] | None:
    """The lab and output of a `Lab/<name>/<output>` signal, or None for any other."""
    if not column.startswith(_PREFIX):
        return None
    # a lab's name may hold `/` (folders), so the output is what follows the last one
    name, separator, output = column[len(_PREFIX) :].rpartition("/")
    return (name, output) if separator else None


def load_executors(
    names: Iterable[str], resolve: Callable[[str], Path]
) -> dict[str, LabExecutor]:
    """The named labs and every lab whose outputs they read, without their Inspectors. A lab that is missing or cannot be read is left out."""
    executors: dict[str, LabExecutor] = {}
    waiting = list(names)
    while waiting:
        name = waiting.pop()
        if name in executors:
            continue
        path = resolve(name)
        if not path.exists():
            continue
        try:
            executor = LabExecutor(
                json.loads(path.read_text(encoding="utf-8")), inspectors=False
            )
        except Exception as exc:
            logger.warning(f"Lab '{name}' could not be read: {exc}")
            continue
        executors[name] = executor
        for column in executor.signal_in_columns:
            if read := split_lab_column(column):
                waiting.append(read[0])
    return executors


def lab_inputs(
    executors: Iterable[LabExecutor], available: Collection[str]
) -> set[str]:
    """The recorded signals that have to be read to run these labs, and time."""
    needed: set[str] = {TIME_COLUMN_NAME}
    for executor in executors:
        needed.update(executor.signal_in_columns)
        # a rotation or translation reads the other components of its vector and its frame
        needed.update(executor.frame_dependencies)
    return needed & set(available)


def variable_names(executors: Iterable[LabExecutor]) -> set[str]:
    """The trial values these labs read."""
    return {name for executor in executors for name in executor.variable_names}


def dependency_order(reads: Mapping[str, Iterable[str]]) -> list[str]:
    """The labs of `reads`, which maps each to the signals it reads, with each after the labs whose outputs it reads.

    Labs in a loop cannot run in any order, and come out in no particular one.

    Returns:
        The names in order.

    """
    order: list[str] = []
    seen: set[str] = set()
    for root in reads:
        # a lab comes off the stack twice: to push what it reads, and again once those are placed
        stack = [(root, False)]
        while stack:
            name, placeable = stack.pop()
            if placeable:
                order.append(name)
            elif name not in seen:
                seen.add(name)
                stack.append((name, True))
                stack.extend(
                    (read[0], False)
                    for column in reads[name]
                    if (read := split_lab_column(column)) and read[0] in reads
                )
    return order


def run_labs(df: MojoDataFrame, executors: dict[str, LabExecutor]) -> MojoDataFrame:
    """`df` with every output of every lab added, each lab run once what it reads is there. One that fails, or reads one that did, adds nothing."""
    order = dependency_order(
        {name: executor.signal_in_columns for name, executor in executors.items()}
    )
    for name in order:
        executor = executors[name]
        if any(
            column not in df.columns
            for column in executor.signal_in_columns
            if split_lab_column(column)
        ):
            continue
        try:
            outputs = executor.execute(df)
            added: list[pl.Series] = [
                series.rename(lab_column(name, output))
                for output, series in outputs.items()
            ]
            if added:
                df = MojoDataFrame.from_pl(df.hstack(added))
        except Exception as exc:
            logger.warning(f"Lab '{name}' execution failed: {exc}")
    return df


def run_on_trial(
    executor: LabExecutor, telemetry: Path, resolve: Callable[[str], Path]
) -> tuple[list[str], dict[str, pl.Series]]:
    """What a lab makes of a trial's recorded signals, reading only the ones it needs, and the signals it reads that the trial does not have."""
    available = pl.read_parquet_schema(telemetry)
    read = [split_lab_column(c) for c in executor.signal_in_columns]
    others = load_executors((lab[0] for lab in read if lab), resolve)
    needed = lab_inputs([executor, *others.values()], available)
    recorded = MojoDataFrame.read_parquet(telemetry, columns=sorted(needed))
    frame = run_labs(
        add_variables(
            recorded, telemetry.parent, variable_names([executor, *others.values()])
        ),
        others,
    )
    absent = [
        column
        for column in executor.signal_in_columns
        if column not in frame.columns and column != TIME_COLUMN_NAME
    ]
    return absent, executor.execute(frame)


def flaws(
    series: pl.Series, by_frequency: bool = False, trimmed: bool = False
) -> list[str]:
    """What looks wrong with a lab's output: no values at all, all zeros, flat, or missing ones. An output that is `by_frequency` may end early, and one that is `trimmed` may have gaps."""
    values = series.cast(pl.Float64)
    if by_frequency:
        # the rows past the end of a spectrum are empty by design
        filled = values.is_not_null().arg_true()
        values = values.head(int(filled[-1]) + 1 if len(filled) else 0)
    finite = values.filter(values.is_finite().fill_null(False))
    if finite.is_empty():
        return ["it has no values at all, only missing or infinite ones"]
    found = []
    if finite.min() == finite.max():
        found.append(
            "all zeros" if finite.min() == 0 else "flat, the same at every sample"
        )
    missing = len(values) - len(finite)
    if missing and not trimmed:
        found.append(f"{missing} of {len(values)} samples are missing or infinite")
    return found
