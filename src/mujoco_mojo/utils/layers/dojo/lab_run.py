"""
Running saved labs on a trial's data, including labs that read other labs' outputs.

The trial data route and SensAI's check of a lab both go through here, so they cannot differ on what a lab gives.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Collection, Iterable
from pathlib import Path

import polars as pl

from mujoco_mojo.typing import SignalCategory
from mujoco_mojo.utils.dataframe import MojoDataFrame
from mujoco_mojo.utils.defaults import TIME_COLUMN_NAME
from mujoco_mojo.utils.log import get_logger

from .lab_executor import LabExecutor

__all__ = [
    "flaws",
    "lab_column",
    "lab_inputs",
    "load_executors",
    "run_labs",
    "run_on_trial",
    "split_lab_column",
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
    """The named labs and every lab whose outputs they read. A lab that is missing or cannot be read is left out."""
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
            executor = LabExecutor(json.loads(path.read_text(encoding="utf-8")))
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


def run_labs(df: MojoDataFrame, executors: dict[str, LabExecutor]) -> MojoDataFrame:
    """`df` with every output of every lab added, each lab run once what it reads is there. One that fails, or reads one that did, adds nothing."""
    remaining = dict(executors)
    progress = True
    while remaining and progress:
        progress = False
        for name, executor in list(remaining.items()):
            if any(
                column not in df.columns
                for column in executor.signal_in_columns
                if split_lab_column(column)
            ):
                continue
            del remaining[name]
            progress = True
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
    frame = run_labs(
        MojoDataFrame.read_parquet(telemetry, columns=sorted(needed)), others
    )
    absent = [
        column
        for column in executor.signal_in_columns
        if column not in frame.columns and column != TIME_COLUMN_NAME
    ]
    return absent, executor.execute(frame)


def flaws(series: pl.Series) -> list[str]:
    """What looks wrong with a lab's output: no values at all, all zeros, flat, or missing ones."""
    values = series.cast(pl.Float64)
    finite = values.filter(values.is_finite().fill_null(False))
    if finite.is_empty():
        return ["it has no values at all, only missing or infinite ones"]
    found = []
    if finite.min() == finite.max():
        found.append(
            "all zeros" if finite.min() == 0 else "flat, the same at every sample"
        )
    missing = len(values) - len(finite)
    if missing:
        found.append(f"{missing} of {len(values)} samples are missing or infinite")
    return found
