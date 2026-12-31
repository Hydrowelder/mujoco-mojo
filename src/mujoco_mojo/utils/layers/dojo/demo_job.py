# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""The job the Dojo's quick tours are shown on: the boxes and springs example with requirements, metrics, and a trial that errors, run once in a process of its own.

Raise `DEMO_VERSION` to have it run again, after changing what is run here or in the example.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

from filelock import FileLock, Timeout

from mujoco_mojo.meta import DEMO_DIR
from mujoco_mojo.utils.detached import start_detached

if TYPE_CHECKING:
    from mujoco_mojo import MjState, MojoModel
    from mujoco_mojo.runtime import RuntimeManager
    from mujoco_mojo.utils import MojoDataFrame
    from mujoco_mojo.utils.statusing import JobStatus

__all__ = [
    "is_building",
    "is_ready",
    "load",
    "start_building",
    "take_failure",
    "workdir",
]

DEMO_VERSION = 1
"""Names the folder the demo is kept in."""

N_TRIAL = 20
SEED = 1
"""Fixed, so the demo is the same wherever it is run and the tours can name what is in it."""
ERRORED_TRIAL = 7
"""The trial that raises once it has run, so there is an error to look at."""

_DONE = "done"
"""Written into the workdir once every trial has run."""

_started: list[subprocess.Popen[bytes]] = []
"""The process this one started, which takes a moment to hold the lock."""


def workdir() -> Path:
    """Where this version of the demo is kept."""
    return DEMO_DIR / f"v{DEMO_VERSION}"


def is_ready() -> bool:
    """Whether the demo has run to its end."""
    return (workdir() / _DONE).is_file()


def _lock() -> FileLock:
    DEMO_DIR.mkdir(parents=True, exist_ok=True)
    return FileLock(DEMO_DIR / f"v{DEMO_VERSION}.lock")


def is_building() -> bool:
    """Whether a process is running the demo now."""
    if any(process.poll() is None for process in _started):
        return True
    lock = _lock()
    try:
        lock.acquire(blocking=False)
    except Timeout:
        return True
    lock.release()
    return False


def take_failure() -> bool:
    """Whether the process this one started ended without making the demo. Says so once, so that the next ask tries again."""
    if is_ready() or not any(process.poll() not in (None, 0) for process in _started):
        return False
    _started.clear()
    return True


def load() -> JobStatus:
    """The demo as the Dojo serves a job. Only once `is_ready`."""
    from mujoco_mojo.utils.statusing import JOB_STATUS_FNAME, JobStatus

    job = JobStatus.model_validate_json(
        (workdir() / JOB_STATUS_FNAME).read_text(encoding="utf-8")
    )
    job.refresh_from_disk(n_proc=1, persist=False)
    return job


def start_building() -> subprocess.Popen[bytes] | None:
    """Runs the demo in a process of its own, which goes on if this one exits. What it prints goes to `v<N>.log` beside it.

    Returns:
        The process, or None when the demo is there or being made.

    Raises:
        OSError: If the process cannot be started.

    """
    if is_ready() or is_building():
        return None
    # the process lowers its own priority elsewhere
    flags = subprocess.BELOW_NORMAL_PRIORITY_CLASS if sys.platform == "win32" else 0
    process = start_detached(
        [__name__], DEMO_DIR / f"v{DEMO_VERSION}.log", creationflags=flags
    )
    _started[:] = [process]
    return process


def _runtime(
    mojo_model: MojoModel,
    runtime_manager: RuntimeManager,
    state: MjState,
    *args: Any,
    **kwargs: Any,
) -> MojoModel:
    """The example's runtime, with checks on how the boxes part."""
    from mujoco_mojo import Direction
    from mujoco_mojo.examples.boxes_and_springs import simulation

    @runtime_manager.requirement()
    def boxes_clear(
        mojo_model: MojoModel, state: MjState, df: MojoDataFrame | None
    ) -> tuple[bool | None, str]:
        """The boxes end far enough apart."""
        if df is None:
            return None, ""
        gap = float(df["Bodies/box2/xpos:x"][-1] - df["Bodies/box1/xpos:x"][-1])
        return gap > 5.1, f"{gap:.2f} m apart"

    # the limits are set so that a few of the sampled springs miss each one
    @runtime_manager.metric(lower=2.532, direction=Direction.MAXIMIZE)
    def separation_speed(
        mojo_model: MojoModel, state: MjState, df: MojoDataFrame | None
    ) -> float | None:
        """How fast the boxes draw apart at the end."""
        if df is None:
            return None
        return float(df["Bodies/box2/xvelp:x"][-1] - df["Bodies/box1/xvelp:x"][-1])

    @runtime_manager.metric(upper=0.68, direction=Direction.MINIMIZE)
    def spin(
        mojo_model: MojoModel, state: MjState, df: MojoDataFrame | None
    ) -> float | None:
        """The first box's greatest turn rate about its y axis, which unequal springs cause."""
        if df is None:
            return None
        peak = df["Bodies/box1/xvelr:y"].abs().max()
        return peak if isinstance(peak, float) else None

    @runtime_manager.metric(direction=Direction.MAXIMIZE)
    def kinetic_energy(
        mojo_model: MojoModel, state: MjState, df: MojoDataFrame | None
    ) -> float | None:
        """The energy of both boxes at the end."""
        if df is None:
            return None
        return float(df["Bodies/box1:ke_total"][-1] + df["Bodies/box2:ke_total"][-1])

    result = simulation.runtime(mojo_model, runtime_manager, state, *args, **kwargs)
    if int(mojo_model.trial_dir.name.rsplit("_", 1)[1]) == ERRORED_TRIAL:
        msg = "An error raised on purpose, so the demo has one to show."
        raise RuntimeError(msg)
    return result


def build() -> None:
    """Runs the demo, one trial at a time, unless it is there or another process is at it."""
    lock = _lock()
    try:
        lock.acquire(blocking=False)
    except Timeout:
        return
    try:
        if is_ready():
            return
        if sys.platform != "win32":
            os.nice(10)

        import mujoco_mojo as mojo
        from mujoco_mojo.examples.boxes_and_springs import simulation

        mojo.utils.setup_logger()
        mojo.utils.MojoRunner(
            generator=simulation.generate,
            runtime=_runtime,
            workdir=workdir(),
            seed=SEED,
            config=mojo.utils.MonteCarloConfig(n_trial=N_TRIAL, n_proc=1, resume=False),
        ).run(clean_workdir=True, cleanup_delay=0)
        (workdir() / _DONE).touch()
    finally:
        lock.release()


if __name__ == "__main__":
    build()
