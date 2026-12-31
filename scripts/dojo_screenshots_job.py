# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""The jobs that the Dojo documentation screenshots show, so that every screenshot comes from a job with the same trials, signals, failures and error each time.

`scripts/gen_dojo_screenshots.py` runs this file in a child process to fill a work directory, then points a Dojo at it. It can also be run by hand to look at the jobs yourself:

    python scripts/dojo_screenshots_job.py monte-carlo ./shots-mc
    python scripts/dojo_screenshots_job.py optimize ./shots-opt
    mujoco-mojo dojo ./shots-mc

The Monte Carlo job is the docs' own example (`mujoco_mojo.examples.boxes_and_springs.simulation`: two boxes joined by springs) with additions so the Monitor and the Mosaic have something to show in every state: trials 3 and 8 fail a requirement, trial 6 raises an error halfway through its run, a live requirement records its verdicts as a signal, and metrics measured at the end of each trial, some with limits, give the Mosaic its statistics. The optimization job is the docs' optimization example (`mujoco_mojo.examples.boxes_and_springs_optimization.simulation`) with fewer trials, which fills the Morph tab.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import sqlite3
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Literal

import mujoco_mojo as mojo
import mujoco_mojo.examples.boxes_and_springs.simulation as base
import mujoco_mojo.examples.boxes_and_springs_optimization.simulation as optimization
import mujoco_mojo.runtime as rt

N_TRIAL = 100
"""Trials in the Monte Carlo job: the nominal trial `trial_00` and 99 sampled ones, enough to judge a requirement at 95% probability and confidence. Any more and the trial folders would be numbered with three digits."""

N_OPTIMIZATION_TRIAL = 30
"""Trials in the optimization job, enough for the optimization history to show a trend."""

FAILING_TRIALS = frozenset({3, 8})
"""The trials that fail `peak_force_in_limits`, so which they are is the same on every machine."""

ERROR_TRIAL = 6
"""The trial that raises an error halfway through its run, which is what an errored tile and the Errors card show."""

SLOWEST_SEPARATION = 2.3
"""The least the boxes have to move apart at, in m/s."""

FASTEST_SPIN = 0.5
"""The most `box1` may be left turning at, in rad/s. Most trials keep under it, but too few to show 95% of all would."""

SEED = 42

PINNED_START = datetime(2026, 2, 5, 5, 29, 45, tzinfo=UTC)
"""When every job says it started, the moment Mojo 1.0.0 was tagged, so the times the Dojo shows are the same however long ago the job was made."""

FIRST_TRIAL_AFTER = timedelta(seconds=1.5)
"""How long after its start a job's first trial begins."""


def pin_times(workdir: Path) -> None:
    """Replaces the times a finished job recorded, and the folder its logs name, with ones that are the same every time the job is made."""
    job_file = workdir / "job_status.json"
    job = json.loads(job_file.read_text())
    # when each process is free to take its next trial
    free = [PINNED_START + FIRST_TRIAL_AFTER] * job["n_proc"]
    steps = {"pending": 0.001, "generating": 0.03, "solving": 0.2}
    timed: list[float] = []
    starts: dict[int, tuple[datetime, datetime]] = {}

    for folder in sorted((workdir / "trials").iterdir()):
        status_file = folder / "trial_status.json"
        status = json.loads(status_file.read_text())
        process = free.index(min(free))
        began = now = free[process]
        # made up, but uneven, so the slowest and fastest trials are not all alike
        spread = (status["trial_num"] * 37 % 101) / 1000
        for name, usual in steps.items():
            step = status[name]
            if step["started"] is None:
                continue
            seconds = usual + (spread if name == "solving" else 0)
            step["started"] = now.isoformat()
            if step["elapsed"] is not None:
                step["elapsed"] = seconds
            now += timedelta(seconds=seconds)
        free[process] = now
        starts[status["trial_num"]] = (began, now)
        if status["completion"] in ("success", "failure"):
            timed.append((now - began).total_seconds())
        status_file.write_text(json.dumps(status))
        pin_log(folder / "mojo.log", began, now, workdir)

    job["start_time"] = PINNED_START.isoformat()
    job["elapsed"] = f"PT{(max(free) - PINNED_START).total_seconds():.6f}S"
    job["average_trial_duration"] = f"PT{sum(timed) / len(timed):.6f}S"
    job_file.write_text(json.dumps(job))
    pin_study(workdir / "study.db", starts)


def pin_log(log: Path, began: datetime, ended: datetime, workdir: Path) -> None:
    """Spreads a trial's log entries evenly over its run, and names the job's folder without the machine's path to it."""
    entries = [json.loads(line) for line in log.read_text().splitlines()]
    gap = (ended - began) / max(len(entries) - 1, 1)
    for index, entry in enumerate(entries):
        entry["timestamp"] = (began + gap * index).timestamp() * 1000
        entry["message"] = entry["message"].replace(str(workdir), workdir.name)
    log.write_text("".join(json.dumps(entry) + "\n" for entry in entries))


def pin_study(study: Path, times: dict[int, tuple[datetime, datetime]]) -> None:
    """Gives the trials of an optimization's study the times their status files have."""
    if not study.exists():
        return
    with contextlib.closing(sqlite3.connect(study)) as database, database:
        database.executemany(
            "UPDATE trials SET datetime_start = ?, datetime_complete = ? WHERE number = ?",
            [
                (
                    began.replace(tzinfo=None).isoformat(" "),
                    ended.replace(tzinfo=None).isoformat(" "),
                    number,
                )
                for number, (began, ended) in times.items()
            ],
        )


def trial_number(mojo_model: mojo.MojoModel) -> int:
    """The number of the trial being run, read from the name of its folder (`trial_07` is 7)."""
    return int(mojo_model.trial_dir.name.rsplit("_", 1)[1])


generate = base.generate
"""The docs example's model: two boxes and the springs between them. It leaves out its skybox when the images are not there, which they are not in the repository."""


def last_value(df: mojo.utils.MojoDataFrame, signal: str) -> float:
    """A signal at the end of the trial."""
    return float(df[signal].to_numpy()[-1])


def runtime(
    mojo_model: mojo.MojoModel,
    runtime_manager: rt.RuntimeManager,
    state: mojo.MjState,
    *args: object,
    **kwargs: object,
) -> mojo.MojoModel:
    """The docs example's run, with two requirements, three metrics and one trial that breaks halfway through. The metrics with limits are requirements too."""
    trial = trial_number(mojo_model)
    us = base.US

    def stays_in_family(
        mojo_model: mojo.MojoModel,
        state: mojo.MjState,
        df: mojo.utils.MojoDataFrame | None,
    ) -> tuple[bool, str]:
        """Fails the trials in `FAILING_TRIALS`, whatever their data holds, so the failures are the same on every machine."""
        passed = trial not in FAILING_TRIALS
        return passed, "within limits" if passed else "peak force over the limit"

    def always_passes(
        mojo_model: mojo.MojoModel,
        state: mojo.MjState,
        df: mojo.utils.MojoDataFrame | None,
    ) -> tuple[bool, str]:
        """A live check, which is what puts a `PASS`/`FAIL` signal next to the telemetry."""
        return True, "ok"

    runtime_manager.add_requirement(stays_in_family, name="peak_force_in_limits")
    runtime_manager.add_requirement(always_passes, name="boxes_stay_apart", every=100)

    @runtime_manager.metric(
        unit=us["m/s"],
        lower=SLOWEST_SEPARATION * us["m/s"],
        direction=mojo.Direction.MAXIMIZE,
        comment="How fast the boxes move apart when the run ends.",
    )
    def separation_speed(
        mojo_model: mojo.MojoModel,
        state: mojo.MjState,
        df: mojo.utils.MojoDataFrame | None = None,
    ) -> float:
        """How fast the boxes move apart."""
        if df is None:
            raise RuntimeError("The trial has no telemetry")
        return last_value(df, "Bodies/box2/xvelp:x") - last_value(
            df, "Bodies/box1/xvelp:x"
        )

    @runtime_manager.metric(
        unit=us["rad/s"],
        upper=FASTEST_SPIN * us["rad/s"],
        direction=mojo.Direction.MINIMIZE,
        comment="How fast box 1 is turning when the run ends.",
    )
    def spin_rate(
        mojo_model: mojo.MojoModel,
        state: mojo.MjState,
        df: mojo.utils.MojoDataFrame | None = None,
    ) -> float:
        """How fast the uneven springs leave box 1 turning."""
        if df is None:
            raise RuntimeError("The trial has no telemetry")
        return last_value(df, "Bodies/box1/xvelr:m")

    @runtime_manager.metric(
        unit=us.J,
        direction=mojo.Direction.MAXIMIZE,
        comment="The kinetic energy of both boxes when the run ends.",
    )
    def kinetic_energy(
        mojo_model: mojo.MojoModel,
        state: mojo.MjState,
        df: mojo.utils.MojoDataFrame | None = None,
    ) -> float:
        """The kinetic energy the springs gave both boxes."""
        if df is None:
            raise RuntimeError("The trial has no telemetry")
        return last_value(df, "Bodies/box1:ke_total") + last_value(
            df, "Bodies/box2:ke_total"
        )

    with runtime_manager as rm:
        handoff = mojo_model.get_user_data(base.Handoff)
        if not mojo_model.mjcf.worldbody:
            raise RuntimeError("The model has no worldbody")

        if (
            mojo_model.is_nominal
        ):  # only the first trial is recorded, which is what the Animation panel plays
            rt.VideoRecorder(
                path=mojo_model.trial_dir / "runtime-anim.gif",
                camera_name=base.FIXED_CAMERA_NAME,
                show_loads=True,
            ).setup(state).register_to_rm()

        handoff.add_spring_force("pz")
        handoff.add_spring_force("mz")

        if rm.signal_manager:
            rm.signal_manager.record_decimation = 10
            for b in mojo_model.mjcf.worldbody.walk_bodies():
                b.request(
                    channels=[
                        "ke_total",
                        "ke_trans",
                        "ke_rot",
                        "xpos",
                        "xvelp",
                        "xvelr",
                    ]
                )
            handoff.box1_rot.request()

        while state.data.time < 2.0:
            rm.step(state)
            if trial == ERROR_TRIAL and state.data.time > 1.0:
                raise RuntimeError("simulated sensor fault at t=1.0 s")

    return mojo_model


def run_monte_carlo(workdir: Path) -> None:
    """Runs the Monte Carlo job into `workdir`, replacing what is there."""
    mojo.utils.MojoRunner(
        generator=generate,
        runtime=runtime,
        workdir=workdir,
        config=mojo.utils.MonteCarloConfig(n_trial=N_TRIAL, n_proc=4, resume=False),
        seed=SEED,
    ).run(clean_workdir=True)


def run_optimization(workdir: Path) -> None:
    """Runs the optimization job into `workdir`, with its study database where the Morph tab reads it."""
    mojo.utils.MojoRunner(
        generator=optimization.generate,
        runtime=optimization.runtime,
        objective=optimization.objective,
        workdir=workdir,
        config=mojo.utils.OptimizerConfig(
            n_trial=N_OPTIMIZATION_TRIAL,
            # with more, the sampler proposes from whichever trials have finished, which differs from run to run
            n_proc=1,
            direction=mojo.Direction.MINIMIZE,
            sampler=mojo.Sampler.TPE,
            storage=f"sqlite:///{workdir / 'study.db'}",
            resume=False,
        ),
        seed=SEED,
    ).run(clean_workdir=True)


def main(argv: list[str] | None = None) -> None:
    """Runs the job the screenshots are taken of."""
    parser = argparse.ArgumentParser(description="Run a job for the Dojo screenshots.")
    parser.add_argument("kind", choices=["monte-carlo", "optimize"])
    parser.add_argument("workdir", type=Path)
    args = parser.parse_args(argv)

    mojo.utils.setup_logger()
    kind: Literal["monte-carlo", "optimize"] = args.kind
    workdir = args.workdir.resolve()
    if kind == "monte-carlo":
        run_monte_carlo(workdir)
    else:
        run_optimization(workdir)
    pin_times(workdir)


if __name__ == "__main__":
    main()
