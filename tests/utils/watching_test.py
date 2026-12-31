# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

import io
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from rich.console import Console
from typer.testing import CliRunner

import mujoco_mojo.utils.watching as watching_module
from mujoco_mojo.utils.layers.cli import cli_app
from mujoco_mojo.utils.runner import MojoRunner, MonteCarloConfig
from mujoco_mojo.utils.statusing import (
    JOB_STATUS_FNAME,
    TRIAL_STATUS_FNAME,
    ExecutionMode,
    JobStatus,
    TrialStatus,
)
from mujoco_mojo.utils.watching import WatchOutcome, watch_job

REPORT = "MOJO_RUNTIME_REPORT.md"


def _generate(mojo_model: Any, overrides: Any, *args: Any, **kwargs: Any) -> Any:
    return mojo_model


class SlurmCluster:
    """A submitted job whose array tasks finish one at a time, the way workers on compute nodes do."""

    def __init__(
        self,
        workdir: Path,
        monkeypatch: pytest.MonkeyPatch,
        *,
        n_trial: int = 3,
        job_id: str | None = "4242",
    ) -> None:
        self.workdir = workdir
        self.monkeypatch = monkeypatch
        self.runner = MojoRunner(
            generator=_generate,
            generator_path="sim.generate",
            workdir=workdir,
            config=MonteCarloConfig(n_trial=n_trial, n_proc=1, resume=True),
        )
        job = self.runner.prepare_slurm_job()
        assert job is not None
        job.status.slurm_job_id = job_id
        job.status.dump_to_path(workdir / JOB_STATUS_FNAME)
        self.pending = list(job.to_run)

    def finish_next_trial(self) -> int | None:
        """Runs the next waiting array task exactly as the sbatch script does (`SLURM_ARRAY_TASK_ID` picks the trial)."""
        if not self.pending:
            return None
        trial_num = self.pending.pop(0)
        self.monkeypatch.setenv("SLURM_ARRAY_TASK_ID", str(trial_num))
        try:
            self.runner.run(trial_nums=[trial_num])
        finally:
            self.monkeypatch.delenv("SLURM_ARRAY_TASK_ID")
        return trial_num

    def advance(self, seconds: float) -> None:
        """Stands in for the watcher's sleep: one more array task finishes while it waits."""
        self.finish_next_trial()

    def on_disk(self) -> JobStatus:
        return JobStatus.model_validate_json(
            (self.workdir / JOB_STATUS_FNAME).read_text()
        )


def _first_trial_start(job: JobStatus) -> datetime:
    """The earliest time any step of any trial began, read straight off the trials' status files."""
    starts: list[datetime] = []
    for trial_num in job.trial_nums:
        path = job.trial_num_to_path(trial_num) / TRIAL_STATUS_FNAME
        if not path.exists():
            continue
        status = TrialStatus.model_validate_json(path.read_text())
        starts += [
            step.started
            for step in (status.pending, status.generating, status.solving)
            if step.started is not None
        ]
    return min(starts)


@pytest.fixture
def cluster(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> SlurmCluster:
    monkeypatch.setattr(
        "mujoco_mojo.settings.GLOBAL_SETTINGS_FILE", tmp_path / "no-global.toml"
    )
    return SlurmCluster(tmp_path / "work", monkeypatch)


def _console() -> tuple[Console, io.StringIO]:
    buffer = io.StringIO()
    return Console(file=buffer, width=300, force_terminal=False), buffer


def _scheduler(monkeypatch: pytest.MonkeyPatch, answer: bool | None) -> list[str]:
    """Makes the scheduler answer every query the same way, and returns the job ids it was asked about."""
    asked: list[str] = []

    def active(job_id: str) -> bool | None:
        asked.append(job_id)
        return answer

    monkeypatch.setattr(watching_module, "slurm_job_active", active)
    return asked


# --- what the status file looks like without a watcher ---


def test_the_status_file_is_stale_once_workers_finish(cluster: SlurmCluster) -> None:
    """The problem being fixed: only the orchestrator writes the job file, and it stops at submission."""
    while cluster.finish_next_trial() is not None:
        pass

    stale = cluster.on_disk()

    # what was written at submission: no trial durations, and a clock that stopped within moments of the start
    assert stale.average_trial_duration == timedelta(0)
    assert stale.elapsed < timedelta(seconds=1)
    assert not (cluster.workdir / REPORT).exists()


def test_a_finished_jobs_elapsed_is_read_from_its_trials(cluster: SlurmCluster) -> None:
    while cluster.finish_next_trial() is not None:
        pass
    job = cluster.on_disk()

    job.refresh_from_disk(persist=False)

    assert job.is_done
    assert job.elapsed > timedelta(0)
    assert job.average_trial_duration > timedelta(0)
    assert job.end_time == job.start_time + job.elapsed


def test_a_stored_elapsed_is_never_shortened(cluster: SlurmCluster) -> None:
    """A local run tracked its own time, which can be longer than the trials' span (a resumed job)."""
    while cluster.finish_next_trial() is not None:
        pass
    job = cluster.on_disk()
    job.elapsed = timedelta(hours=1)

    job.refresh_from_disk(persist=False)

    assert job.elapsed == timedelta(hours=1)


# --- when the job started ---


def test_a_plain_refresh_leaves_the_start_alone(cluster: SlurmCluster) -> None:
    """Only a caller that asks for it (the watcher) moves the start; a local run and the Dojo monitor never do."""
    while cluster.finish_next_trial() is not None:
        pass
    job = cluster.on_disk()
    job.start_time -= timedelta(hours=1)
    before = job.start_time

    job.refresh_from_disk(persist=False)

    assert job.start_time == before


def test_the_start_moves_to_the_first_trial_that_began(cluster: SlurmCluster) -> None:
    """The job file is made when the wizard starts, which can be long before anything runs."""
    while cluster.finish_next_trial() is not None:
        pass
    job = cluster.on_disk()
    job.start_time -= timedelta(hours=1)

    job.refresh_from_disk(persist=False, start_from_trials=True)

    assert job.start_time == _first_trial_start(job)
    assert job.elapsed < timedelta(minutes=1)
    assert job.end_time == job.start_time + job.elapsed


def test_the_start_waits_until_a_trial_has_begun(cluster: SlurmCluster) -> None:
    job = cluster.on_disk()
    before = job.start_time

    job.refresh_from_disk(persist=False, start_from_trials=True)

    assert job.start_time == before


def test_trials_from_before_the_job_file_was_made_do_not_move_the_start(
    cluster: SlurmCluster,
) -> None:
    """A resumed job keeps the finished trials of its earlier run, which must not stretch this run back."""
    cluster.finish_next_trial()
    job = cluster.on_disk()
    job.start_time = datetime.now(UTC)
    before = job.start_time

    job.refresh_from_disk(persist=False, start_from_trials=True)

    assert job.start_time == before


def test_aligning_the_start_twice_changes_nothing_more(cluster: SlurmCluster) -> None:
    while cluster.finish_next_trial() is not None:
        pass
    job = cluster.on_disk()
    job.start_time -= timedelta(hours=1)
    job.refresh_from_disk(persist=False, start_from_trials=True)
    start, elapsed = job.start_time, job.elapsed

    job.refresh_from_disk(persist=False, start_from_trials=True, force_refetch=True)

    assert job.start_time == start
    assert job.elapsed == elapsed


# --- the watcher ---


def test_the_watcher_keeps_the_status_current_and_stops_when_the_job_is_done(
    cluster: SlurmCluster, monkeypatch: pytest.MonkeyPatch
) -> None:
    _scheduler(monkeypatch, True)
    durations: list[timedelta] = []

    def between_passes(seconds: float) -> None:
        durations.append(cluster.on_disk().average_trial_duration)
        cluster.finish_next_trial()

    console, output = _console()
    outcome = watch_job(
        cluster.workdir, interval=0, console=console, sleep=between_passes
    )

    assert outcome is WatchOutcome.DONE
    # the file on disk moved along with the job, not just in the watcher's memory
    assert durations[0] == timedelta(0)
    assert all(duration > timedelta(0) for duration in durations[1:])
    assert len(durations) == 3
    final = cluster.on_disk()
    assert final.elapsed > timedelta(0)
    assert final.average_trial_duration > timedelta(0)
    assert "3/3 done" in output.getvalue()
    assert "Final report written" in output.getvalue()


def test_the_watcher_leaves_the_file_of_a_job_the_runner_runs_itself_alone(
    cluster: SlurmCluster, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The runner keeps the start time and the earlier runs' time of its own job. A watcher that wrote the file too moved the start forward and made the two overwrite each other."""
    _scheduler(monkeypatch, True)
    job = cluster.on_disk()
    job.execution_mode = ExecutionMode.LOCAL
    job.start_time -= timedelta(hours=1)
    job.earlier_elapsed = timedelta(minutes=20)
    job.dump_to_path(cluster.workdir / JOB_STATUS_FNAME)
    written = (cluster.workdir / JOB_STATUS_FNAME).read_text()

    outcome = watch_job(cluster.workdir, interval=0, sleep=cluster.advance)

    assert outcome is WatchOutcome.DONE
    assert (cluster.workdir / JOB_STATUS_FNAME).read_text() == written


def test_a_resubmitted_slurm_job_counts_the_time_its_trials_really_took(
    cluster: SlurmCluster, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The first run was never watched to its end, so its file still says it ran for no time at all. Its trials say how long it did."""
    while cluster.finish_next_trial() is not None:
        pass
    stale = cluster.on_disk()
    stale.elapsed = timedelta(0)
    stale.dump_to_path(cluster.workdir / JOB_STATUS_FNAME)

    resumed = SlurmCluster(cluster.workdir, monkeypatch, n_trial=5)

    job = resumed.on_disk()
    assert resumed.pending == [3, 4]
    assert job.earlier_elapsed > timedelta(0)
    # the new run starts from nothing, so its rates and estimate are its own
    assert job.elapsed < timedelta(seconds=5)
    assert job.total_elapsed == job.earlier_elapsed + job.elapsed


def test_a_resubmitted_slurm_job_adds_its_time_to_the_earlier_runs(
    cluster: SlurmCluster, monkeypatch: pytest.MonkeyPatch
) -> None:
    _scheduler(monkeypatch, True)
    watch_job(cluster.workdir, interval=0, sleep=cluster.advance)
    first = cluster.on_disk()
    first.refresh_from_disk(persist=False)
    assert first.is_done
    resumed = SlurmCluster(cluster.workdir, monkeypatch, n_trial=5)
    carried = resumed.on_disk().earlier_elapsed

    outcome = watch_job(cluster.workdir, interval=0, sleep=resumed.advance)

    final = resumed.on_disk()
    final.refresh_from_disk(persist=False)
    assert outcome is WatchOutcome.DONE
    assert (final.n_done, final.progress) == (5, 1.0)
    assert final.earlier_elapsed == carried
    assert carried >= first.elapsed
    assert final.total_elapsed == carried + final.elapsed
    # the first run's trials must not stretch the second back to before it began
    assert final.start_time >= resumed.on_disk().start_time


def test_the_watcher_writes_the_runtime_report(
    cluster: SlurmCluster, monkeypatch: pytest.MonkeyPatch
) -> None:
    _scheduler(monkeypatch, True)

    watch_job(cluster.workdir, interval=0, sleep=cluster.advance)

    report = (cluster.workdir / REPORT).read_text(encoding="utf-8")
    assert "| Number of Trials" in report
    assert "Successes" in report
    assert "3 (100.0%)" in report


def test_the_watcher_stops_when_slurm_no_longer_has_the_job(
    cluster: SlurmCluster, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A task that was killed or timed out never reports, so waiting for 100% would wait forever."""
    cluster.finish_next_trial()
    cluster.finish_next_trial()
    asked = _scheduler(monkeypatch, False)
    console, output = _console()

    outcome = watch_job(
        cluster.workdir, interval=0, console=console, sleep=lambda seconds: None
    )

    assert outcome is WatchOutcome.ENDED_INCOMPLETE
    assert asked == ["4242"]
    assert "1 trials never finished" in output.getvalue()
    # what finished is still reported, flagged as incomplete
    report = (cluster.workdir / REPORT).read_text(encoding="utf-8")
    assert "**Job incomplete.**" in report
    assert "2 (100.0%)" in report
    assert "66.7%" in report
    assert cluster.on_disk().elapsed > timedelta(0)


def test_the_watcher_waits_for_results_that_show_up_after_slurm_drops_the_job(
    cluster: SlurmCluster, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A shared filesystem can show a trial's status after the job has already left the queue."""
    cluster.finish_next_trial()
    cluster.finish_next_trial()
    _scheduler(monkeypatch, False)
    waits: list[float] = []

    def arrives_on_the_third_wait(seconds: float) -> None:
        waits.append(seconds)
        if len(waits) == 3:
            cluster.finish_next_trial()

    outcome = watch_job(cluster.workdir, interval=0, sleep=arrives_on_the_third_wait)

    assert outcome is WatchOutcome.DONE
    assert len(waits) == 3


def test_the_wait_for_late_results_is_not_counted_as_the_jobs_time(
    cluster: SlurmCluster, monkeypatch: pytest.MonkeyPatch
) -> None:
    cluster.finish_next_trial()
    _scheduler(monkeypatch, False)
    waited_from: list[datetime] = []

    def note_the_time(seconds: float) -> None:
        waited_from.append(datetime.now(UTC))

    outcome = watch_job(cluster.workdir, interval=0, sleep=note_the_time)

    assert outcome is WatchOutcome.ENDED_INCOMPLETE
    job = cluster.on_disk()
    assert job.start_time + job.elapsed <= waited_from[0]


def test_a_job_that_finished_before_the_watcher_started_needs_no_scheduler(
    cluster: SlurmCluster, monkeypatch: pytest.MonkeyPatch
) -> None:
    while cluster.finish_next_trial() is not None:
        pass
    asked = _scheduler(monkeypatch, True)

    outcome = watch_job(cluster.workdir, interval=0, sleep=lambda seconds: None)

    assert outcome is WatchOutcome.DONE
    assert asked == []
    assert cluster.on_disk().elapsed > timedelta(0)
    assert (cluster.workdir / REPORT).exists()


def test_without_a_saved_job_id_only_the_trials_decide(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A job submitted by hand with `sbatch` has no id on file."""
    monkeypatch.setattr(
        "mujoco_mojo.settings.GLOBAL_SETTINGS_FILE", tmp_path / "no-global.toml"
    )
    manual = SlurmCluster(tmp_path / "work", monkeypatch, job_id=None)
    asked = _scheduler(monkeypatch, False)

    outcome = watch_job(manual.workdir, interval=0, sleep=manual.advance)

    assert outcome is WatchOutcome.DONE
    assert asked == []


def test_the_watcher_saves_the_start_as_when_the_first_trial_began(
    cluster: SlurmCluster, monkeypatch: pytest.MonkeyPatch
) -> None:
    _scheduler(monkeypatch, True)
    # the wizard ran an hour before the first trial did
    job = cluster.on_disk()
    wizard_start = job.start_time - timedelta(hours=1)
    job.start_time = wizard_start
    job.dump_to_path(cluster.workdir / JOB_STATUS_FNAME)

    watch_job(cluster.workdir, interval=0, sleep=cluster.advance)

    saved = cluster.on_disk()
    assert saved.start_time == _first_trial_start(saved)
    assert saved.start_time > wizard_start + timedelta(minutes=59)
    assert saved.elapsed < timedelta(minutes=1)


def test_the_watcher_keeps_the_wizard_start_until_a_trial_begins(
    cluster: SlurmCluster, monkeypatch: pytest.MonkeyPatch
) -> None:
    _scheduler(monkeypatch, True)
    before = cluster.on_disk().start_time

    class Stop(Exception):
        pass

    def stop(seconds: float) -> None:
        raise Stop

    with pytest.raises(Stop):
        watch_job(cluster.workdir, interval=0, sleep=stop)

    assert cluster.on_disk().start_time == before


def test_watching_a_workdir_that_has_no_job_is_a_clear_error(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="job status file"):
        watch_job(tmp_path)


# --- the status file itself ---


def test_status_files_from_before_the_job_id_existed_still_load(
    cluster: SlurmCluster,
) -> None:
    saved = json.loads((cluster.workdir / JOB_STATUS_FNAME).read_text())
    saved.pop("slurm_job_id")

    assert JobStatus.model_validate(saved).slurm_job_id is None


# --- the command ---


def test_watch_workdir_exits_cleanly_once_everything_is_done(
    cluster: SlurmCluster, monkeypatch: pytest.MonkeyPatch, isolated_logging: None
) -> None:
    while cluster.finish_next_trial() is not None:
        pass
    _scheduler(monkeypatch, True)

    result = CliRunner().invoke(
        cli_app, ["run", "watch-workdir", "--workdir", str(cluster.workdir)]
    )

    assert result.exit_code == 0, result.output
    assert "All trials finished" in result.output
    assert cluster.on_disk().elapsed > timedelta(0)


def test_watch_workdir_exits_with_an_error_when_the_job_ended_incomplete(
    cluster: SlurmCluster, monkeypatch: pytest.MonkeyPatch, isolated_logging: None
) -> None:
    cluster.finish_next_trial()
    _scheduler(monkeypatch, False)
    # the command really sleeps
    monkeypatch.setattr(watching_module, "_SETTLE_SECONDS", 0.0)

    result = CliRunner().invoke(
        cli_app, ["run", "watch-workdir", "--workdir", str(cluster.workdir)]
    )

    assert result.exit_code == 1
    assert "never finished" in result.output


def test_watch_workdir_explains_a_workdir_with_no_job(
    tmp_path: Path, isolated_logging: None
) -> None:
    result = CliRunner().invoke(
        cli_app, ["run", "watch-workdir", "--workdir", str(tmp_path)]
    )

    assert result.exit_code == 1
    assert "No job status file found" in result.output
