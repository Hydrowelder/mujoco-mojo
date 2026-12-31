# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for when a trial ran (`TrialStatus.ended`, `run_started`), the job timeline built from them, and the throughput and time remaining that depend on how many trials run at once."""

import json
import re
import threading
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from mujoco_mojo.typing import Direction
from mujoco_mojo.utils.statusing import (
    JOB_STATUS_FNAME,
    REPORT_FOLD_AFTER,
    Completion,
    ExecutionMode,
    JobStatus,
    JobType,
    MetricResult,
    RequirementResult,
    StepStatus,
    TrialStatus,
    average_metrics,
    combine_requirements,
)

T0 = datetime(2026, 1, 1, 12, 0, 0, tzinfo=UTC)


def at(seconds: float) -> datetime:
    return T0 + timedelta(seconds=seconds)


class TestEnded:
    def test_it_is_when_the_latest_finished_step_ended(self) -> None:
        status = TrialStatus(
            trial_num=0,
            pending=StepStatus(started=at(0), elapsed=1.0),
            generating=StepStatus(started=at(1), elapsed=4.0),
            solving=StepStatus(started=at(5), elapsed=10.0),
        )

        assert status.ended == at(15)

    def test_a_step_still_running_does_not_count(self) -> None:
        status = TrialStatus(
            trial_num=0,
            pending=StepStatus(started=at(0), elapsed=1.0),
            generating=StepStatus(started=at(1), elapsed=4.0),
            solving=StepStatus(started=at(5)),
        )

        assert status.ended == at(5)

    def test_a_step_with_a_time_but_no_start_does_not_count(self) -> None:
        status = TrialStatus(
            trial_num=0,
            pending=StepStatus(started=at(0), elapsed=1.0),
            solving=StepStatus(elapsed=99.0),
        )

        assert status.ended == at(1)

    def test_it_is_none_when_no_step_has_finished(self) -> None:
        status = TrialStatus(trial_num=0, generating=StepStatus(started=at(0)))

        assert status.ended is None

    def test_it_is_the_latest_even_when_an_earlier_step_ran_longer(self) -> None:
        status = TrialStatus(
            trial_num=0,
            pending=StepStatus(started=at(0), elapsed=50.0),
            generating=StepStatus(started=at(1), elapsed=1.0),
        )

        assert status.ended == at(50)

    def test_it_is_not_written_to_the_status_file(self) -> None:
        status = TrialStatus(
            trial_num=0, pending=StepStatus(started=at(0), elapsed=1.0)
        )

        assert "ended" not in status.model_dump_json()


class TestRunStarted:
    def test_it_is_the_earlier_of_generating_and_solving(self) -> None:
        status = TrialStatus(
            trial_num=0,
            generating=StepStatus(started=at(7)),
            solving=StepStatus(started=at(3)),
        )

        assert status.run_started == at(3)

    def test_a_trial_that_has_only_been_claimed_has_not_begun(self) -> None:
        status = TrialStatus(trial_num=0, pending=StepStatus(started=at(0)))

        assert status.run_started is None

    def test_it_is_kept_after_the_trial_finishes(self) -> None:
        status = TrialStatus(
            trial_num=0,
            completion=Completion.SUCCESS,
            generating=StepStatus(started=at(1), elapsed=2.0),
            solving=StepStatus(started=at(3), elapsed=5.0),
        )

        assert status.run_started == at(1)

    def test_it_is_not_written_to_the_status_file(self) -> None:
        status = TrialStatus(trial_num=0, generating=StepStatus(started=at(1)))

        assert "run_started" not in status.model_dump_json()


def bare_job(
    workdir: Path,
    n_trial: int,
    *,
    mode: ExecutionMode = ExecutionMode.LOCAL,
    n_proc: int = 1,
    start_time: datetime = T0,
) -> JobStatus:
    """A job that starts at `start_time` (`T0` unless given) with no trial status loaded."""
    return JobStatus(
        job_type=JobType.MONTE_CARLO,
        execution_mode=mode,
        workdir=workdir,
        n_proc=n_proc,
        padding_style="02",
        seed=0,
        start_time=start_time,
        generator=("g", None, None),
        runtime=("r", None, None),
        objective=("o", None, None),
        trial_nums=list(range(n_trial)),
    )


def timeline_job(workdir: Path) -> JobStatus:
    """A job with one trial of each ending, one running and one only claimed, none running a step after its finish."""
    job = bare_job(workdir, 6)
    for trial_num, completion, began, took in (
        (0, Completion.SUCCESS, 0, 10.0),
        (1, Completion.FAILURE, 5, 10.0),
        (2, Completion.ERROR, 10, 10.0),
        (3, Completion.TERMINATED, 15, 5.0),
    ):
        job.update_trial(
            TrialStatus(
                trial_num=trial_num,
                completion=completion,
                solving=StepStatus(started=at(began), elapsed=took),
            ),
            save=False,
        )
    return job


class TestCompletionTimeline:
    def test_the_last_bin_counts_every_finished_trial_by_how_it_ended(
        self, tmp_path: Path
    ) -> None:
        [*_, last] = timeline_job(tmp_path).completion_timeline(5)

        assert (last["n_success"], last["n_failed"], last["n_error"]) == (1, 2, 1)

    def test_a_trial_is_counted_from_when_it_finished(self, tmp_path: Path) -> None:
        """Trial 0 ended at 10 seconds and trial 3 at 20, so the first bin of the 20 second axis, at 0, has neither."""
        bins = timeline_job(tmp_path).completion_timeline(3)

        assert bins[0]["n_success"] + bins[0]["n_failed"] + bins[0]["n_error"] == 0
        assert bins[1]["n_success"] == 1
        assert bins[-1]["n_failed"] == 2

    def test_a_trial_with_no_finished_step_is_left_out(self, tmp_path: Path) -> None:
        job = timeline_job(tmp_path)
        job.update_trial(
            TrialStatus(
                trial_num=4,
                completion=Completion.ERROR,
                generating=StepStatus(started=at(30)),
            ),
            save=False,
        )

        [*_, last] = job.completion_timeline(5)

        assert last["n_error"] == 1

    def test_a_trial_that_has_begun_is_running_and_one_only_claimed_is_pending(
        self, tmp_path: Path
    ) -> None:
        job = timeline_job(tmp_path)
        job.update_trial(
            TrialStatus(trial_num=4, generating=StepStatus(started=at(1))),
            save=False,
        )

        [*_, last] = job.completion_timeline(5)

        assert last["n_running"] == 1
        assert last["n_pending"] == 1

    def test_a_finished_trial_is_running_from_when_it_began_until_it_ended(
        self, tmp_path: Path
    ) -> None:
        """Trials 0 to 3 ran over 0-10, 5-15, 10-20 and 15-20 seconds, so on the 20 second axis the bins at 5, 10, 15 and 20 have 2, 2, 2 and 0 running. Before this they had none: a trial counted as running only while it was still going when the page was drawn."""
        bins = timeline_job(tmp_path).completion_timeline(4)

        assert [b["n_running"] for b in bins] == [2, 2, 2, 0]
        assert [b["n_success"] for b in bins] == [0, 1, 1, 1]

    def test_every_trial_is_in_exactly_one_band_of_every_bin(
        self, tmp_path: Path
    ) -> None:
        job = timeline_job(tmp_path)
        job.update_trial(
            TrialStatus(trial_num=4, generating=StepStatus(started=at(12))),
            save=False,
        )

        for b in job.completion_timeline(7):
            total = (
                b["n_success"]
                + b["n_failed"]
                + b["n_error"]
                + b["n_running"]
                + b["n_pending"]
            )
            assert total == 6

    def test_a_trial_that_errored_before_a_step_ended_is_not_running_afterward(
        self, tmp_path: Path
    ) -> None:
        job = bare_job(tmp_path, 2)
        job.update_trial(
            TrialStatus(
                trial_num=0,
                completion=Completion.ERROR,
                generating=StepStatus(started=at(0), elapsed=4.0),
            ),
            save=False,
        )
        job.update_trial(
            TrialStatus(
                trial_num=1,
                completion=Completion.SUCCESS,
                solving=StepStatus(started=at(0), elapsed=10.0),
            ),
            save=False,
        )

        [first, *_, last] = job.completion_timeline(5)

        assert first["n_running"] == 2
        assert last["n_running"] == 0

    def test_a_job_with_nothing_finished_or_running_has_no_timeline(
        self, tmp_path: Path
    ) -> None:
        job = timeline_job(tmp_path)
        job.clear_cache()
        assert job.completion_timeline() == []


class TestTheElapsedTimeOfAFinishedJob:
    """A finished job that nobody updates (SLURM workers never touch its file) reads its length off the trials: it ran until the last of them ended."""

    def write(self, job: JobStatus, trial_num: int, began: float, took: float) -> None:
        folder = job.trial_num_to_path(trial_num)
        folder.mkdir(parents=True)
        TrialStatus(
            trial_num=trial_num,
            completion=Completion.SUCCESS,
            solving=StepStatus(started=at(began), elapsed=took),
        ).dump_to_path(folder / "trial_status.json")

    def test_it_is_how_long_until_the_last_trial_ended(self, tmp_path: Path) -> None:
        job = bare_job(tmp_path, 3)
        for trial_num, began, took in ((0, 0, 10.0), (1, 5, 30.0), (2, 8, 4.0)):
            self.write(job, trial_num, began, took)

        job.refresh_from_disk(persist=False)

        assert job.is_done
        assert job.elapsed == timedelta(seconds=35)

    def test_two_refreshes_of_one_job_do_not_overlap(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The Dojo refreshes one shared job from two threads: its monitor loop, and its status endpoint, which forces a re-read. A refresh that cleared the cache in the middle of the other's bookkeeping made the finished job look unfinished, which set its elapsed time to the time since it started, and a finished job's elapsed time is never shortened."""
        job = bare_job(tmp_path, 3)
        for trial_num, began, took in ((0, 0, 10.0), (1, 5, 30.0), (2, 8, 4.0)):
            self.write(job, trial_num, began, took)
        job.refresh_from_disk(persist=False)
        finished = job.elapsed

        # the first refresh stops at its first read of a trial's status, with the cache cleared
        scanning, release = threading.Event(), threading.Event()
        real_read = TrialStatus.model_validate_json
        reads = 0

        def read(text: str) -> TrialStatus:
            nonlocal reads
            reads += 1
            if reads == 1:
                scanning.set()
                release.wait(5)
            return real_read(text)

        monkeypatch.setattr(TrialStatus, "model_validate_json", staticmethod(read))
        first = threading.Thread(
            target=lambda: job.refresh_from_disk(force_refetch=True, persist=False)
        )
        second = threading.Thread(target=lambda: job.refresh_from_disk(persist=False))
        first.start()
        assert scanning.wait(5)
        second.start()
        second.join(0.3)
        waited = second.is_alive()
        release.set()
        first.join(5)
        second.join(5)

        assert waited, "the second refresh ran while the first was part way through"
        assert job.is_done
        assert job.elapsed == finished

    def test_a_forced_refresh_keeps_the_old_trials_until_it_is_done(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The Dojo reads a job's trials from other threads while it forces a re-read, which must not show them a partly loaded job."""
        job = bare_job(tmp_path, 3)
        for trial_num, began, took in ((0, 0, 10.0), (1, 5, 30.0), (2, 8, 4.0)):
            self.write(job, trial_num, began, took)
        job.refresh_from_disk(persist=False)

        real_read = TrialStatus.model_validate_json
        done_during_scan: list[int] = []

        def read(text: str) -> TrialStatus:
            done_during_scan.append(job.n_done)
            return real_read(text)

        monkeypatch.setattr(TrialStatus, "model_validate_json", staticmethod(read))
        job.refresh_from_disk(force_refetch=True, persist=False)

        assert done_during_scan == [3, 3, 3]
        assert job.n_done == 3

    def test_a_refresh_that_follows_another_still_works(self, tmp_path: Path) -> None:
        job = bare_job(tmp_path, 2)
        for trial_num, began, took in ((0, 0, 10.0), (1, 5, 30.0)):
            self.write(job, trial_num, began, took)

        job.refresh_from_disk(persist=False)
        job.refresh_from_disk(force_refetch=True, persist=False)

        assert job.is_done
        assert job.elapsed == timedelta(seconds=35)


def done_trial(trial_num: int, began: datetime, took: float) -> TrialStatus:
    """A finished trial that ran for `took` seconds from `began`, split into a one second generating step and the rest solving."""
    return TrialStatus(
        trial_num=trial_num,
        completion=Completion.SUCCESS,
        pending=StepStatus(started=began, elapsed=0.0),
        generating=StepStatus(started=began, elapsed=1.0),
        solving=StepStatus(started=began + timedelta(seconds=1), elapsed=took - 1.0),
    )


def running_trial(trial_num: int, began: datetime) -> TrialStatus:
    return TrialStatus(
        trial_num=trial_num,
        pending=StepStatus(started=began, elapsed=0.0),
        generating=StepStatus(started=began, elapsed=1.0),
        solving=StepStatus(started=began + timedelta(seconds=1)),
    )


def slurm_array_job(workdir: Path, *, n_proc: int) -> JobStatus:
    """A SLURM job observed 150 seconds in, with 20 of its 100 trials running at once for 60 seconds each: two waves have finished and the third is 30 seconds in."""
    now = datetime.now(UTC)
    began = now - timedelta(seconds=150)
    job = bare_job(
        workdir, 100, mode=ExecutionMode.SLURM, n_proc=n_proc, start_time=began
    )
    for trial_num in range(60):
        wave = trial_num // 20
        began_wave = began + timedelta(seconds=60 * wave)
        status = (
            done_trial(trial_num, began_wave, 60.0)
            if wave < 2
            else running_trial(trial_num, began_wave)
        )
        job.update_trial(status, save=False)
    return job


class TestParallelism:
    """How many trials run at once, measured once a trial has run: up to `n_proc` for a local pool, and whatever the scheduler gives a job it runs, whose `n_proc` is just the local default."""

    def test_a_local_job_with_no_trial_run_yet_falls_back_to_n_proc(
        self, tmp_path: Path
    ) -> None:
        assert bare_job(tmp_path, 10, n_proc=4).parallelism == 4.0

    def test_a_local_pool_that_waits_on_the_main_process_is_measured(
        self, tmp_path: Path
    ) -> None:
        """Ten trials of 10 seconds that ran one after another through 6 processes kept one of them busy."""
        now = datetime.now(UTC)
        job = bare_job(tmp_path, 20, n_proc=6, start_time=now - timedelta(seconds=100))
        for trial_num in range(10):
            began = now - timedelta(seconds=100 - 10 * trial_num)
            job.update_trial(done_trial(trial_num, began, 10.0), save=False)

        assert job.parallelism == pytest.approx(1.0, rel=0.01)

    def test_a_local_job_is_never_wider_than_n_proc(self, tmp_path: Path) -> None:
        now = datetime.now(UTC)
        job = bare_job(tmp_path, 8, n_proc=2, start_time=now - timedelta(seconds=60))
        for trial_num in range(4):
            job.update_trial(
                done_trial(trial_num, now - timedelta(seconds=60), 60.0), save=False
            )

        assert job.parallelism == 2.0

    def test_a_slurm_job_with_no_trial_run_yet_falls_back_to_n_proc(
        self, tmp_path: Path
    ) -> None:
        job = bare_job(tmp_path, 10, mode=ExecutionMode.SLURM, n_proc=3)

        assert job.parallelism == 3.0

    def test_a_slurm_job_is_measured_not_taken_from_n_proc(
        self, tmp_path: Path
    ) -> None:
        assert slurm_array_job(tmp_path / "a", n_proc=1).parallelism == pytest.approx(
            20.0, rel=0.01
        )
        assert slurm_array_job(tmp_path / "b", n_proc=8).parallelism == pytest.approx(
            20.0, rel=0.01
        )

    def test_trials_that_ran_one_after_another_are_one_at_a_time(
        self, tmp_path: Path
    ) -> None:
        now = datetime.now(UTC)
        job = bare_job(
            tmp_path,
            9,
            mode=ExecutionMode.SLURM,
            start_time=now - timedelta(seconds=180),
        )
        for trial_num in range(3):
            began = now - timedelta(seconds=180 - 60 * trial_num)
            job.update_trial(done_trial(trial_num, began, 60.0), save=False)

        assert job.parallelism == pytest.approx(1.0, rel=0.01)

    def test_a_trial_from_before_the_job_began_does_not_count(
        self, tmp_path: Path
    ) -> None:
        """A resumed job's earlier trials ran before `start_time`, and counting them would make the job look wider than it was."""
        now = datetime.now(UTC)
        job = bare_job(
            tmp_path,
            9,
            mode=ExecutionMode.SLURM,
            start_time=now - timedelta(seconds=120),
        )
        job.update_trial(
            done_trial(0, now - timedelta(seconds=1000), 500.0), save=False
        )
        job.update_trial(done_trial(1, now - timedelta(seconds=120), 60.0), save=False)

        assert job.parallelism == pytest.approx(0.5, rel=0.01)

    def test_a_finished_job_keeps_its_value_however_long_ago_it_finished(
        self, tmp_path: Path
    ) -> None:
        """Two trials ran together for the job's whole 60 seconds, a year ago: still 2, not a number that shrinks as time since passes."""
        job = bare_job(tmp_path, 2, mode=ExecutionMode.SLURM)
        job.update_trial(done_trial(0, at(0), 60.0), save=False)
        job.update_trial(done_trial(1, at(0), 60.0), save=False)
        job.elapsed = timedelta(seconds=60)

        assert job.is_done
        assert job.parallelism == pytest.approx(2.0)


class TestResumedTime:
    def test_a_resumed_job_takes_over_the_time_of_the_run_it_replaces(
        self, tmp_path: Path
    ) -> None:
        earlier = bare_job(tmp_path, 4)
        earlier.elapsed = timedelta(minutes=30)
        earlier.earlier_elapsed = timedelta(minutes=10)
        earlier.dump_to_path(tmp_path / JOB_STATUS_FNAME)

        job = bare_job(tmp_path, 4)
        job.continue_from_file(tmp_path / JOB_STATUS_FNAME)
        job.elapsed = timedelta(minutes=5)

        assert job.earlier_elapsed == timedelta(minutes=40)
        assert job.total_elapsed == timedelta(minutes=45)
        # the rates and the estimate are of this run alone
        assert job.elapsed == timedelta(minutes=5)

    def test_a_job_does_not_take_over_its_own_time_twice(self, tmp_path: Path) -> None:
        job = bare_job(tmp_path, 4)
        job.elapsed = timedelta(minutes=5)
        job.dump_to_path(tmp_path / JOB_STATUS_FNAME)

        job.continue_from_file(tmp_path / JOB_STATUS_FNAME)

        assert job.earlier_elapsed == timedelta(0)

    def test_there_is_nothing_to_take_over_without_a_readable_file(
        self, tmp_path: Path
    ) -> None:
        job = bare_job(tmp_path, 4)
        job.continue_from_file(tmp_path / JOB_STATUS_FNAME)
        (tmp_path / JOB_STATUS_FNAME).write_text("{ half a file")
        job.continue_from_file(tmp_path / JOB_STATUS_FNAME)

        assert job.total_elapsed == timedelta(0)

    def test_the_monitor_and_the_report_show_the_total(self, tmp_path: Path) -> None:
        job = bare_job(tmp_path, 4)
        job.earlier_elapsed = timedelta(hours=1)
        job.elapsed = timedelta(minutes=2)

        assert job.to_monitor_json()["elapsed"] == "1:02:00"
        assert dict(job._run_time_series())["Total Elapsed"] == "1:02:00"

    def test_a_status_file_from_before_this_still_loads(self, tmp_path: Path) -> None:
        job = bare_job(tmp_path, 4)
        job.dump_to_path(tmp_path / JOB_STATUS_FNAME)
        text = json.loads((tmp_path / JOB_STATUS_FNAME).read_text())
        del text["earlier_elapsed"]

        loaded = JobStatus.model_validate(text)

        assert loaded.earlier_elapsed == timedelta(0)


class TestTheCostOfFollowingAJob:
    def test_the_average_follows_each_update_including_a_trial_updated_twice(
        self, tmp_path: Path
    ) -> None:
        job = bare_job(tmp_path, 4)
        job.update_trial(done_trial(0, at(0), 10.0), save=False)
        job.update_trial(done_trial(1, at(0), 30.0), save=False)
        assert job.average_trial_duration == timedelta(seconds=20)

        # an errored trial has no say, and a trial that ran again counts once, as it last ran
        job.update_trial(
            TrialStatus(trial_num=2, completion=Completion.ERROR), save=False
        )
        job.update_trial(done_trial(1, at(0), 50.0), save=False)

        assert job.average_trial_duration == timedelta(seconds=30)

    def test_the_average_counts_trials_that_were_already_in_the_cache(
        self, tmp_path: Path
    ) -> None:
        """A cache filled by a refresh from disk, not by updates, is what the next update starts from."""
        job = bare_job(tmp_path, 4)
        job._cache[0] = done_trial(0, at(0), 10.0)

        job.update_trial(done_trial(1, at(0), 30.0), save=False)

        assert job.average_trial_duration == timedelta(seconds=20)

    def test_a_report_is_skipped_when_one_was_just_written(
        self, tmp_path: Path
    ) -> None:
        job = bare_job(tmp_path, 4)
        report = tmp_path / "MOJO_RUNTIME_REPORT.md"

        job.generate_report(min_interval=60.0)
        report.unlink()
        job.generate_report(min_interval=60.0)
        assert not report.exists()

        # without an interval it is always written, as the last one of a job is
        job.generate_report()
        assert report.exists()

    def test_a_report_is_written_again_once_the_interval_has_passed(
        self, tmp_path: Path
    ) -> None:
        job = bare_job(tmp_path, 4)
        report = tmp_path / "MOJO_RUNTIME_REPORT.md"

        job.generate_report(min_interval=0.01)
        report.unlink()
        time.sleep(0.05)
        job.generate_report(min_interval=0.01)

        assert report.exists()


class TestThroughputAndTimeRemaining:
    def test_a_slurm_job_reports_the_rate_of_every_task_running(
        self, tmp_path: Path
    ) -> None:
        """20 tasks of 60 seconds each is 20 trials a minute. With `n_proc` of 1 it said 1."""
        job = slurm_array_job(tmp_path, n_proc=1)

        assert job.to_monitor_json()["throughput"] == pytest.approx(20.0, rel=0.01)

    def test_a_slurm_job_estimates_its_remaining_time_from_that_rate(
        self, tmp_path: Path
    ) -> None:
        """60 trials are left (20 running and 40 not started) at 20 a minute, so 3 minutes. With `n_proc` of 1 it said an hour."""
        job = slurm_array_job(tmp_path, n_proc=1)

        remaining = job.time_remaining_average_success

        assert abs(remaining - timedelta(minutes=3)) <= timedelta(seconds=2)

    def test_the_eta_follows_the_same_estimate(self, tmp_path: Path) -> None:
        job = slurm_array_job(tmp_path, n_proc=1)

        eta = job.end_time - datetime.now(UTC)

        assert abs(eta - job.time_remaining_average_success) <= timedelta(seconds=2)

    def test_a_local_job_still_counts_waves_of_n_proc(self, tmp_path: Path) -> None:
        """Two full waves of 4 processes are done, and 10 trials left is 3 waves of 60 seconds."""
        now = datetime.now(UTC)
        job = bare_job(tmp_path, 18, n_proc=4, start_time=now - timedelta(seconds=120))
        for trial_num in range(8):
            began = now - timedelta(seconds=120 - 60 * (trial_num // 4))
            job.update_trial(done_trial(trial_num, began, 60.0), save=False)

        assert job.time_remaining_average_success == timedelta(seconds=180)
        assert job.to_monitor_json()["throughput"] == pytest.approx(4.0, abs=0.1)

    def test_a_local_job_whose_pool_sits_idle_takes_longer_than_its_trials_do(
        self, tmp_path: Path
    ) -> None:
        """6 processes and trials of 10 seconds would finish 10 left in 20 seconds, but they ran one at a time, so it is 100."""
        now = datetime.now(UTC)
        job = bare_job(tmp_path, 20, n_proc=6, start_time=now - timedelta(seconds=100))
        for trial_num in range(10):
            began = now - timedelta(seconds=100 - 10 * trial_num)
            job.update_trial(done_trial(trial_num, began, 10.0), save=False)

        remaining = job.time_remaining_average_success

        # counting in whole waves can add one trial's time
        assert timedelta(seconds=98) <= remaining <= timedelta(seconds=112)

    def test_nothing_is_estimated_before_a_trial_has_finished(
        self, tmp_path: Path
    ) -> None:
        job = bare_job(tmp_path, 10, mode=ExecutionMode.SLURM)

        assert job.time_remaining_average_success == timedelta(0)
        assert job.to_monitor_json()["throughput"] == 0


class TestTheRuntimeReport:
    def test_it_names_the_run_and_summarizes_scores_and_metrics(
        self, tmp_path: Path
    ) -> None:
        job = bare_job(tmp_path, 3).model_copy(
            update={"direction": Direction.MINIMIZE, "slurm_job_id": "1234"}
        )
        for trial_num, value in enumerate((1.0, 2.0, 6.0)):
            trial = done_trial(trial_num, at(0), 10.0)
            trial.score = value
            trial.metrics = [MetricResult(name="peak", value=value, upper=5.0)]
            job.update_trial(trial, save=False)

        job.generate_report()
        report = (tmp_path / "MOJO_RUNTIME_REPORT.md").read_text(encoding="utf-8")
        rows = [
            [cell.strip() for cell in line.split("|")[1:-1]]
            for line in report.splitlines()
            if line.startswith("|")
        ]

        assert ["Run ID", f"`{job.id}`"] in rows
        assert ["Seed", "`0`"] in rows
        assert ["SLURM Job ID", "`1234`"] in rows
        assert ["Best Score", "1 (trial `00`)"] in rows
        assert ["peak", "3", "1", "2", "6", "1"] in rows

    def report_of(self, job: JobStatus) -> str:
        job.generate_report()
        return (job.workdir / "MOJO_RUNTIME_REPORT.md").read_text(encoding="utf-8")

    def test_an_unfinished_job_gets_a_warning_alert_and_no_doubled_rules(
        self, tmp_path: Path
    ) -> None:
        job = bare_job(tmp_path, 3)
        job.update_trial(done_trial(0, at(0), 10.0), save=False)

        report = self.report_of(job)

        assert "\n> [!WARNING]\n> **Job incomplete.**" in report
        assert "```" not in report
        assert not re.search(r"---\s*\n\s*---", report)
        assert report.endswith("\n") and not report.endswith("\n\n")

    def test_the_html_report_is_written_beside_the_markdown_one_when_asked(
        self, tmp_path: Path
    ) -> None:
        job = bare_job(tmp_path, 1)
        job.update_trial(done_trial(0, at(0), 10.0), save=False)

        job.generate_report(html=True)

        page = (tmp_path / "MOJO_RUNTIME_REPORT.html").read_text(encoding="utf-8")
        assert "<h1>Simulation Campaign Report</h1>" in page
        assert ">monte_carlo</td>" in page

    def test_no_html_report_is_written_when_it_is_turned_off(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # whatever the machine's own settings say
        monkeypatch.setenv("MUJOCO_MOJO_GENERAL__HTML_REPORT", "true")
        job = bare_job(tmp_path, 1)

        job.generate_report(html=False)

        assert (tmp_path / "MOJO_RUNTIME_REPORT.md").exists()
        assert not (tmp_path / "MOJO_RUNTIME_REPORT.html").exists()

    @pytest.mark.parametrize(("value", "written"), [("true", True), ("false", False)])
    def test_the_html_report_follows_the_setting_unless_told(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        value: str,
        written: bool,
    ) -> None:
        monkeypatch.setenv("MUJOCO_MOJO_GENERAL__HTML_REPORT", value)
        job = bare_job(tmp_path, 1)

        job.generate_report()

        assert (tmp_path / "MOJO_RUNTIME_REPORT.html").exists() is written

    def test_a_few_failed_trials_are_named_on_one_line(self, tmp_path: Path) -> None:
        job = bare_job(tmp_path, 3)
        for trial_num in range(3):
            trial = done_trial(trial_num, at(0), 10.0)
            trial.completion = Completion.FAILURE if trial_num < 2 else Completion.ERROR
            job.update_trial(trial, save=False)

        report = self.report_of(job)

        assert "## ❌ Failed Trials\n\n**2** trials\n\n`00`, `01`" in report
        assert "## ⚠️ Errored Trials\n\n**1** trial\n\n`02`" in report
        assert "<details>" not in report

    def test_a_long_list_of_failed_trials_is_folded_away(self, tmp_path: Path) -> None:
        n_trial = REPORT_FOLD_AFTER + 1
        job = bare_job(tmp_path, n_trial)
        for trial_num in range(n_trial):
            trial = done_trial(trial_num, at(0), 10.0)
            trial.completion = Completion.FAILURE
            job.update_trial(trial, save=False)

        report = self.report_of(job)

        assert f"**{n_trial}** trials\n\n<details>" in report
        assert "`00`, `01`, `02`" in report
        # the list is one paragraph, not a line for each trial
        assert "\n- `00`" not in report and "\n* `00`" not in report


class TestGenerations:
    def trials(self, job: JobStatus, generations: list[int | None]) -> None:
        for trial_num, generation in enumerate(generations):
            trial = done_trial(trial_num, at(0), 10.0)
            trial.generation = generation
            job.update_trial(trial, save=False)

    def test_the_size_is_the_usual_count_of_the_generations_that_have_ended(
        self, tmp_path: Path
    ) -> None:
        job = bare_job(tmp_path, 12)

        # the nominal trial has no generation, and the last generation is still being filled
        self.trials(job, [None, 0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3])

        assert job.generation_size == 3

    def test_the_size_is_the_one_the_optimization_set(self, tmp_path: Path) -> None:
        job = bare_job(tmp_path, 4)
        job.population_size = 48
        self.trials(job, [None, 0, 0, 1])

        assert job.generation_size == 48

    def test_the_size_is_unknown_until_a_generation_has_ended(
        self, tmp_path: Path
    ) -> None:
        job = bare_job(tmp_path, 4)
        self.trials(job, [None, 0, 0, 0])

        assert job.generation_size is None

    def test_a_sampler_without_generations_has_no_size(self, tmp_path: Path) -> None:
        job = bare_job(tmp_path, 4)
        self.trials(job, [None, None, None, None])

        assert job.generation_size is None

    def test_the_generation_is_kept_on_the_trial_and_saved(
        self, tmp_path: Path
    ) -> None:
        job = bare_job(tmp_path, 2)
        self.trials(job, [None, None])
        (tmp_path / "trials" / "trial_01").mkdir(parents=True)

        job.record_generation(1, 4)
        job.record_generation(9, 4)

        saved = TrialStatus.model_validate_json(
            (tmp_path / "trials" / "trial_01" / "trial_status.json").read_text()
        )
        kept = job.get_trial_status(1)
        assert kept is not None
        assert (saved.generation, kept.generation) == (4, 4)


class TestAveragingEvaluations:
    @staticmethod
    def evaluations(*values: float | None) -> list[list[MetricResult]]:
        return [
            [MetricResult(name="speed", value=v, upper=2.0, verdict=v is None)]
            for v in values
        ]

    def test_a_metric_is_the_mean_of_its_evaluations_and_is_judged_on_it(self) -> None:
        [speed] = average_metrics(self.evaluations(1.0, 2.0, 6.0))

        assert speed.value == pytest.approx(3.0)
        assert speed.message == "mean of 3 evaluations"
        assert speed.passed is False

    def test_an_evaluation_with_no_number_is_left_out_of_the_mean(self) -> None:
        [speed] = average_metrics(self.evaluations(1.0, None, 2.0))

        assert speed.value == pytest.approx(1.5)
        assert speed.message == "mean of 2 of 3 evaluations"

    def test_a_metric_no_evaluation_gave_a_number_for_has_none(self) -> None:
        [speed] = average_metrics(self.evaluations(None, None))

        assert speed.value is None

    def test_one_evaluation_is_left_as_it_was(self) -> None:
        evaluations = self.evaluations(5.0)

        assert average_metrics(evaluations) == evaluations[0]

    def test_a_requirement_passes_only_when_it_did_in_every_evaluation(self) -> None:
        evaluations = [
            [
                RequirementResult(
                    name="steady", passed=passed, message="", decided_at=at_
                )
            ]
            for passed, at_ in ((True, 1.0), (False, 2.0), (True, 3.0))
        ]

        [steady] = combine_requirements(evaluations, [])

        assert steady.passed is False
        assert steady.message == "passed in 2 of 3 evaluations"
        assert steady.decided_at == pytest.approx(2.0)

    def test_a_metrics_limits_are_judged_on_its_mean_and_not_each_evaluation(
        self,
    ) -> None:
        metrics = average_metrics(self.evaluations(1.0, 2.0, 2.0))
        evaluations = [
            [RequirementResult(name="speed", passed=passed, message="")]
            for passed in (True, True, False)
        ]

        [speed] = combine_requirements(evaluations, metrics)

        assert speed.passed is True
