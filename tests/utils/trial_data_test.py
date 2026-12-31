# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for `TrialData`, which reads what a trial saved in one call."""

import inspect
import json
from pathlib import Path
from typing import Any

import polars as pl
import pyarrow.parquet as pq
import pytest

import mujoco_mojo as mojo
from mujoco_mojo.stochas import DistName, DistributionDict, UniformDistribution
from mujoco_mojo.utils.defaults import (
    NAMED_VALUES_FNAME,
    STOCHAS_DIR_NAME,
    STOCHAS_DISTS_FNAME,
)
from mujoco_mojo.utils.post_processing import (
    input_histograms,
    output_statistics,
    trial_data,
)
from mujoco_mojo.utils.post_processing.trial_data import TrialData
from mujoco_mojo.utils.statusing import (
    JOB_STATUS_FNAME,
    Completion,
    ExecutionMode,
    JobStatus,
    JobType,
    TrialStatus,
)


def write_trial(workdir: Path, number: int, *, telemetry: bool = True) -> Path:
    folder = workdir / "trials" / f"trial_{number}"
    folder.mkdir(parents=True)
    if telemetry:
        table = pl.DataFrame({"time": [0.0, 1.0], "x": [1.0, 2.0]}).to_arrow()
        table = table.replace_schema_metadata(
            {b"column_metadata": json.dumps({"x": {"unit": "meter"}}).encode()}
        )
        pq.write_table(table, folder / "telemetry.parquet")
    return folder


def write_dists(workdir: Path) -> None:
    table = DistributionDict()
    table.update(
        UniformDistribution(
            name=DistName("drift"),
            nominal=0.5,
            low=0.0,
            high=1.0,
            category="uncategorized",
        )
    )
    (workdir / STOCHAS_DIR_NAME).mkdir(parents=True)
    (workdir / STOCHAS_DIR_NAME / STOCHAS_DISTS_FNAME).write_text(
        table.model_dump_json()
    )


class TestRead:
    def test_it_holds_everything_the_trial_saved(self, tmp_path: Path) -> None:
        write_dists(tmp_path)
        folder = write_trial(tmp_path, 0)
        (folder / NAMED_VALUES_FNAME).write_text(
            json.dumps({"drift": {"name": "drift", "stored_value": [0.1]}})
        )
        (folder / "requirements.json").write_text(
            json.dumps([{"name": "settles", "passed": True, "message": "ok"}])
        )
        (folder / "metrics.json").write_text(
            json.dumps([{"name": "peak", "value": 3.5}])
        )
        TrialStatus(trial_num=0, completion=Completion.SUCCESS).dump_to_path(
            folder / "trial_status.json"
        )

        trial = TrialData.read(folder)

        assert trial.trial_num == 0
        assert trial.trial_dir == folder.resolve()
        assert trial.df["x"].to_list() == [1.0, 2.0]
        assert trial.column_metadata["x"].unit == "meter"
        assert list(trial.named_values) == ["drift"]
        assert [r.name for r in trial.requirements] == ["settles"]
        assert [(m.name, m.value) for m in trial.metrics] == [("peak", 3.5)]
        assert trial.status is not None
        assert trial.status.completion == Completion.SUCCESS
        assert list(trial.distributions) == ["drift"]

    def test_it_holds_the_job_it_is_part_of(self, tmp_path: Path) -> None:
        write_status(tmp_path, [0, 1, 2])
        folder = write_trial(tmp_path, 1)

        trial = TrialData.read(folder)

        assert trial.job is not None
        assert trial.job.n_trial == 3
        assert trial.job.seed == 0

    def test_the_trials_of_a_job_share_it(self, tmp_path: Path) -> None:
        write_status(tmp_path, [0, 1])
        folders = [write_trial(tmp_path, n) for n in range(2)]

        jobs = [TrialData.read(folder).job for folder in folders]

        assert jobs[0] is not None
        assert jobs[0] is jobs[1]

    def test_what_a_job_has_none_of_is_empty(self, tmp_path: Path) -> None:
        folder = write_trial(tmp_path, 3)

        trial = TrialData.read(folder)

        assert trial.trial_num == 3
        assert list(trial.named_values) == []
        assert trial.requirements == []
        assert trial.metrics == []
        assert trial.status is None
        assert trial.job is None
        assert list(trial.distributions) == []

    def test_it_is_given_as_text_too(self, tmp_path: Path) -> None:
        assert TrialData.read(str(write_trial(tmp_path, 0))).trial_num == 0

    def test_the_lowest_numbered_trial_is_the_first(self, tmp_path: Path) -> None:
        first = write_trial(tmp_path, 2)
        later = write_trial(tmp_path, 5)

        assert TrialData.read(first).is_first
        assert not TrialData.read(later).is_first

    def test_a_trial_with_no_telemetry_is_named(self, tmp_path: Path) -> None:
        folder = write_trial(tmp_path, 1, telemetry=False)

        with pytest.raises(
            FileNotFoundError, match=r"trial_1 has no telemetry\.parquet"
        ):
            TrialData.read(folder)

    def test_a_folder_that_is_not_a_trial_is_refused(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="not a trial folder"):
            TrialData.read(tmp_path)

    def test_it_is_in_post_processing(self) -> None:
        assert mojo.utils.post_processing.TrialData is TrialData


def write_status(workdir: Path, trial_nums: list[int]) -> None:
    JobStatus(
        job_type=JobType.MONTE_CARLO,
        execution_mode=ExecutionMode.LOCAL,
        workdir=workdir,
        n_proc=1,
        padding_style="03d",
        seed=0,
        generator=("generate", None, None),
        runtime=("runtime", None, None),
        objective=("objective", None, None),
        trial_nums=trial_nums,
    ).dump_to_path(workdir / JOB_STATUS_FNAME)


@pytest.mark.parametrize(
    ("method", "generator"),
    [
        ("input_histogram_records", input_histograms.generate_records),
        ("output_statistics_records", output_statistics.generate_records),
    ],
)
class TestGeneratorMethods:
    def test_they_take_the_options_of_the_generator(
        self, method: str, generator: Any
    ) -> None:
        """Same names, defaults and types as the function they call, bar the trial's folder, so a change to one has to be made to the other."""
        theirs = list(inspect.signature(generator).parameters.values())[1:]
        ours = list(inspect.signature(getattr(TrialData, method)).parameters.values())[
            1:
        ]

        assert [(p.name, p.default, p.kind) for p in ours] == [
            (p.name, p.default, p.kind) for p in theirs
        ]

    def test_they_give_the_generator_the_trials_folder_and_their_options(
        self,
        method: str,
        generator: Any,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        given: list[Any] = []
        module = inspect.getmodule(generator)
        monkeypatch.setattr(
            module,
            "generate_records",
            lambda *args, **kwargs: given.append((args, kwargs)) or ["record"],
        )
        trial = TrialData.read(write_trial(tmp_path, 0))

        records = getattr(trial, method)(inputs="drift", warn=False)

        assert records == ["record"]
        (args, kwargs), *_ = given
        assert args == (trial.trial_dir,)
        assert kwargs["inputs"] == "drift"
        assert kwargs["warn"] is False


class TestWhatTrialsShare:
    def test_the_job_status_is_read_once_for_all_the_trials(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        write_status(tmp_path, [0, 1, 2])
        folders = [write_trial(tmp_path, n) for n in range(3)]
        reads = []
        real = trial_data.read_job_status
        monkeypatch.setattr(
            trial_data,
            "read_job_status",
            lambda *args, **kwargs: reads.append(1) or real(*args, **kwargs),
        )

        firsts = [TrialData.read(folder).is_first for folder in folders]

        assert firsts == [True, False, False]
        assert len(reads) == 1

    def test_a_job_status_that_changed_is_read_again(self, tmp_path: Path) -> None:
        write_status(tmp_path, [0, 1])
        folder = write_trial(tmp_path, 1)
        assert not TrialData.read(folder).is_first

        write_status(tmp_path, [1])

        assert TrialData.read(folder).is_first

    def test_the_distributions_are_parsed_once_for_all_the_trials(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        write_dists(tmp_path)
        folders = [write_trial(tmp_path, n) for n in range(3)]
        parsed = []
        real = DistributionDict.model_validate_json
        monkeypatch.setattr(
            DistributionDict,
            "model_validate_json",
            classmethod(lambda cls, *a, **k: parsed.append(1) or real(*a, **k)),
        )

        for folder in folders:
            assert list(TrialData.read(folder).distributions) == ["drift"]

        assert len(parsed) == 1

    def test_distributions_that_changed_are_read_again(self, tmp_path: Path) -> None:
        write_dists(tmp_path)
        folder = write_trial(tmp_path, 0)
        assert list(TrialData.read(folder).distributions) == ["drift"]

        (tmp_path / STOCHAS_DIR_NAME / STOCHAS_DISTS_FNAME).write_text(
            DistributionDict().model_dump_json()
        )

        assert list(TrialData.read(folder).distributions) == []

    def test_a_trial_may_change_its_distributions(self, tmp_path: Path) -> None:
        write_dists(tmp_path)
        folders = [write_trial(tmp_path, n) for n in range(2)]

        TrialData.read(folders[0]).distributions.clear()

        assert list(TrialData.read(folders[1]).distributions) == ["drift"]
