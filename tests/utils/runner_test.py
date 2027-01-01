# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for what MojoRunner and its trials write to a workdir."""

import json
import os
import shutil
import sqlite3
import time
from collections.abc import Generator
from contextlib import closing, contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any
from unittest import mock

import numpy as np
import pytest

import mujoco_mojo as mojo
import mujoco_mojo.runtime as rt
from mujoco_mojo.stochas import NamedValue, NamedValueDict, ValueName
from mujoco_mojo.typing import Direction, Sampler
from mujoco_mojo.utils.defaults import NAMED_VALUES_FNAME, STUDY_DB_FNAME
from mujoco_mojo.utils.runner import (
    STORAGE_BUSY_TIMEOUT,
    MojoRunner,
    MonteCarloConfig,
    OptimizerConfig,
    Trial,
    open_study_storage,
)
from mujoco_mojo.utils.statusing import (
    JOB_STATUS_FNAME,
    TRIAL_STATUS_FNAME,
    Completion,
    JobStatus,
    TrialStatus,
)

if TYPE_CHECKING:
    import optuna


def _dist_generator(
    mojo_model: mojo.MojoModel, *args: Any, **kwargs: Any
) -> mojo.MojoModel:
    """Generator that registers two distributions across two categories."""
    mojo_model.sample_dist(
        mojo.NormalDistribution(
            name=mojo.DistName("link_mass"),
            mu=1.5,
            sigma=0.1,
            category="link_props",
        )
    )
    mojo_model.sample_dist(
        mojo.UniformDistribution(
            name=mojo.DistName("friction"),
            low=0.2,
            high=0.4,
            category="contact",
        )
    )
    return mojo_model


def _failing_generator(
    mojo_model: mojo.MojoModel, *args: Any, **kwargs: Any
) -> mojo.MojoModel:
    raise RuntimeError("intentional failure")


def test_run_monte_carlo_writes_stochas_tables(tmp_path: Path) -> None:
    """Distribution tables land at workdir/stochas after a successful run."""
    runner = MojoRunner(
        generator=_dist_generator,
        workdir=tmp_path,
        config=MonteCarloConfig(n_trial=1, n_proc=1),
    )
    runner.run()

    assert (tmp_path / "stochas" / "link_props" / "normal.csv").exists()
    assert (tmp_path / "stochas" / "contact" / "uniform.csv").exists()


def test_stochas_dir_absent_when_all_trials_fail(tmp_path: Path) -> None:
    """No stochas directory is created when every trial fails."""
    runner = MojoRunner(
        generator=_failing_generator,
        workdir=tmp_path,
        config=MonteCarloConfig(n_trial=2, n_proc=1),
    )
    runner.run()

    assert not (tmp_path / "stochas").exists()


def _world_generator(
    mojo_model: mojo.MojoModel, *args: Any, **kwargs: Any
) -> mojo.MojoModel:
    mojo_model.mjcf.worldbody = mojo.WorldBody()
    return mojo_model


def _ending_runtime(
    mojo_model: mojo.MojoModel,
    runtime_manager: rt.RuntimeManager,
    state: mojo.MjState,
    ending: str,
) -> mojo.MojoModel:
    """Adds a named value, then ends the run as `ending` says."""
    mojo_model.named.update(NamedValue(name=ValueName("added"), stored_value=1.5))
    runtime_manager.add_metric(lambda m, s, df: 4.0, name="four", upper=5.0)
    if ending in ("satisfied", "terminated"):
        runtime_manager.add_requirement(
            lambda m, s, df: (ending == "satisfied", ending),
            name="stop",
            every=1,
            terminate_on_pass=True,
            terminate_on_fail=True,
        )
    with runtime_manager as rm:
        rm.step(state)
        if ending == "error":
            raise RuntimeError("intentional failure")
    return mojo_model


@pytest.mark.parametrize(
    ("ending", "completion", "metrics"),
    [
        ("finished", Completion.SUCCESS, [4.0]),
        ("satisfied", Completion.SUCCESS, [4.0]),
        ("terminated", Completion.TERMINATED, [4.0]),
        ("error", Completion.ERROR, []),
    ],
)
def test_what_a_runtime_adds_is_kept_however_the_run_ends(
    tmp_path: Path, ending: str, completion: Completion, metrics: list[float]
) -> None:
    trial = Trial(
        trial_num=0,
        base_dir=tmp_path,
        xml_name="model.xml",
        model_config_name="config.json",
        padding_style="01d",
    )

    _, status, _ = trial.run(
        generator=_world_generator,
        runtime=_ending_runtime,
        seed=0,
        overrides=NamedValueDict[Any](),
        args=[],
        kwargs={"ending": ending},
    )

    assert status.completion == completion
    assert [m.value for m in status.metrics] == metrics
    saved = json.loads((trial.trial_dir / NAMED_VALUES_FNAME).read_text())
    assert saved["added"]["stored_value"] == 1.5
    assert "added" in (trial.trial_dir / "config.json").read_text()


def test_a_trial_is_not_held_to_real_time(tmp_path: Path) -> None:
    speeds: list[float] = []

    def runtime(
        mojo_model: mojo.MojoModel,
        runtime_manager: rt.RuntimeManager,
        state: mojo.MjState,
        *args: Any,
        **kwargs: Any,
    ) -> mojo.MojoModel:
        speeds.append(runtime_manager.playback_speed)
        return mojo_model

    trial = Trial(
        trial_num=0,
        base_dir=tmp_path,
        xml_name="model.xml",
        model_config_name="config.json",
        padding_style="01d",
    )
    trial.run(
        generator=_world_generator,
        runtime=runtime,
        seed=0,
        overrides=NamedValueDict[Any](),
        args=[],
        kwargs={},
    )

    assert speeds == [0]


def _world_dist_generator(
    mojo_model: mojo.MojoModel, *args: Any, **kwargs: Any
) -> mojo.MojoModel:
    return _dist_generator(_world_generator(mojo_model))


@pytest.mark.parametrize("ending", ["satisfied", "terminated", "error"])
def test_distribution_tables_are_written_when_every_trial_ends_early(
    tmp_path: Path, ending: str
) -> None:
    runner = MojoRunner(
        generator=_world_dist_generator,
        runtime=_ending_runtime,
        workdir=tmp_path,
        kwargs={"ending": ending},
        config=MonteCarloConfig(n_trial=2, n_proc=1),
    )
    runner.run()

    assert (tmp_path / "stochas" / "link_props" / "normal.csv").exists()
    assert (tmp_path / "stochas" / "contact" / "uniform.csv").exists()


def _late_draw_runtime(
    mojo_model: mojo.MojoModel,
    runtime_manager: rt.RuntimeManager,
    state: mojo.MjState,
) -> mojo.MojoModel:
    """Draws a second input in every trial but the first, as a run that ends early never reaches a later draw."""
    if mojo_model.trial_num != 0:
        mojo_model.sample_dist(
            mojo.UniformDistribution(
                name=mojo.DistName("late"), low=0.0, high=1.0, category="late"
            )
        )
    return mojo_model


def test_a_distribution_only_a_later_trial_draws_is_added_to_the_tables(
    tmp_path: Path,
) -> None:
    runner = MojoRunner(
        generator=_world_dist_generator,
        runtime=_late_draw_runtime,
        workdir=tmp_path,
        config=MonteCarloConfig(n_trial=3, n_proc=1),
    )
    runner.run()

    saved = json.loads((tmp_path / "stochas" / "dists.json").read_text())
    assert sorted(saved) == ["friction", "late", "link_mass"]
    assert (tmp_path / "stochas" / "late" / "uniform.csv").exists()
    assert (tmp_path / "stochas" / "contact" / "uniform.csv").exists()


def _design_generator(
    mojo_model: mojo.MojoModel, *args: Any, **kwargs: Any
) -> mojo.MojoModel:
    mojo_model.sample_design(
        mojo.DesignFloat(
            name=mojo.ValueName("gain"), stored_value=1.0, low=0.0, high=2.0
        )
    )
    return _world_generator(mojo_model)


@pytest.mark.parametrize(("ending", "scored"), [("satisfied", 3), ("terminated", 0)])
def test_optimization_scores_a_trial_that_succeeded_early_but_not_a_terminated_one(
    tmp_path: Path, ending: str, scored: int
) -> None:
    pytest.importorskip("optuna")
    scores: list[float] = []

    def objective(
        mojo_model: mojo.MojoModel, telemetry: Path, state: mojo.MjState, ending: str
    ) -> float:
        assert telemetry.exists()
        scores.append(np.asarray(mojo_model.named.get_value("gain")).item())
        return scores[-1]

    # the nominal trial ends early too, which used to abort the whole optimization
    runner = MojoRunner(
        generator=_design_generator,
        runtime=_ending_runtime,
        objective=objective,
        workdir=tmp_path,
        kwargs={"ending": ending},
        config=OptimizerConfig(
            n_trial=3, n_proc=1, direction=Direction.MINIMIZE, sampler=Sampler.RANDOM
        ),
    )
    runner.run()

    assert len(scores) == scored
    assert (tmp_path / "best_params.json").exists()


def _categorized_design_generator(
    mojo_model: mojo.MojoModel, *args: Any, **kwargs: Any
) -> mojo.MojoModel:
    mojo_model.sample_design(
        mojo.DesignFloat(
            name=mojo.ValueName("gain"),
            stored_value=1.0,
            low=0.0,
            high=2.0,
            category="tuning",
            display_name="Gain",
            comment="How hard the controller pushes.",
        )
    )
    return _world_generator(mojo_model)


def test_an_optimized_value_is_saved_with_the_details_of_its_design_value(
    tmp_path: Path,
) -> None:
    """The optimizer's override is what the trial saves, and it used to come without a category."""
    pytest.importorskip("optuna")

    def objective(
        mojo_model: mojo.MojoModel, telemetry: Path, state: mojo.MjState, ending: str
    ) -> float:
        return float(np.asarray(mojo_model.named.get_value("gain")).item())

    MojoRunner(
        generator=_categorized_design_generator,
        runtime=_ending_runtime,
        objective=objective,
        workdir=tmp_path,
        kwargs={"ending": "finished"},
        config=OptimizerConfig(
            n_trial=2, n_proc=1, direction=Direction.MINIMIZE, sampler=Sampler.RANDOM
        ),
    ).run()

    first = sorted((tmp_path / "trials").iterdir())[0]
    saved = json.loads((first / NAMED_VALUES_FNAME).read_text())["gain"]
    assert saved["category"] == "tuning"
    assert saved["display_name"] == "Gain"
    assert saved["comment"] == "How hard the controller pushes."


def test_an_optimization_is_post_processed_from_the_study_it_saved(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    pytest.importorskip("optuna")
    trendify = pytest.importorskip("trendify")
    from mujoco_mojo.templates import post_process

    scores: list[float] = []

    def objective(
        mojo_model: mojo.MojoModel, telemetry: Path, state: mojo.MjState, ending: str
    ) -> float:
        scores.append(np.asarray(mojo_model.named.get_value("gain")).item())
        return scores[-1]

    MojoRunner(
        generator=_design_generator,
        runtime=_ending_runtime,
        objective=objective,
        workdir=tmp_path,
        kwargs={"ending": "finished"},
        config=OptimizerConfig(
            n_trial=3,
            n_proc=1,
            direction=Direction.MINIMIZE,
            sampler=Sampler.RANDOM,
            storage=f"sqlite:///{tmp_path / STUDY_DB_FNAME}",
            resume=False,
        ),
    ).run()

    first = sorted((tmp_path / "trials").iterdir())[0]
    records = post_process.generate_records(first)

    (scatter,) = [r for r in records if isinstance(r, trendify.Scatter2D)]
    assert list(scatter.x) == [0, 1, 2]
    assert list(scatter.y) == pytest.approx(scores)
    assert "No input distributions" not in caplog.text


def _slow_runtime(
    mojo_model: mojo.MojoModel,
    runtime_manager: rt.RuntimeManager,
    state: mojo.MjState,
    *args: Any,
    **kwargs: Any,
) -> mojo.MojoModel:
    time.sleep(0.05)
    return mojo_model


def test_an_optimization_trial_records_the_time_of_every_evaluation(
    tmp_path: Path,
) -> None:
    pytest.importorskip("optuna")
    MojoRunner(
        generator=_design_generator,
        runtime=_slow_runtime,
        objective=lambda mojo_model, telemetry, state: 0.0,
        workdir=tmp_path,
        config=OptimizerConfig(
            n_trial=2,
            n_proc=1,
            direction=Direction.MINIMIZE,
            sampler=Sampler.RANDOM,
            evals_per_trial=3,
        ),
    ).run()

    for trial in (tmp_path / "trials").iterdir():
        status = TrialStatus.model_validate_json(
            (trial / TRIAL_STATUS_FNAME).read_text()
        )
        assert status.solving.elapsed is not None
        assert status.solving.elapsed >= 3 * 0.05


def test_only_the_samplers_that_work_in_generations_are_generational() -> None:
    assert {s for s in Sampler if s.is_generational} == {
        Sampler.CMAES,
        Sampler.NSGAII,
        Sampler.NSGAIII,
    }


@pytest.mark.parametrize(
    ("sampler", "generations"),
    [(Sampler.CMAES, True), (Sampler.NSGAII, True), (Sampler.RANDOM, False)],
)
def test_an_optimization_records_the_generation_of_each_trial(
    tmp_path: Path, sampler: Sampler, generations: bool
) -> None:
    pytest.importorskip("optuna")
    size = 4 if sampler.is_generational else None
    MojoRunner(
        generator=_design_generator,
        runtime=_ending_runtime,
        objective=lambda mojo_model, telemetry, state, ending: 0.0,
        workdir=tmp_path,
        kwargs={"ending": "satisfied"},
        config=OptimizerConfig(
            n_trial=10,
            n_proc=1,
            direction=Direction.MINIMIZE,
            sampler=sampler,
            population_size=size,
        ),
    ).run()

    job = JobStatus.model_validate_json((tmp_path / JOB_STATUS_FNAME).read_text())
    found = [
        TrialStatus.model_validate_json(
            (job.trial_num_to_path(n) / TRIAL_STATUS_FNAME).read_text()
        ).generation
        for n in range(10)
    ]
    assert (job.sampler, job.population_size) == (sampler.value, size)
    # the first trial is the nominal values, which no generation proposed
    assert found[0] is None
    assert (found[1:] == [0, 0, 0, 0, 1, 1, 1, 1, 2]) is generations
    if not generations:
        assert set(found) == {None}


def _process_objective(
    mojo_model: mojo.MojoModel, telemetry: Path, state: mojo.MjState
) -> float:
    return float(os.getpid())


def test_optimization_candidates_are_scored_in_worker_processes(
    tmp_path: Path,
) -> None:
    optuna = pytest.importorskip("optuna")
    MojoRunner(
        generator=_design_generator,
        runtime=_slow_runtime,
        objective=_process_objective,
        workdir=tmp_path,
        config=OptimizerConfig(
            n_trial=4,
            n_proc=2,
            direction=Direction.MINIMIZE,
            sampler=Sampler.RANDOM,
            evals_per_trial=2,
        ),
    ).run()

    storage = optuna.storages.RDBStorage(f"sqlite:///{tmp_path / STUDY_DB_FNAME}")
    study = optuna.load_study(study_name="mojo-study", storage=storage)
    scored_by = {trial.value for trial in study.trials}
    count = len(study.trials)
    storage.engine.dispose()
    assert count == 4
    assert os.getpid() not in scored_by
    assert len(scored_by) <= 2
    for trial in (tmp_path / "trials").iterdir():
        status = TrialStatus.model_validate_json(
            (trial / TRIAL_STATUS_FNAME).read_text()
        )
        assert status.solving.elapsed is not None
        assert status.solving.elapsed >= 2 * 0.05


@pytest.mark.parametrize(
    ("storage", "saved"), [({}, True), ({"storage": False}, False)]
)
def test_an_optimization_saves_its_study_unless_told_not_to(
    tmp_path: Path, storage: dict[str, bool], saved: bool
) -> None:
    pytest.importorskip("optuna")
    MojoRunner(
        generator=_design_generator,
        runtime=_slow_runtime,
        objective=lambda mojo_model, telemetry, state: 0.0,
        workdir=tmp_path,
        config=OptimizerConfig.model_validate({"n_trial": 2, **storage}),
    ).run()

    assert (tmp_path / STUDY_DB_FNAME).exists() is saved


def test_a_study_database_lets_readers_and_the_writer_work_together(
    tmp_path: Path,
) -> None:
    pytest.importorskip("optuna")
    path = tmp_path / STUDY_DB_FNAME
    storage = open_study_storage(f"sqlite:///{path}")
    try:
        # the mode is kept in the file, so a connection made afterwards has it
        with closing(sqlite3.connect(path)) as other:
            assert other.execute("PRAGMA journal_mode").fetchone() == ("wal",)
        with closing(storage.engine.raw_connection()) as connection:
            assert connection.execute("PRAGMA busy_timeout").fetchone() == (
                STORAGE_BUSY_TIMEOUT * 1000,
            )
    finally:
        storage.engine.dispose()


@pytest.mark.parametrize("sampler", [Sampler.TPE, Sampler.RANDOM])
def test_a_population_needs_a_sampler_that_works_in_generations(
    sampler: Sampler,
) -> None:
    with pytest.raises(ValueError, match="population_size"):
        OptimizerConfig(sampler=sampler, population_size=8)


@pytest.mark.parametrize(
    ("sampler", "cls", "keyword", "size", "expected"),
    [
        (Sampler.CMAES, "CmaEsSampler", "popsize", 8, 8),
        (Sampler.CMAES, "CmaEsSampler", "popsize", None, None),
        (Sampler.NSGAII, "NSGAIISampler", "population_size", 8, 8),
        (Sampler.NSGAII, "NSGAIISampler", "population_size", None, 50),
        (Sampler.NSGAIII, "NSGAIIISampler", "population_size", 8, 8),
    ],
)
def test_the_population_size_reaches_the_sampler(
    sampler: Sampler, cls: str, keyword: str, size: int | None, expected: int | None
) -> None:
    optuna = pytest.importorskip("optuna")
    config = OptimizerConfig(sampler=sampler, population_size=size)

    with mock.patch.object(optuna.samplers, cls) as made:
        config._get_sampler(seed=0)

    assert made.call_args.kwargs[keyword] == expected


def _optimize(workdir: Path, n_trial: int, *, resume: bool) -> MojoRunner:
    runner = MojoRunner(
        generator=_design_generator,
        runtime=_slow_runtime,
        objective=lambda mojo_model, telemetry, state: 0.0,
        workdir=workdir,
        config=OptimizerConfig(n_trial=n_trial, n_proc=1, resume=resume),
    )
    runner.run(clean_workdir=not resume, cleanup_delay=0)
    return runner


def _job_on_disk(workdir: Path) -> JobStatus:
    job = JobStatus.model_validate_json((workdir / JOB_STATUS_FNAME).read_text())
    job.refresh_from_disk(persist=False)
    return job


@contextmanager
def _study_in(workdir: Path) -> Generator["optuna.Study"]:
    """The saved study of a job, with its database closed afterwards."""
    import optuna

    storage = optuna.storages.RDBStorage(f"sqlite:///{workdir / STUDY_DB_FNAME}")
    try:
        yield optuna.load_study(
            study_name=OptimizerConfig(n_trial=1).study_name, storage=storage
        )
    finally:
        storage.engine.dispose()


def test_an_optimization_records_each_trials_score_and_its_direction(
    tmp_path: Path,
) -> None:
    pytest.importorskip("optuna")
    runner = MojoRunner(
        generator=_design_generator,
        runtime=_slow_runtime,
        objective=lambda mojo_model, telemetry, state: 2.5,
        workdir=tmp_path,
        config=OptimizerConfig(
            n_trial=3,
            n_proc=1,
            evals_per_trial=2,
            direction=Direction.MAXIMIZE,
            resume=False,
        ),
    )
    runner.run(clean_workdir=True, cleanup_delay=0)

    job = _job_on_disk(tmp_path)
    assert job.direction == Direction.MAXIMIZE
    for trial_num in range(3):
        status = job.get_trial_status(trial_num)
        assert status is not None
        assert status.score == pytest.approx(2.5)


def test_a_trial_with_no_run_worth_scoring_has_no_score(tmp_path: Path) -> None:
    pytest.importorskip("optuna")
    runner = MojoRunner(
        generator=_design_generator,
        runtime=_ending_runtime,
        objective=lambda mojo_model, telemetry, state, ending: 1.0,
        workdir=tmp_path,
        kwargs={"ending": "terminated"},
        config=OptimizerConfig(
            n_trial=2, n_proc=1, prune_failed_trials=True, resume=False
        ),
    )
    runner.run(clean_workdir=True, cleanup_delay=0)

    for status in _job_on_disk(tmp_path)._cache.values():
        assert status.score is None


def test_a_resumed_optimization_runs_what_is_left_of_n_trial(tmp_path: Path) -> None:
    pytest.importorskip("optuna")
    _optimize(tmp_path, 4, resume=False)

    _optimize(tmp_path, 7, resume=True)

    job = _job_on_disk(tmp_path)
    assert (job.n_trial, job.n_done, job.progress) == (7, 7, 1.0)
    with _study_in(tmp_path) as study:
        assert sorted(t.number for t in study.trials) == list(range(7))


def test_a_resumed_optimization_that_has_all_its_trials_runs_none(
    tmp_path: Path,
) -> None:
    _optimize(tmp_path, 3, resume=False)
    first_trial = (tmp_path / "trials" / "trial_0" / TRIAL_STATUS_FNAME).read_text()

    _optimize(tmp_path, 3, resume=True)

    assert _job_on_disk(tmp_path).progress == 1.0
    # the discovery pass runs in the nominal trial's folder, which is the job's own trial 0 here
    assert (
        tmp_path / "trials" / "trial_0" / TRIAL_STATUS_FNAME
    ).read_text() == first_trial


def test_a_trial_a_stopped_run_left_running_is_closed_when_the_job_resumes(
    tmp_path: Path,
) -> None:
    pytest.importorskip("optuna")
    _optimize(tmp_path, 3, resume=False)
    with _study_in(tmp_path) as study:
        # a trial that was started when the run was stopped
        study.ask()
        assert study.get_trials(deepcopy=False)[-1].state.name == "RUNNING"

    _optimize(tmp_path, 6, resume=True)

    job = _job_on_disk(tmp_path)
    assert (job.n_trial, job.n_done, job.n_error) == (6, 6, 1)
    interrupted = job.get_trial_status(3)
    assert interrupted is not None
    assert interrupted.completion == Completion.ERROR
    with _study_in(tmp_path) as study:
        assert {t.state.name for t in study.trials} == {"COMPLETE", "FAIL"}
        assert len(study.trials) == 6


def test_a_resumed_job_keeps_the_time_the_earlier_run_took(tmp_path: Path) -> None:
    pytest.importorskip("optuna")
    _optimize(tmp_path, 3, resume=False)
    first = JobStatus.model_validate_json((tmp_path / JOB_STATUS_FNAME).read_text())

    _optimize(tmp_path, 3, resume=True)

    second = JobStatus.model_validate_json((tmp_path / JOB_STATUS_FNAME).read_text())
    assert second.id != first.id
    assert second.earlier_elapsed == first.total_elapsed
    assert second.total_elapsed >= first.total_elapsed


def test_optimization_stops_when_the_nominal_trial_raises(tmp_path: Path) -> None:
    pytest.importorskip("optuna")
    runner = MojoRunner(
        generator=_design_generator,
        runtime=_ending_runtime,
        objective=lambda mojo_model, telemetry, state, ending: 0.0,
        workdir=tmp_path,
        kwargs={"ending": "error"},
        config=OptimizerConfig(n_trial=2, n_proc=1, direction=Direction.MINIMIZE),
    )

    with pytest.raises(ValueError, match="nominal trial raised"):
        runner.run()


def test_force_remove_dir_skips_locked_dojo_script(tmp_path: Path) -> None:
    """A `dojo.sh` still locked by a running dojo session is left in place rather than aborting the whole cleanup."""
    (tmp_path / "dojo.sh").write_text("exec mujoco-mojo dojo .")
    (tmp_path / "other.txt").write_text("x")
    trial_dir = tmp_path / "trials" / "trial_000"
    trial_dir.mkdir(parents=True)
    (trial_dir / "result.json").write_text("{}")

    real_unlink = os.unlink

    def fake_unlink(path: str, *args: Any, **kwargs: Any) -> None:
        if Path(path).name == "dojo.sh":
            raise PermissionError(13, "file is in use by another process")
        return real_unlink(path, *args, **kwargs)

    with mock.patch("os.unlink", side_effect=fake_unlink):
        MojoRunner.force_remove_dir(countdown_from=-1, path=tmp_path)

    assert (tmp_path / "dojo.sh").exists()
    assert not (tmp_path / "other.txt").exists()
    assert not trial_dir.exists()


def test_a_trial_evaluated_several_times_keeps_the_mean_of_their_metrics(
    tmp_path: Path,
) -> None:
    pytest.importorskip("optuna")
    speeds = [1.0, 2.0, 6.0]
    steady = [True, False, True]
    # the optimizer runs the nominal design once first to find the design space, and throws it away
    evaluated = iter(range(-1, 3))

    def runtime(
        mojo_model: mojo.MojoModel,
        runtime_manager: rt.RuntimeManager,
        state: mojo.MjState,
    ) -> mojo.MojoModel:
        evaluation = next(evaluated)
        runtime_manager.add_metric(
            lambda m, s, df: speeds[evaluation], name="speed", upper=4.0
        )
        runtime_manager.add_requirement(
            lambda m, s, df: (steady[evaluation], "steady"), name="steady"
        )
        with runtime_manager as rm:
            rm.step(state)
        return mojo_model

    MojoRunner(
        generator=_design_generator,
        runtime=runtime,
        objective=lambda mojo_model, telemetry, state: 0.0,
        workdir=tmp_path,
        config=OptimizerConfig(
            n_trial=1,
            n_proc=1,
            direction=Direction.MINIMIZE,
            sampler=Sampler.RANDOM,
            evals_per_trial=3,
        ),
    ).run()

    [trial] = (tmp_path / "trials").iterdir()
    status = TrialStatus.model_validate_json((trial / TRIAL_STATUS_FNAME).read_text())
    [metric] = status.metrics
    assert metric.value == pytest.approx(3.0)
    # the last evaluation alone, at 6, is over the limit, but the mean is not
    assert metric.passed is True
    assert json.loads((trial / "metrics.json").read_text())[0]["value"] == (
        pytest.approx(3.0)
    )
    # a requirement that failed in any evaluation fails the trial
    results = {r.name: r.passed for r in status.requirements}
    assert results == {"speed": True, "steady": False}
    assert status.completion == Completion.FAILURE


def test_an_optimization_that_records_no_signals_still_has_metrics_requirements_and_a_score(
    tmp_path: Path,
) -> None:
    pytest.importorskip("optuna")
    scored: list[bool] = []

    def runtime(
        mojo_model: mojo.MojoModel,
        runtime_manager: rt.RuntimeManager,
        state: mojo.MjState,
    ) -> mojo.MojoModel:
        runtime_manager.signal_manager = None
        runtime_manager.add_metric(lambda m, s, df: 3.0, name="goals", upper=4.0)
        runtime_manager.add_requirement(
            lambda m, s, df: (df is None, "no signals"), name="no_signals"
        )
        with runtime_manager as rm:
            rm.step(state)
        return mojo_model

    def objective(
        mojo_model: mojo.MojoModel, telemetry: Path, state: mojo.MjState
    ) -> float:
        scored.append(not telemetry.exists())
        return 1.0

    MojoRunner(
        generator=_design_generator,
        runtime=runtime,
        objective=objective,
        workdir=tmp_path,
        config=OptimizerConfig(
            n_trial=1,
            n_proc=1,
            direction=Direction.MAXIMIZE,
            sampler=Sampler.RANDOM,
        ),
    ).run()

    [trial] = (tmp_path / "trials").iterdir()
    status = TrialStatus.model_validate_json((trial / TRIAL_STATUS_FNAME).read_text())
    assert status.score == pytest.approx(1.0)
    assert status.completion == Completion.SUCCESS
    assert [m.value for m in status.metrics] == [3.0]
    assert {r.name: r.passed for r in status.requirements} == {
        "goals": True,
        "no_signals": True,
    }
    assert (trial / "metrics.json").exists()
    assert scored == [True]


def test_force_remove_dir_reraises_for_unrelated_locked_file(tmp_path: Path) -> None:
    """A lock on a file other than the top-level dojo.sh still escalates to the rm -rf fallback."""
    (tmp_path / "dojo.sh").write_text("exec mujoco-mojo dojo .")
    (tmp_path / "other.txt").write_text("x")

    real_unlink = os.unlink

    def fake_unlink(path: str, *args: Any, **kwargs: Any) -> None:
        if Path(path).name == "other.txt":
            raise PermissionError(13, "simulated unrelated lock")
        return real_unlink(path, *args, **kwargs)

    with (
        mock.patch("os.unlink", side_effect=fake_unlink),
        mock.patch("subprocess.run") as run_mock,
    ):
        run_mock.return_value = mock.Mock(returncode=0)
        MojoRunner.force_remove_dir(countdown_from=-1, path=tmp_path)

    run_mock.assert_called_once_with(
        [shutil.which("rm"), "-rf", str(tmp_path.resolve())], check=True
    )


@pytest.mark.skipif(os.name != "posix", reason="needs symbolic links")
def test_force_remove_dir_leaves_what_a_link_points_at_alone(tmp_path: Path) -> None:
    outside = tmp_path / "outside.txt"
    outside.write_text("keep")
    outside.chmod(0o400)
    workdir = tmp_path / "work"
    workdir.mkdir()
    (workdir / "link").symlink_to(outside)

    MojoRunner.force_remove_dir(countdown_from=-1, path=workdir)

    assert not workdir.exists()
    assert outside.stat().st_mode & 0o777 == 0o400
