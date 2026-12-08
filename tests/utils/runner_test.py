"""Tests for what MojoRunner and its trials write to a workdir."""

import json
import os
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np
import pytest

import mujoco_mojo as mojo
import mujoco_mojo.runtime as rt
from mujoco_mojo.stochas import NamedValue, NamedValueDict, ValueName
from mujoco_mojo.typing import Direction, Sampler
from mujoco_mojo.utils.defaults import NAMED_VALUES_FNAME, STUDY_DB_FNAME
from mujoco_mojo.utils.runner import (
    MojoRunner,
    MonteCarloConfig,
    OptimizerConfig,
    Trial,
)
from mujoco_mojo.utils.statusing import Completion


def _dist_generator(mojo_model: mojo.MojoModel, *args, **kwargs) -> mojo.MojoModel:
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


def _failing_generator(mojo_model: mojo.MojoModel, *args, **kwargs) -> mojo.MojoModel:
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


def _world_generator(mojo_model: mojo.MojoModel, *args, **kwargs) -> mojo.MojoModel:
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
        *args,
        **kwargs,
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
    mojo_model: mojo.MojoModel, *args, **kwargs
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


def _design_generator(mojo_model: mojo.MojoModel, *args, **kwargs) -> mojo.MojoModel:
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

    def objective(mojo_model: mojo.MojoModel, telemetry, state, ending: str) -> float:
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


def test_an_optimization_is_post_processed_from_the_study_it_saved(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    pytest.importorskip("optuna")
    trendify = pytest.importorskip("trendify")
    from mujoco_mojo.templates import post_process

    scores: list[float] = []

    def objective(mojo_model: mojo.MojoModel, telemetry, state, ending: str) -> float:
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

    def fake_unlink(path, *args, **kwargs) -> None:
        if Path(path).name == "dojo.sh":
            raise PermissionError(13, "file is in use by another process")
        return real_unlink(path, *args, **kwargs)

    with mock.patch("os.unlink", side_effect=fake_unlink):
        MojoRunner.force_remove_dir(countdown_from=-1, path=tmp_path)

    assert (tmp_path / "dojo.sh").exists()
    assert not (tmp_path / "other.txt").exists()
    assert not trial_dir.exists()


def test_force_remove_dir_reraises_for_unrelated_locked_file(tmp_path: Path) -> None:
    """A lock on a file other than the top-level dojo.sh still escalates to the rm -rf fallback."""
    (tmp_path / "dojo.sh").write_text("exec mujoco-mojo dojo .")
    (tmp_path / "other.txt").write_text("x")

    real_unlink = os.unlink

    def fake_unlink(path, *args, **kwargs) -> None:
        if Path(path).name == "other.txt":
            raise PermissionError(13, "simulated unrelated lock")
        return real_unlink(path, *args, **kwargs)

    with (
        mock.patch("os.unlink", side_effect=fake_unlink),
        mock.patch("subprocess.run") as run_mock,
    ):
        run_mock.return_value = mock.Mock(returncode=0)
        MojoRunner.force_remove_dir(countdown_from=-1, path=tmp_path)

    run_mock.assert_called_once_with(["rm", "-rf", str(tmp_path.resolve())], check=True)
