# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""Trains the neural player against the scripted one with two optimization jobs, the first on short games and the second on full ones.

Run `python -m mujoco_mojo.examples.foosball.train`, optionally followed by a file of weights to start from, such as the one `python -m mujoco_mojo.examples.foosball.imitate` writes. Each job ends with a `final_weights.json` in its folder, which is the `weights` argument of a job that plays the net. A run that was stopped with Ctrl+C carries on with the same command and `--resume` added, and `--short-only` stops after the first job.
"""

import math
import os
import sys
from pathlib import Path

import mujoco_mojo as mojo
from mujoco_mojo.utils.defaults import STUDY_DB_FNAME

from .meta import US, Algorithm
from .neural import (
    WEIGHT_NAMES,
    WEIGHT_REACH,
    NeuralController,
    weights_to_file,
)
from .simulation import GAME_LENGTH, Game, generate, runtime

POPULATION = 96
"""How many candidates make a generation of the search. One game is a noisy score, and a large generation averages that noise out."""


def objective(
    mojo_model: mojo.MojoModel, telemetry: Path, state: mojo.MjState
) -> float:
    """The neural side's score for one game."""
    game = mojo_model.get_user_data(Game)
    side = next(c.side for c in game.controllers if isinstance(c, NeuralController))
    return game.result.score_for(side)


def trials_held(workdir: Path, config: mojo.utils.OptimizerConfig) -> int:
    """How many trials the job's study has, of any outcome."""
    import optuna

    storage = config.storage_url(workdir)
    assert storage
    study = optuna.load_study(study_name=config.study_name, storage=storage)
    return len(study.get_trials(deepcopy=False))


def final_weights(workdir: Path, config: mojo.utils.OptimizerConfig) -> Path:
    """Writes the weights a search ended on and returns their file: the average of the better half of its last generation, which is where the search was heading. The single best candidate is mostly the luckiest."""
    import optuna

    storage = config.storage_url(workdir)
    assert storage
    study = optuna.load_study(study_name=config.study_name, storage=storage)
    done = [
        t
        for t in study.get_trials(deepcopy=False)
        if t.state == optuna.trial.TrialState.COMPLETE
        and t.value is not None
        and math.isfinite(t.value)
    ]
    last = sorted(done, key=lambda t: t.number)[-POPULATION:]
    better = sorted(last, key=lambda t: t.value or 0.0, reverse=True)[
        : max(1, POPULATION // 2)
    ]
    return weights_to_file(
        [sum(t.params[name] for t in better) / len(better) for name in WEIGHT_NAMES],
        workdir / "final_weights.json",
    )


def train(
    workdir: Path,
    *,
    game_length: float,
    n_trial: int,
    weights: Path | None = None,
    reach: float = WEIGHT_REACH,
    n_proc: int = max(1, (os.cpu_count() or 2) // 2),
    resume: bool = False,
) -> Path:
    """Runs one optimization job in `workdir`, starting from `weights`, and returns the file of the weights it ended on. With `resume` a job that was stopped carries on from the trials it has, up to `n_trial` in all, and one that was never started begins as usual. It has to be given the same `weights` and `reach` as before."""
    workdir = workdir.resolve()
    resume = resume and (workdir / STUDY_DB_FNAME).exists()
    config = mojo.utils.OptimizerConfig(
        direction=mojo.Direction.MAXIMIZE,
        sampler=mojo.Sampler.CMAES,
        n_trial=n_trial,
        n_proc=n_proc,
        population_size=POPULATION,
        resume=resume,
    )
    mojo.utils.MojoRunner(
        generator=generate,
        runtime=runtime,
        objective=objective,
        seed=0,
        workdir=workdir,
        kwargs={
            "black": Algorithm.NEURAL,
            "video": False,
            "record_signals": False,
            "game_length": game_length,
            "weights": weights,
            "reach": reach,
            # a generation plays one serve, so its candidates are scored on equal terms
            "serve_group": POPULATION,
        },
        config=config,
    ).run(clean_workdir=not resume)
    # a Ctrl+C ends the job quietly, and the next stage must not start from half a search
    held = trials_held(workdir, config)
    if held < n_trial:
        raise SystemExit(
            f"Stopped with {held} of {n_trial} trials in {workdir}. Run the same command with --resume to carry on."
        )
    return final_weights(workdir, config)


if __name__ == "__main__":
    mojo.utils.setup_logger()
    flags = {"--resume", "--short-only"}
    arguments = [a for a in sys.argv[1:] if a not in flags]
    resuming = "--resume" in sys.argv[1:]
    short_only = "--short-only" in sys.argv[1:]
    start = Path(arguments[0]).resolve() if arguments else None
    # a net that already plays is searched close to where it is
    reach = WEIGHT_REACH if start is None else WEIGHT_REACH / 2

    # short games get through bad weights quickly
    short = train(
        Path("foosball_training/short"),
        game_length=5 * US.second,
        n_trial=100 * POPULATION,
        weights=start,
        reach=reach,
        resume=resuming,
    )
    if short_only:
        raise SystemExit(f"Short stage done, its weights are in {short}.")
    # full games then punish a player that leaves its own goal open, searching closer to what was found
    train(
        Path("foosball_training/long"),
        game_length=GAME_LENGTH,
        n_trial=30 * POPULATION,
        weights=short,
        reach=reach / 2,
        resume=resuming,
    )
