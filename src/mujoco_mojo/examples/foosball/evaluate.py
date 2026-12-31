# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""Plays players against the scripted one on the same serves, to see whether one is better.

Run `python -m mujoco_mojo.examples.foosball.evaluate` followed by files of weights. The scripted player is played first, as black against itself, so that you can see how much of a difference is only luck. Each net then plays black, and a score of 0 means an even game.
"""

import json
import math
import os
import statistics
import sys
from pathlib import Path

import mujoco_mojo as mojo

from .meta import Algorithm, Side
from .result import Result
from .simulation import generate, runtime

GAMES = 100
SEED = 12345
"""Not the seed training used, so the serves are new."""


def play(
    name: str,
    n_proc: int = max(1, (os.cpu_count() or 2) // 2),
    games: int = GAMES,
    **kwargs: object,
) -> None:
    """Plays `games` games with black given by `kwargs` and prints how black did."""
    workdir = Path("foosball_evaluation") / name
    mojo.utils.MojoRunner(
        generator=generate,
        runtime=runtime,
        seed=SEED,
        workdir=workdir,
        model_config_name="config.json",
        kwargs={"video": False, **kwargs},
        config=mojo.utils.MonteCarloConfig(n_trial=games, n_proc=n_proc, resume=False),
    ).run(clean_workdir=True, cleanup_delay=0)

    results = [
        Result.model_validate(json.loads(path.read_text())["user_data"]["result"])
        for path in sorted(workdir.glob("trials/*/config.json"))
    ]
    scores = [result.score_for(Side.BLACK) for result in results]
    scored = sum(result.scored_on is Side.YELLOW for result in results)
    conceded = sum(result.scored_on is Side.BLACK for result in results)
    error = statistics.stdev(scores) / math.sqrt(len(scores))
    print(
        f"RESULT {name}: scored {scored}, conceded {conceded}, score {statistics.mean(scores):+.2f} +/- {error:.2f}",
        flush=True,
    )


if __name__ == "__main__":
    mojo.utils.setup_logger()
    play("scripted")
    for path in map(Path, sys.argv[1:]):
        play(
            f"{path.resolve().parent.name}_{path.stem}",
            black=Algorithm.NEURAL,
            weights=path.resolve(),
        )
