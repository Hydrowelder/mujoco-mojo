# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""Fits the neural player to the scripted one, so that training starts from a net that already plays instead of one that does nothing.

Run `python -m mujoco_mojo.examples.foosball.imitate`, optionally followed by where to write the weights, which are the `weights` argument of `generate` and the start of `python -m mujoco_mojo.examples.foosball.train`.
"""

import sys
from pathlib import Path

import mujoco
import numpy as np
from pydantic import BaseModel, ConfigDict
from scipy.optimize import least_squares

import mujoco_mojo as mojo

from .controller import Controller
from .meta import US, Algorithm, TableDimension
from .neural import N_WEIGHTS, NeuralController, forward, weights_to_file
from .simulation import Game, generate

TIME_SPAN = 100.0
"""The scripted player sweeps its idle bars on a schedule, so the times it is asked at are spread over this many seconds."""

SPEED_SPREAD = 25 * US["inch/s"]
"""How fast the sampled balls move, as a standard deviation of each component."""

EDGE = 0.9
"""How much of the table's length and width the sampled balls are kept to, so none starts in a goal or against a wall."""

ACTIVE_WEIGHT = 3.0
"""How much more the bar that goes for the ball counts in the fit than one that does not, since that is the one that matters."""


class Fit(BaseModel):
    """What fitting the net to the scripted player came to, measured on the bar that goes for the ball at states the net was not fitted to."""

    weights: list[float]
    """The fitted weights of the net."""
    error: tuple[float, float]
    """How far off the net is, as a root mean square for each output (slide, swing)."""
    spread: tuple[float, float]
    """How far off a net that always gave each output's average would be, which the error should be well under."""


class Samples(BaseModel):
    """What the net sees and what the scripted player would have it do, a row for each bar of each side at each of the states."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    inputs: np.ndarray
    """What the net sees, a row for each sample."""
    outputs: np.ndarray
    """The two outputs that would send the bar where the scripted player does, or leave it where it is when it only sweeps, which the net cannot tell the time for."""
    active: np.ndarray
    """Whether the scripted player has the bar go for the ball."""
    per_state: int
    """How many rows each state gave."""


def sample_states(n_state: int, seed: int) -> Samples:
    """The scripted player's choices for `n_state` balls put at random on the table, with every bar put at random along its axis."""
    rng = np.random.default_rng(seed)
    mojo_model = generate(
        mojo.MojoModel().with_seed(seed=seed).with_trial_num(1),
        black=Algorithm.NEURAL,
        yellow=Algorithm.NEURAL,
    )
    game = mojo_model.get_user_data(Game)
    state = mojo_model.mjcf.prep_for_sim(unit_system=mojo_model.us)

    nets = [c for c in game.controllers if isinstance(c, NeuralController)]
    scripted = [Controller(side=net.side, bars=net.bars, ball=net.ball) for net in nets]

    ball_id = game.ball.body.get_id(state.model)
    ball_qpos = int(state.model.jnt_qposadr[state.model.body_jntadr[ball_id]])
    ball_qvel = int(state.model.jnt_dofadr[state.model.body_jntadr[ball_id]])
    half_length = EDGE * TableDimension.LENGTH / 2
    half_width = EDGE * TableDimension.WIDTH / 2

    inputs, outputs, active = [], [], []
    for _ in range(n_state):
        state.data.qpos[ball_qpos : ball_qpos + 2] = (
            rng.uniform(-half_length, half_length),
            rng.uniform(-half_width, half_width),
        )
        state.data.qvel[ball_qvel : ball_qvel + 3] = (
            *rng.normal(0, SPEED_SPREAD, 2),
            0.0,
        )
        for net in nets:
            for bar in net.bars:
                bar.slide.rt_qpos(state)[0] = rng.uniform(-bar.travel, bar.travel)
        state.data.time = rng.uniform(0, TIME_SPAN)
        mujoco.mj_forward(state.model, state.data)

        for net, player in zip(nets, scripted):
            # what a punch has done before does not matter to where the net should send a bar
            player.forget_punches()
            seen, slid = net.observe(state)
            for row, bar, at in zip(seen, net.bars, slid):
                going = player.plan(state).bar is bar
                inputs.append(row)
                active.append(going)
                outputs.append(
                    net.outputs_for(
                        at,
                        player.slide_target(bar, state) if going else at,
                        player.rotate_target(bar, state),
                    )
                )
    return Samples(
        inputs=np.array(inputs),
        outputs=np.array(outputs),
        active=np.array(active),
        per_state=sum(len(net.bars) for net in nets),
    )


def fit(n_state: int = 1500, restarts: int = 3, seed: int = 0) -> Fit:
    """Fits the net's weights to the scripted player's choices at `n_state` random states, from several random starts, and keeps the best."""
    samples = sample_states(n_state, seed)
    # whole states are held out, since the rows of one state share a ball
    cut = int(0.8 * n_state) * samples.per_state
    fit_in, fit_out = samples.inputs[:cut], samples.outputs[:cut]
    root_weight = np.sqrt(np.where(samples.active[:cut], ACTIVE_WEIGHT, 1.0))[:, None]

    rng = np.random.default_rng(seed)
    best = None
    for _ in range(restarts):
        start = rng.normal(0, 0.5, N_WEIGHTS)
        result = least_squares(
            lambda w: ((forward(w, fit_in) - fit_out) * root_weight).ravel(),
            start,
            max_nfev=300,
        )
        if best is None or result.cost < best.cost:
            best = result
    assert best is not None

    def rms(values: np.ndarray) -> tuple[float, float]:
        slide, swing = np.sqrt(np.mean(values**2, axis=0))
        return float(slide), float(swing)

    going = samples.active[cut:]
    held_in, held_out = samples.inputs[cut:][going], samples.outputs[cut:][going]
    return Fit(
        weights=best.x.tolist(),
        error=rms(forward(best.x, held_in) - held_out),
        spread=rms(held_out - fit_out[samples.active[:cut]].mean(axis=0)),
    )


if __name__ == "__main__":
    path = Path(sys.argv[1] if len(sys.argv) > 1 else "imitated.json").resolve()
    fitted = fit()
    weights_to_file(fitted.weights, path)
    print(
        f"The bar that goes for the ball is off by {fitted.error[0]:.2f} in its slide and {fitted.error[1]:.2f} in its swing, on states it was not fitted to."
    )
    print(
        f"A net that always gave the average would be off by {fitted.spread[0]:.2f} and {fitted.spread[1]:.2f}."
    )
    print(f"Weights written to {path}")
