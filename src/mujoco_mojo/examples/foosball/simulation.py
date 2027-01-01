# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""A foosball match between two controllers."""

import itertools
import logging
from pathlib import Path
from typing import Any

from pydantic import SerializeAsAny

import mujoco_mojo as mojo
import mujoco_mojo.runtime as rt
from mujoco_mojo.utils.utils import norm

from .ball import Ball
from .bar import Bar
from .cameras import Cameras
from .controller import Controller
from .environment import Environment
from .meta import TIMESTEP, US, Algorithm, BarPos, Side, TableDimension
from .neural import WEIGHT_REACH, NeuralController, design_weights
from .result import Result
from .table import Table

logger = logging.getLogger(__name__)

GAME_LENGTH = 25 * US.second
"""The longest a game goes without ending some other way."""


class Game(mojo.UserData):
    """The table, ball, cameras and controllers of one match."""

    table: Table
    """The table."""
    ball: Ball
    """The ball."""
    cameras: Cameras
    """The cameras that film the match."""
    controllers: list[SerializeAsAny[Controller]]
    """The controller of each side."""
    result: Result
    """The score so far."""


def generate(
    mojo_model: mojo.MojoModel,
    *args: Any,
    black: Algorithm = Algorithm.SCRIPTED,
    yellow: Algorithm = Algorithm.SCRIPTED,
    weights: Path | None = None,
    reach: float = WEIGHT_REACH,
    serve_group: int = 0,
    **kwargs: Any,
) -> mojo.MojoModel:
    """Builds the table, ball and controllers of a match."""
    if serve_group:
        # the serve is drawn from the trial number, so this has that many trials in a row play the same serve, which scores them on equal terms. trial 0 is the nominal one and goes with the first group
        mojo_model.with_trial_num(1 + (max(mojo_model.trial_num, 1) - 1) // serve_group)

    mojo_model.us = US
    mojo_model.mjcf.worldbody = mojo.WorldBody()
    mojo_model.mjcf.options.append(
        mojo.Option(integrator=mojo.Integrator.IMPLICITFAST, timestep=TIMESTEP)
    )

    # Update the scaling for the model to fix frame sizes in the GUI
    mojo_model.mjcf.statistics.append(mojo.Statistic(meansize=0.1 * US.m))
    mojo_model.mjcf.visuals.append(
        mojo.Visual(scale=mojo.VisualScale(framelength=1.0, framewidth=0.1))
    )

    Environment.new(mojo_model)
    table = Table.new(mojo_model)

    bars = [Bar.new(table, side, pos) for side, pos in itertools.product(Side, BarPos)]

    # --8<-- [start:exclude]
    # the figures only need to hit the ball, so no pair of bars is checked for contact
    excludes = []
    for bar_a, bar_b in itertools.combinations(bars, 2):
        excludes.append(
            mojo.Exclude(
                body1=mojo.required(bar_a.body.name),
                body2=mojo.required(bar_b.body.name),
            )
        )
    mojo_model.mjcf.contacts.append(mojo.Contact(excludes=excludes))
    # --8<-- [end:exclude]
    mojo_model.mjcf.actuators.append(
        mojo.Actuator(
            positions=[
                servo for bar in bars for servo in (bar.slide_servo, bar.rotate_servo)
            ]
        )
    )

    ball = Ball.new(mojo_model)

    cameras = Cameras.new(table, ball)

    algorithms = {Side.BLACK: Algorithm(black), Side.YELLOW: Algorithm(yellow)}
    # one set of weights, which the sides share if both are neural
    net = (
        design_weights(mojo_model, weights, reach)
        if Algorithm.NEURAL in algorithms.values()
        else []
    )
    controllers: list[Controller] = []
    for side, algorithm in algorithms.items():
        team = [bar for bar in bars if bar.side is side]
        match algorithm:
            case Algorithm.SCRIPTED:
                controllers.append(Controller(side=side, bars=team, ball=ball))
            case Algorithm.NEURAL:
                controllers.append(
                    NeuralController(side=side, bars=team, ball=ball, weights=net)
                )

    mojo_model.user_data = Game(
        table=table,
        ball=ball,
        cameras=cameras,
        controllers=controllers,
        result=Result(),
    )
    return mojo_model


def add_metrics(
    runtime_manager: rt.RuntimeManager, result: Result, side: Side = Side.BLACK
) -> None:
    """Registers how `side` did, which is read off the game's result so a run that records no signals has them too. Games are judged by their goal difference, whose limit is a margin of half a goal because goals are whole numbers, so over several games it asks for more wins than losses."""
    # each function's docstring is the metric's comment, which the Dojo shows as markdown

    @runtime_manager.metric(direction=mojo.Direction.MAXIMIZE)
    def goals_scored(
        mojo_model: mojo.MojoModel,
        state: mojo.MjState,
        df: mojo.utils.MojoDataFrame | None,
    ) -> float:
        """Goals the side scored, 0 or 1 in a game."""
        return result.goals_for(side)

    @runtime_manager.metric(direction=mojo.Direction.MINIMIZE)
    def goals_conceded(
        mojo_model: mojo.MojoModel,
        state: mojo.MjState,
        df: mojo.utils.MojoDataFrame | None,
    ) -> float:
        """Goals scored against the side, 0 or 1 in a game."""
        return result.goals_against(side)

    @runtime_manager.metric(lower=0.5, direction=mojo.Direction.MAXIMIZE)
    def goal_difference(
        mojo_model: mojo.MojoModel,
        state: mojo.MjState,
        df: mojo.utils.MojoDataFrame | None,
    ) -> float:
        """Goals scored minus goals conceded, which has to be at least half a goal for the side to be winning."""
        return result.goals_for(side) - result.goals_against(side)

    @runtime_manager.metric(direction=mojo.Direction.MAXIMIZE)
    def shots_at_goal(
        mojo_model: mojo.MojoModel,
        state: mojo.MjState,
        df: mojo.utils.MojoDataFrame | None,
    ) -> float:
        """How far the ball was sent at the opponent's goal while headed for its mouth, in table lengths."""
        return result.shots_at[side.opponent]

    @runtime_manager.metric(direction=mojo.Direction.MAXIMIZE)
    def ball_territory(
        mojo_model: mojo.MojoModel,
        state: mojo.MjState,
        df: mojo.utils.MojoDataFrame | None,
    ) -> float:
        """Where the ball was on average while in play, from -1 at the side's own end to 1 at the opponent's."""
        return result.territory_for(side)


def runtime(
    mojo_model: mojo.MojoModel,
    runtime_manager: rt.RuntimeManager,
    state: mojo.MjState,
    *args: Any,
    video: bool = True,
    game_length: float = GAME_LENGTH,
    record_signals: bool = True,
    **kwargs: Any,
) -> mojo.MojoModel:
    """Plays the match."""
    game = mojo_model.get_user_data(Game)

    if not record_signals:
        # training reads the score off the model, so a trial's signals would only fill the disk
        runtime_manager.signal_manager = None

    add_metrics(runtime_manager, game.result)

    with runtime_manager as rm:
        for controller in game.controllers:
            controller.register()

        if rm.signal_manager:
            # as often as the neural player decides
            rm.signal_manager.record_decimation = 10
            game.ball.body.request(channels=["xpos", "xvelp"])
            for controller in game.controllers:
                for bar in controller.bars:
                    bar.slide.request(channels=["qpos"])
                    bar.rotate.request(channels=["qpos"])

        sounds = None
        if video:
            sounds = game.cameras.add_recorders(
                mojo_model,
                state,
                game.table,
                game.ball,
                game.result,
                bars=[
                    bar for controller in game.controllers for bar in controller.bars
                ],
            )

        game.result.length = game_length
        mouths = game.table.goal_mouths(state)
        previous_time = state.data.time

        ball_x_total = 0.0
        ball_x_count = 0

        goal_scored = False
        ball_out_of_play = False

        too_slow = 2 * US["inch/s"]
        too_slow_duration = 2 * US.second
        last_moving_time = state.data.time

        kill_floor = -20 * US.inch

        # the run goes on a little after the game ends, so the video shows the result
        result_hold = 2 * US.second if video else 0.0
        ended_at = None

        while state.data.time < game_length:
            if ended_at is not None:
                if state.data.time - ended_at >= result_hold:
                    break
            else:
                ball_pos = game.ball.body.rt_pos(state)
                ball_vel = game.ball.body.rt_lin_vel(state)
                ball_x_total += float(ball_pos[0])
                ball_x_count += 1

                # how far the ball went at each goal, while heading for its mouth
                elapsed = state.data.time - previous_time
                for goal_side, mouth in mouths.items():
                    game.result.shots_at[goal_side] += (
                        mouth.closing_speed(ball_pos, ball_vel)
                        * elapsed
                        / TableDimension.LENGTH
                    )
                previous_time = state.data.time

                scored_on = game.table.goal_against(ball_pos, state)
                if scored_on is not None:
                    logger.info(
                        f"{scored_on.opponent} scored on {scored_on} at time {state.data.time:.2f}"
                    )
                    game.result.status = f"{scored_on.opponent} scored"
                    game.result.scored_on = scored_on
                    game.result.goal_time = state.data.time
                    goal_scored = True
                    ended_at = state.data.time
                elif ball_pos[2] < kill_floor:
                    logger.info(
                        f"Ball has fallen out of play at time {state.data.time:.2f}"
                    )
                    game.result.status = "ball out of play"
                    ball_out_of_play = True
                    ended_at = state.data.time
                elif norm(ball_vel) >= too_slow:
                    last_moving_time = state.data.time
                elif state.data.time - last_moving_time >= too_slow_duration:
                    logger.info(
                        f"Game stalled at time {state.data.time:.2f}, the ball has not moved faster than the stall speed for {too_slow_duration:.1f} s"
                    )
                    game.result.status = "stalled"
                    ended_at = state.data.time

            rm.step(state, clear_xfrc_applied=False)
            if sounds is not None:
                sounds.listen(state)

        if ball_x_count:
            game.result.mean_x = (
                ball_x_total / ball_x_count / (TableDimension.LENGTH / 2)
            )

        if not (goal_scored or ball_out_of_play):
            logger.info("No goal was scored")

        if sounds is not None and rm.recording:
            sounds.add_to_video()

    return mojo_model


# --8<-- [start:main]
if __name__ == "__main__":
    mojo.utils.setup_logger()

    runner = mojo.utils.MojoRunner(
        generator=generate,
        runtime=runtime,
        seed=42,
        workdir=Path("foosball_study"),
        config=mojo.utils.MonteCarloConfig(n_trial=4, n_proc=1, resume=False),
    )

    # trial 3 of this seed is the game in the docs
    runner.run(clean_workdir=True, cleanup_delay=0, trial_nums=[5])
# --8<-- [end:main]
