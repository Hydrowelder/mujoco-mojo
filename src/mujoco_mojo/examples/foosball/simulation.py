import itertools
import logging

import numpy as np

import mujoco_mojo as mojo
import mujoco_mojo.runtime as rt

from .ball import Ball
from .bar import Bar
from .cameras import Cameras
from .controller import Controller
from .environment import Environment
from .meta import TIMESTEP, US, BarPos, Side
from .table import Table

logger = logging.getLogger(__name__)


class Game(mojo.UserData):
    table: Table
    ball: Ball
    controllers: list[Controller]


def generate(mojo_model: mojo.MojoModel, *args, **kwargs) -> mojo.MojoModel:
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
    mojo_model.mjcf.actuators.append(
        mojo.Actuator(
            positions=[
                servo for bar in bars for servo in (bar.slide_servo, bar.rotate_servo)
            ]
        )
    )

    ball = Ball.new(mojo_model)

    Cameras.new(table, ball)

    controllers = [
        Controller(side=side, bars=[bar for bar in bars if bar.side is side], ball=ball)
        for side in Side
    ]

    mojo_model.user_data = Game(table=table, ball=ball, controllers=controllers)
    return mojo_model


def runtime(
    mojo_model: mojo.MojoModel,
    runtime_manager: rt.RuntimeManager,
    state: mojo.MjState,
    *args,
    **kwargs,
) -> None:
    game = mojo_model.get_user_data(Game)

    with runtime_manager as rm:
        for controller in game.controllers:
            controller.register()

        goal_scored = False
        ball_out_of_play = False

        too_slow = 2 * US["inch/s"]
        too_slow_duration = 2 * US.second
        last_moving_time = state.data.time

        kill_floor = -20 * US.inch

        while state.data.time < 25.0:
            ball_pos = game.ball.body.rt_pos(state)

            if (scored_on := game.table.goal_against(ball_pos, state)) is not None:
                logger.info(
                    f"{scored_on.opponent} scored on {scored_on} at time {state.data.time:.2f}"
                )
                goal_scored = True
                break

            if ball_pos[2] < kill_floor:
                logger.info(
                    f"Ball has fallen out of play at time {state.data.time:.2f}"
                )
                ball_out_of_play = True
                break

            if np.linalg.norm(game.ball.body.rt_lin_vel(state)) >= too_slow:
                last_moving_time = state.data.time
            elif state.data.time - last_moving_time >= too_slow_duration:
                logger.info(
                    f"Game stalled at time {state.data.time:.2f}, the ball has not moved faster than the stall speed for {too_slow_duration:.1f} s"
                )
                break

            rm.step(state, clear_xfrc_applied=False)

        if not (goal_scored or ball_out_of_play):
            logger.info("No goal was scored")
