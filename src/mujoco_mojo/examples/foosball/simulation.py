import itertools
import logging

import mujoco_mojo as mojo
import mujoco_mojo.runtime as rt

from .ball import Ball
from .bar import Bar
from .cameras import Cameras
from .environment import Environment
from .meta import US, BarPos, Side
from .table import Table

logger = logging.getLogger(__name__)


class Game(mojo.UserData):
    table: Table
    ball: Ball


def generate(mojo_model: mojo.MojoModel, *args, **kwargs) -> mojo.MojoModel:
    mojo_model.us = US
    mojo_model.mjcf.worldbody = mojo.WorldBody()
    mojo_model.mjcf.options.append(mojo.Option(integrator=mojo.Integrator.IMPLICITFAST))

    # Update the scaling for the model to fix frame sizes in the GUI
    mojo_model.mjcf.statistics.append(mojo.Statistic(meansize=0.1 * US.m))
    mojo_model.mjcf.visuals.append(
        mojo.Visual(scale=mojo.VisualScale(framelength=1.0, framewidth=0.1))
    )

    Environment.new(mojo_model)
    table = Table.new(mojo_model)

    for side, bar_num in itertools.product(Side, BarPos):
        Bar.new(table, side, bar_num)

    ball = Ball.new(mojo_model)

    Cameras.new(table)

    mojo_model.user_data = Game(table=table, ball=ball)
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
        ball_out_of_play = False
        while state.data.time < 25.0:
            if game.ball.body.rt_pos(state)[2] < -20 * US.inch:
                logger.info(
                    f"Ball has fallen out of plat at time {state.data.time:.2f}"
                )
                ball_out_of_play = True
                break

            rm.step(state, clear_xfrc_applied=False)

        if not ball_out_of_play:
            logger.info("No goal was scored")
