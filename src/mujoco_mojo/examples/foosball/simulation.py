import itertools
import logging
from pathlib import Path

import numpy as np

import mujoco_mojo as mojo
import mujoco_mojo.runtime as rt

from .ball import Ball
from .bar import Bar
from .cameras import Cameras
from .controller import Controller
from .environment import Environment
from .meta import TIMESTEP, US, BarPos, Play, Side
from .result import Result
from .table import Table

logger = logging.getLogger(__name__)


class Game(mojo.UserData):
    table: Table
    ball: Ball
    cameras: Cameras
    controllers: list[Controller]
    result: Result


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

    # --8<-- [start:exclude]
    # the figures only need to hit the ball, so no pair of bars is checked for contact
    excludes = []
    for bar_a, bar_b in itertools.combinations(bars, 2):
        assert bar_a.body.name and bar_b.body.name
        excludes.append(mojo.Exclude(body1=bar_a.body.name, body2=bar_b.body.name))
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

    controllers = [
        Controller(side=side, bars=[bar for bar in bars if bar.side is side], ball=ball)
        for side in Side
    ]

    mojo_model.user_data = Game(
        table=table,
        ball=ball,
        cameras=cameras,
        controllers=controllers,
        result=Result(),
    )
    return mojo_model


def runtime(
    mojo_model: mojo.MojoModel,
    runtime_manager: rt.RuntimeManager,
    state: mojo.MjState,
    *args,
    **kwargs,
) -> mojo.MojoModel:
    game = mojo_model.get_user_data(Game)

    with runtime_manager as rm:
        for controller in game.controllers:
            controller.register()

        recorder = game.cameras.add_recorders(
            mojo_model, state, game.table, game.ball, game.result
        )

        # each servo with its top speed and pitch, so sliding sounds lower than swinging
        servos = [
            (servo, top_speed, pitch)
            for controller in game.controllers
            for bar in controller.bars
            for servo, top_speed, pitch in (
                (bar.slide_servo, Play.SLIDE_SPEED, 220.0),
                (bar.rotate_servo, Play.SWING_SPEED, 520.0),
            )
        ]
        times = []
        speeds = [[] for _ in servos]

        goal_scored = False
        ball_out_of_play = False

        too_slow = 2 * US["inch/s"]
        too_slow_duration = 2 * US.second
        last_moving_time = state.data.time

        kill_floor = -20 * US.inch

        # the run goes on a little after the game ends, so the video shows the result
        result_hold = 2 * US.second
        ended_at = None

        while state.data.time < 25.0:
            if ended_at is not None:
                if state.data.time - ended_at >= result_hold:
                    break
            else:
                ball_pos = game.ball.body.rt_pos(state)

                if (scored_on := game.table.goal_against(ball_pos, state)) is not None:
                    logger.info(
                        f"{scored_on.opponent} scored on {scored_on} at time {state.data.time:.2f}"
                    )
                    game.result.status = f"{scored_on.opponent} scored"
                    game.result.scored_on = scored_on
                    goal_scored = True
                    ended_at = state.data.time
                elif ball_pos[2] < kill_floor:
                    logger.info(
                        f"Ball has fallen out of play at time {state.data.time:.2f}"
                    )
                    game.result.status = "ball out of play"
                    ball_out_of_play = True
                    ended_at = state.data.time
                elif np.linalg.norm(game.ball.body.rt_lin_vel(state)) >= too_slow:
                    last_moving_time = state.data.time
                elif state.data.time - last_moving_time >= too_slow_duration:
                    logger.info(
                        f"Game stalled at time {state.data.time:.2f}, the ball has not moved faster than the stall speed for {too_slow_duration:.1f} s"
                    )
                    game.result.status = "stalled"
                    ended_at = state.data.time

            rm.step(state, clear_xfrc_applied=False)

            times.append(state.data.time)
            for (servo, _, _), heard in zip(servos, speeds, strict=True):
                heard.append(servo.rt_velocity(state))

        if not (goal_scored or ball_out_of_play):
            logger.info("No goal was scored")

        if rm.recording:
            # quiet enough that all the motors together stay under full scale
            recorder.audio = [
                servo.motor_sound(
                    times, heard, top_speed=top_speed, frequency=pitch, volume=0.12
                )
                for (servo, top_speed, pitch), heard in zip(servos, speeds, strict=True)
            ]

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
