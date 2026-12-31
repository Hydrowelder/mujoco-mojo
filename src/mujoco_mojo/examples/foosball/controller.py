# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""The scripted player."""

import math

import numpy as np
from pydantic import BaseModel, PrivateAttr

import mujoco_mojo as mojo
import mujoco_mojo.runtime as rt

from .ball import Ball
from .bar import Bar, Figure
from .meta import (
    BallDimension,
    BarDimension,
    BarPos,
    FigureDimension,
    Play,
    Side,
    TableDimension,
)

BALL_RADIUS = BallDimension.DIAMETER / 2
HALF_WIDTH = FigureDimension.WIDTH / 2
GOAL_LINE = TableDimension.LENGTH / 2 - TableDimension.THICKNESS / 2
# the bottom corner of a figure's torso is as far from the bar's axis as the feet reach
FOOT_RADIUS = math.hypot(
    BarDimension.ROD_HEIGHT - FigureDimension.CLEARANCE, FigureDimension.THICKNESS / 2
)
# a ball resting on the floor has its center this far below the bar's axis
BALL_DEPTH = BarDimension.ROD_HEIGHT - BALL_RADIUS
# how far ahead of the axis or behind it the ball can be and still be struck squarely: the corner's arc passes through the ball's center at the edge of this range, and the margin keeps a ball at the edge from only being grazed
REACH = 0.8 * math.sqrt(FOOT_RADIUS**2 - BALL_DEPTH**2)
# how far to one side of a figure's center the ball can be and still be hit at the sharpest angle
MAX_OFFSET = HALF_WIDTH + BALL_RADIUS * math.sin(Play.AIM_MAX)
# every unit that a bar's travel leaves a figure short of where it should be costs this many units of sliding
SHORT_CHARGE = 10


class Plan(BaseModel):
    """What a controller has decided for one step, which every servo of its bars reads."""

    time: float
    """The simulation time the plan was made at."""
    bar: Bar
    """The bar that goes for the ball."""
    figure: Figure
    """The figure of that bar that takes the ball."""
    ball_x: float
    """Where the ball is along the table, as far ahead as the controller looks."""
    slide: float
    """Where the bar should be along its axis."""
    go: bool
    """Whether the ball is within reach and the bar is lined up, so the swing is let go."""


class Controller(mojo.UserData):
    """The dumbest player that still goes for the ball. The figure that is easiest to bring to the ball has its bar slide so the edge of the figure sends the ball toward the other side's goal, and swings once the ball is in reach and the bar is lined up. Every other bar sweeps from side to side on a schedule of its own, cocked if the ball is behind it."""

    side: Side
    """The side the controller plays."""
    bars: list[Bar]
    """The bars the controller moves."""
    ball: Ball
    """The ball it plays."""

    _plan: Plan | None = PrivateAttr(default=None)
    _angle: dict[BarPos, float] = PrivateAttr(default_factory=dict)
    """The angle each bar was last told to be at."""
    _slide: dict[BarPos, float] = PrivateAttr(default_factory=dict)
    """The position along its axis each bar was last told to be at."""
    _released: dict[BarPos, float] = PrivateAttr(default_factory=dict)
    """When each bar last let go of a swing."""

    def register(self) -> None:
        """Hands the servos of every bar to the runtime, which asks for their commands every step. Call it inside the runtime manager's `with` block."""
        servos = {}
        for bar in self.bars:
            servos[f"{bar.slide_servo.name}_command"] = bar.slide_servo
            servos[f"{bar.rotate_servo.name}_command"] = bar.rotate_servo
        rt.ActuatorGroupControl(
            name=f"{self.side}_commands",
            actuators=servos,
            control_func=lambda user_data, state: self.commands(state),
        ).register_to_rm()

    def commands(self, state: mojo.MjState) -> list[float]:
        """What every servo is told this step, in the order `register` hands them over: each bar's slide and then its rotation."""
        return [
            command
            for bar in self.bars
            for command in (
                self.slide_command(bar, state),
                self.rotate_command(bar, state),
            )
        ]

    def forget_punches(self) -> None:
        """Forgets when each bar last let go of a swing, so that the next punch is not held back by one that came before."""
        self._released.clear()

    def slide_command(self, bar: Bar, state: mojo.MjState) -> float:
        """Where the bar is told to be along its axis, which moves toward the target no faster than a player's hand."""
        target = self.slide_target(bar, state)
        slid = self._slide
        command = self.slew(slid.get(bar.pos, 0.0), target, Play.SLIDE_SPEED, state)
        slid[bar.pos] = command
        return command

    def rotate_command(self, bar: Bar, state: mojo.MjState) -> float:
        """The angle the bar is told to be at, which turns toward the target no faster than a player's swing."""
        target = self.rotate_target(bar, state)
        angles = self._angle
        command = self.slew(angles.get(bar.pos, 0.0), target, Play.SWING_SPEED, state)
        angles[bar.pos] = command
        return command

    def slew(
        self, last: float, target: float, speed: float, state: mojo.MjState
    ) -> float:
        """The command after one step from `last` toward `target`, which moves at most `speed`."""
        most = speed * state.model.opt.timestep
        return last + max(-most, min(most, target - last))

    def slide_target(self, bar: Bar, state: mojo.MjState) -> float:
        """Where the bar should be along its axis: placed to take the ball if it goes for it, and sweeping otherwise."""
        plan = self.plan(state)
        return plan.slide if bar is plan.bar else self.sweep(bar, state)

    def rotate_target(self, bar: Bar, state: mojo.MjState) -> float:
        """The angle the bar should be at: a punch if it goes for the ball, cocked if the ball is behind it, and straight down otherwise."""
        plan = self.plan(state)
        if bar is plan.bar:
            return self.punch(bar, state, plan.go)
        if self.ahead(bar, plan.ball_x) < 0:
            return self.ready_angle
        return 0.0

    def plan(self, state: mojo.MjState) -> Plan:
        """What to do this step. Every servo asks, so it is worked out for the first and kept for the rest."""
        time = state.data.time
        # a private attribute is slow to read, and this runs for every servo
        plan = self._plan
        if plan is None or plan.time != time:
            plan = self._plan = self._make_plan(state, time)
        return plan

    def _make_plan(self, state: mojo.MjState, time: float) -> Plan:
        # the ball is looked for where it will be by the time a command reaches it
        x, y = (
            self.ball.body.rt_pos(state)[:2]
            + self.ball.body.rt_lin_vel(state)[:2] * Play.LEAD
        )

        aim_y = y - self.aim_offset(x, y)

        best = None
        for bar in self.bars:
            slid = float(bar.slide.rt_qpos(state)[0])
            for figure in bar.players:
                slide, effort = self.fit(bar, figure, slid, y, aim_y)
                distance = math.hypot(bar.x - x, effort)
                if best is None or distance < best[0]:
                    best = (distance, bar, figure, slid, slide)
        assert best is not None
        _, bar, figure, slid, slide = best

        lined_up = abs(slid - slide) <= Play.ALIGN_TOLERANCE
        go = lined_up and abs(self.ahead(bar, x)) <= REACH
        return Plan(time=time, bar=bar, figure=figure, ball_x=x, slide=slide, go=go)

    def fit(
        self, bar: Bar, figure: Figure, slid: float, y: float, aim_y: float
    ) -> tuple[float, float]:
        """Where the bar would have to be along its axis for the figure to take the ball as aimed, and how much trouble that is: the distance to slide, plus a heavy charge for every bit the bar's travel leaves the figure short of the aim, and no chance at all if the figure would then miss the ball."""
        slide = max(-bar.travel, min(bar.travel, aim_y - figure.y))
        short = abs(aim_y - (figure.y + slide))
        if abs(y - (figure.y + slide)) > MAX_OFFSET:
            return slide, math.inf
        return slide, abs(slide - slid) + SHORT_CHARGE * short

    def aim_offset(self, x: float, y: float) -> float:
        """How far the ball should sit to one side of the figure's center, along the bar, for the figure to send it toward the middle of the other side's goal. A flat face only pushes straight ahead, so a shot is turned by the ball meeting the figure's front edge, which pushes it toward the side it is on."""
        goal_x = -self.side.sign * GOAL_LINE
        angle = math.atan2(-y, abs(goal_x - x))
        angle = max(-Play.AIM_MAX, min(Play.AIM_MAX, angle))
        if abs(angle) < Play.AIM_MIN:
            return 0.0
        # the ball touches the edge, and the angle is how far to the side that touch is from the ball's center
        return math.copysign(HALF_WIDTH + BALL_RADIUS * math.sin(abs(angle)), angle)

    def ahead(self, bar: Bar, ball_x: float) -> float:
        """How far the ball is ahead of the bar's axis, toward the other side's goal, which is negative when the ball is behind it."""
        return (bar.x - ball_x) * self.side.sign

    def sweep(self, bar: Bar, state: mojo.MjState) -> float:
        """Where the bar should be along its axis when it is not after the ball, a sine of time that is out of step with the bars either side."""
        turns = state.data.time / Play.SWEEP_PERIOD + bar.x / Play.SWEEP_WAVELENGTH
        return float(Play.SWEEP_FRACTION * bar.travel * np.sin(2 * np.pi * turns))

    @property
    def ready_angle(self) -> float:
        """The angle with the feet cocked back, away from the other side's goal."""
        # a positive angle swings the feet toward -x, the way black attacks, so yellow's angles are flipped
        return -self.side.sign * Play.READY_ANGLE

    @property
    def strike_angle(self) -> float:
        """The angle with the feet swung forward, toward the other side's goal."""
        return self.side.sign * Play.STRIKE_ANGLE

    def punch(self, bar: Bar, state: mojo.MjState, go: bool) -> float:
        """The angle of a punch, which waits cocked until it is let go, swings the feet forward for half of a period and then cocks them again, and cannot be let go again until the period is over."""
        time = state.data.time
        since = time - self._released.get(bar.pos, -math.inf)
        if go and since >= Play.SWING_PERIOD:
            self._released[bar.pos] = time
            since = 0.0
        return self.strike_angle if since < Play.SWING_PERIOD / 2 else self.ready_angle
