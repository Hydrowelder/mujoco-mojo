# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""The bars of figures that play the ball."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Self

import numpy as np
from pydantic import model_validator

import mujoco_mojo as mojo

from .meta import (
    TIMESTEP,
    BarDensity,
    BarDimension,
    BarFriction,
    BarPos,
    BarServo,
    FigureDimension,
    Side,
    TableDimension,
)

if TYPE_CHECKING:
    from .table import Table


class Figure(mojo.UserData):
    """One player on a bar."""

    torso: mojo.GeomBox
    """The geom of the figure's body."""
    head: mojo.GeomSphere
    """The geom of the figure's head."""
    y: float
    """Where the figure sits along the bar's axis when the bar is centered."""

    @classmethod
    def new(
        cls, body: mojo.Body, side: Side, name: str, x: float, y: float, z_feet: float
    ) -> Self:
        """Adds a figure to the bar's body, a box for the torso with a sphere for the head on top, standing with its feet at `z_feet` and centered at `(x, y)`."""
        torso_height = FigureDimension.HEIGHT - FigureDimension.HEAD_DIAMETER

        torso = mojo.GeomBox(
            name=mojo.GeomName(f"{name}_torso"),
            size=np.array(
                (FigureDimension.THICKNESS, FigureDimension.WIDTH, torso_height)
            )
            / 2,
            pose=mojo.PoseQuat(pos=np.array((x, y, z_feet + torso_height / 2 * 1.01))),
            density=BarDensity.FIGURE,
            rgba=side.color.rgba,
        )
        head = mojo.GeomSphere(
            name=mojo.GeomName(f"{name}_head"),
            size=FigureDimension.HEAD_DIAMETER / 2,
            pose=mojo.PoseQuat(
                pos=np.array(
                    (x, y, z_feet + torso_height + FigureDimension.HEAD_DIAMETER / 2)
                )
            ),
            density=BarDensity.FIGURE,
            rgba=side.color.rgba,
        )
        body.geoms.extend((torso, head))
        return cls(torso=torso, head=head, y=y)


class Bar(mojo.UserData):
    """A rod with its figures and the joints that move it."""

    side: Side
    """The side that plays the bar."""
    pos: BarPos
    """Which of the four bars of its side it is."""
    body: mojo.Body
    """The body that carries the rod and figures."""
    players: list[Figure]
    """The figures on the bar."""
    x: float
    """Where the bar lies along the table. Kept here because working it out from `pos` converts units, which is too slow to do every step."""
    travel: float
    """How far the bar can slide either way from center."""
    slide: mojo.Joint
    """The joint the bar slides along its axis on."""
    rotate: mojo.Joint
    """The joint the bar turns on."""
    slide_servo: mojo.ActuatorPosition
    """Moves the bar along its axis, commanded by the position it should be at."""
    rotate_servo: mojo.ActuatorPosition
    """Turns the bar about its axis, commanded by the angle it should be at."""

    @classmethod
    def new(cls, table: Table, side: Side, pos: BarPos) -> Self:
        """Builds a side's bar and adds it to the table."""
        # the rod lies across the table, centered on it, and sticks out of both side walls
        x = side.sign * pos.distance_to_centerfield
        z = TableDimension.THICKNESS / 2 + BarDimension.ROD_HEIGHT
        travel = pos.travel

        # the handle is on the side's own side of the table, a grip with a wider cap at the end
        end = side.sign * pos.length / 2
        cap_start = end - side.sign * BarDimension.HANDLE_CAP_LENGTH
        grip_start = end - side.sign * BarDimension.HANDLE_LENGTH
        # past the rod's end by a hair, so the two end faces are not coplanar
        cap_end = end + side.sign * 0.02 * BarDimension.HANDLE_CAP_LENGTH

        slide = mojo.Joint(
            name=mojo.JointName(f"{side}_{pos}_bar_slide"),
            type=mojo.JointType.SLIDE,
            axis=np.array((0, 1, 0)),
            # the bar stops where its outermost figure meets the side wall
            range=np.array((-travel, travel)),
            frictionloss=BarFriction.SLIDE,
        )
        rotate = mojo.Joint(
            name=mojo.JointName(f"{side}_{pos}_bar_rotate"),
            type=mojo.JointType.HINGE,
            axis=np.array((0, 1, 0)),
            frictionloss=BarFriction.ROTATE,
            # the body's frame is the table's, so the axis is put through the rod
            pos=mojo.Pos(np.array((x, 0, z))),
        )

        body = mojo.Body(
            name=mojo.BodyName(f"{side}_{pos}_bar"),
            # the figures' weight is below the rod, so without this the bar would swing like a pendulum
            gravcomp=1,
            joints=[slide, rotate],
            # geoms so the bar has the mass a moving body needs, but with no collisions, since the
            # rod passes through the side walls
            sites=[
                mojo.SiteCylinder(
                    name=mojo.SiteName(f"{side}_{pos}_bar"),
                    size=BarDimension.DIAMETER / 2,
                    fromto=np.array((x, -pos.length / 2, z, x, pos.length / 2, z)),
                    rgba=mojo.utils.Color.ZINC_300.rgba,
                ),
                mojo.SiteCylinder(
                    name=mojo.SiteName(f"{side}_{pos}_bar_handle_grip"),
                    size=BarDimension.HANDLE_DIAMETER / 2,
                    fromto=np.array((x, grip_start, z, x, cap_start, z)),
                    rgba=side.color.rgba,
                ),
                mojo.SiteCylinder(
                    name=mojo.SiteName(f"{side}_{pos}_bar_handle_cap"),
                    size=BarDimension.HANDLE_CAP_DIAMETER / 2,
                    fromto=np.array((x, cap_start, z, x, cap_end, z)),
                    rgba=side.color.rgba,
                ),
            ],
        )
        table.body.bodies.append(body)

        # evenly spaced along the bar and centered on the table, with the feet just off the playing surface
        z_feet = TableDimension.THICKNESS / 2 + FigureDimension.CLEARANCE
        players = [
            Figure.new(
                body,
                side,
                name=f"{side}_{pos}_figure_{i}",
                x=x,
                y=(i - (pos.n_figures - 1) / 2) * pos.spacing,
                z_feet=z_feet,
            )
            for i in range(pos.n_figures)
        ]
        # a delayed command is read back from a history, which has to reach back as far as the delay
        history = math.ceil(BarServo.DELAY / TIMESTEP) + 2
        slide_servo = mojo.ActuatorPosition(
            name=mojo.ActuatorName(f"{side}_{pos}_bar_slide_servo"),
            joint=slide.name,
            kp=BarServo.SLIDE_KP,
            kv=BarServo.SLIDE_KV,
            ctrlrange=np.array((-travel, travel)),
            delay=BarServo.DELAY,
            nsample=history,
        )
        rotate_servo = mojo.ActuatorPosition(
            name=mojo.ActuatorName(f"{side}_{pos}_bar_rotate_servo"),
            joint=rotate.name,
            kp=BarServo.ROTATE_KP,
            kv=BarServo.ROTATE_KV,
            delay=BarServo.DELAY,
            nsample=history,
        )
        return cls(
            pos=pos,
            side=side,
            body=body,
            players=players,
            x=x,
            travel=travel,
            slide=slide,
            rotate=rotate,
            slide_servo=slide_servo,
            rotate_servo=rotate_servo,
        )

    @model_validator(mode="after")
    def count_players(self) -> Self:
        """Checks that the bar has as many figures as its position calls for."""
        if len(self.players) != self.pos.n_figures:
            raise ValueError(
                f"The {self.side} {self.pos.n_figures}-bar has {len(self.players)} when there should be {self.pos.n_figures}"
            )
        return self
