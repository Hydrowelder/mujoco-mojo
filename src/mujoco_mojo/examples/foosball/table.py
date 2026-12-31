# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""The table, its goals and its walls."""

import math
from typing import Self

import numpy as np

from pydantic import BaseModel

import mujoco_mojo as mojo
from mujoco_mojo.utils.utils import norm

from .meta import BarPos, Side, TableDimension

WALL_COLOR = mojo.utils.Color.STONE_950.rgba


class GoalMouth(BaseModel):
    """Where a goal is on the table, for telling whether the ball is headed into it."""

    center: tuple[float, float]
    """The middle of the mouth, along the two axes of the floor."""

    through: int
    """The floor axis a ball crosses the goal line along."""

    along: int
    """The floor axis the goal line runs along."""

    half_width: float
    """Half the width of the goal's mouth."""

    def closing_speed(self, position: np.ndarray, velocity: np.ndarray) -> float:
        """How fast the ball closes on the middle of the goal, or 0 when it is moving away or its heading would cross the goal line outside the mouth."""
        to_goal = np.array(self.center) - position[:2]
        distance = norm(to_goal)
        if distance <= 0.0:
            return 0.0
        speed = float(np.dot(velocity[:2], to_goal)) / distance
        if speed <= 0.0 or math.isclose(velocity[self.through], 0.0, abs_tol=1e-12):
            return 0.0
        # where the ball would cross the goal line if it kept its heading
        time = (self.center[self.through] - position[self.through]) / velocity[
            self.through
        ]
        crossing = position[self.along] + velocity[self.along] * time
        return (
            speed if abs(crossing - self.center[self.along]) <= self.half_width else 0.0
        )


class Table(mojo.UserData):
    """The table, with its goal zones."""

    body: mojo.Body
    """The body that carries the table's geoms."""
    goal_zones: dict[Side, mojo.SiteBox]
    """The volume behind each goal mouth, by the side that defends it."""

    @classmethod
    def add_side_wall(cls, body: mojo.Body, side: Side) -> None:
        """Adds side of field walls to keep the ball in play.

        Args:
            body (mojo.Body): The table body to attach to.
            side (Side): Which side of the field to build the wall for.

        """
        match side:
            case Side.BLACK:
                mult = 1
            case Side.YELLOW:
                mult = -1
        rgba = WALL_COLOR

        body.geoms.append(
            mojo.GeomBox(
                name=mojo.GeomName(f"{side}_side_wall"),
                size=np.array(
                    (
                        TableDimension.LENGTH + TableDimension.THICKNESS,
                        TableDimension.THICKNESS,
                        TableDimension.HEIGHT,
                    )
                )
                / 2,
                pose=mojo.PoseEuler(
                    euler=np.array((0, 0, 90 * (1 + mult))),
                    pos=np.array(
                        (
                            0,
                            mult * TableDimension.WIDTH,
                            TableDimension.HEIGHT - TableDimension.THICKNESS,
                        )
                    )
                    / 2,
                ),
                rgba=rgba,
            )
        )
        return

    @classmethod
    def add_goal_wall(cls, body: mojo.Body, side: Side) -> None:
        """Adds end of field walls with a hole in it to serve as a goal.

        Args:
            body (mojo.Body): The table body to attach to.
            side (Side): Which side of the field to build the wall for.

        """
        match side:
            case Side.BLACK:
                mult = 1
            case Side.YELLOW:
                mult = -1
        rgba = WALL_COLOR

        post_width = (TableDimension.WIDTH - TableDimension.GOAL_WIDTH) / 2
        top_height = TableDimension.HEIGHT - TableDimension.GOAL_HEIGHT
        post_y = (TableDimension.GOAL_WIDTH + post_width) / 2

        # name, size across the wall, size up the wall, and the center's y and z
        pieces = (
            (
                "left_post",
                post_width,
                TableDimension.HEIGHT,
                mult * -post_y,
                TableDimension.HEIGHT / 2 - TableDimension.THICKNESS / 2,
            ),
            (
                "right_post",
                post_width,
                TableDimension.HEIGHT,
                mult * post_y,
                TableDimension.HEIGHT / 2 - TableDimension.THICKNESS / 2,
            ),
            (
                "top",
                TableDimension.GOAL_WIDTH,
                top_height,
                0,
                TableDimension.GOAL_HEIGHT
                + top_height / 2
                - TableDimension.THICKNESS / 2,
            ),
        )

        for name, width, height, y, z in pieces:
            body.geoms.append(
                mojo.GeomBox(
                    name=mojo.GeomName(f"{side}_goal_{name}"),
                    size=np.array((TableDimension.THICKNESS, width, height)) / 2,
                    pose=mojo.PoseEuler(
                        euler=np.array((0, 0, 90 * (1 + mult))),
                        pos=np.array((mult * TableDimension.LENGTH / 2, y, z)),
                    ),
                    rgba=rgba,
                )
            )
        return

    @classmethod
    def add_goal_box(cls, body: mojo.Body, side: Side) -> None:
        """Adds the two rectangles marked on the field in front of a side's goal, an inner one as wide as the goal mouth and an outer one around it.

        The goal wall closes each rectangle, so each is drawn as three lines. These get added as sites to ensure they are not included in collisions.

        Args:
            body (mojo.Body): The table body to attach to.
            side (Side): Which side of the field to mark the goal boxes for.

        """
        match side:
            case Side.BLACK:
                mult = 1
            case Side.YELLOW:
                mult = -1

        line = TableDimension.LINE_WIDTH
        # the boxes start at the inner face of the goal wall
        wall_face = TableDimension.LENGTH / 2 - TableDimension.THICKNESS / 2

        # name, width across the table, and depth out from the goal wall
        boxes = (
            ("inner", TableDimension.GOAL_WIDTH, TableDimension.INNER_GOAL_BOX_DEPTH),
            (
                "outer",
                TableDimension.OUTER_GOAL_BOX_WIDTH,
                TableDimension.OUTER_GOAL_BOX_DEPTH,
            ),
        )

        for box, width, depth in boxes:
            # name, size along the table, size across it, and the center's x and y
            lines = (
                ("front", line, width - 2 * line, wall_face - depth + line / 2, 0),
                ("left", depth, line, wall_face - depth / 2, -(width - line) / 2),
                ("right", depth, line, wall_face - depth / 2, (width - line) / 2),
            )

            for name, length, thickness, x, y in lines:
                body.sites.append(
                    mojo.SiteBox(
                        name=mojo.SiteName(f"{side}_goal_{box}_box_{name}"),
                        size=np.array(
                            (length, thickness, TableDimension.THICKNESS * 1.01)
                        )
                        / 2,
                        pose=mojo.PoseEuler(pos=np.array((mult * x, mult * y, 0))),
                        rgba=mojo.utils.Color.WHITE.rgba,
                    )
                )
        return

    @classmethod
    def add_field_markings(cls, body: mojo.Body) -> None:
        """Adds markings on the field. Adds the centerline, the goal boxes, and alignment dots.

        These get added as sites to ensure they are not included in collisions.

        Args:
            body (mojo.Body): The table body to attach to.

        """
        # Add centerfield line
        body.sites.append(
            mojo.SiteBox(
                name=mojo.SiteName("centerfield"),
                size=np.array(
                    (
                        TableDimension.LINE_WIDTH,
                        TableDimension.WIDTH,
                        TableDimension.THICKNESS * 1.01,
                    )
                )
                / 2,
                rgba=mojo.utils.Color.WHITE.rgba,
            )
        )

        for side in Side:
            cls.add_goal_box(body, side)

        # Add offensive zone alignment dots, a row under each side's forward bar
        number_of_dots = 7
        diameters = [
            TableDimension.CENTER_DOT_DIAMETER
            if i == number_of_dots // 2
            else TableDimension.DOT_DIAMETER
            for i in range(number_of_dots)
        ]

        # The outer dots touch the edges of the goal mouth and the gaps between neighbors are equal
        gap = (TableDimension.GOAL_WIDTH - sum(diameters)) / (number_of_dots - 1)
        assert gap > 0, "The dots are too big to fit across the goal mouth."

        dots: list[tuple[float, float]] = []  # diameter and center's y
        left_edge = -TableDimension.GOAL_WIDTH / 2
        for diameter in diameters:
            dots.append((diameter, left_edge + diameter / 2))
            left_edge += diameter + gap

        for side in Side:
            match side:
                case Side.BLACK:
                    mult = 1
                case Side.YELLOW:
                    mult = -1

            x = mult * BarPos.FORWARD.distance_to_centerfield
            for i, (diameter, y) in enumerate(dots):
                body.sites.append(
                    mojo.SiteCylinder(
                        name=mojo.SiteName(f"{side}_dot_{i}"),
                        size=np.array(
                            (diameter / 2, TableDimension.THICKNESS * 1.01 / 2)
                        ),
                        pose=mojo.PoseEuler(pos=np.array((x, y, 0))),
                        rgba=mojo.utils.Color.WHITE.rgba,
                    )
                )
        return

    @classmethod
    def add_goal_zone(cls, body: mojo.Body, side: Side) -> mojo.SiteBox:
        """Adds the volume the ball is in once it has gone through a side's goal mouth, as a faint box that is not part of any collision.

        Args:
            body (mojo.Body): The table body to attach to.
            side (Side): Which side defends the goal.

        Returns:
            mojo.SiteBox: The zone.

        """
        goal_line = TableDimension.LENGTH / 2 - TableDimension.THICKNESS / 2
        # the mouth runs from the playing surface up to the goal height above the underside of the table
        height = TableDimension.GOAL_HEIGHT - TableDimension.THICKNESS

        zone = mojo.SiteBox(
            name=mojo.SiteName(f"{side}_goal_zone"),
            size=np.array(
                (TableDimension.GOAL_ZONE_DEPTH, TableDimension.GOAL_WIDTH, height)
            )
            / 2,
            pose=mojo.PoseEuler(
                pos=np.array(
                    (
                        side.sign * (goal_line + TableDimension.GOAL_ZONE_DEPTH / 2),
                        0,
                        TableDimension.GOAL_HEIGHT / 2,
                    )
                )
            ),
            rgba=np.append(side.color.rgba[:3], 0.25),
        )
        body.sites.append(zone)
        return zone

    def goal_mouths(self, state: mojo.MjState) -> dict[Side, GoalMouth]:
        """The mouth of each side's goal, read from its zone once, since the table does not move."""
        mouths = {}
        for side, zone in self.goal_zones.items():
            half = state.model.site_size[zone.get_id(state.model)]
            position = zone.rt_pos(state)
            # the zone is thin across the goal line and wide along it
            through = int(np.argmin(half[:2]))
            along = 1 - through
            mouths[side] = GoalMouth(
                center=(float(position[0]), float(position[1])),
                through=through,
                along=along,
                half_width=float(half[along]),
            )
        return mouths

    def goal_against(self, point: np.ndarray, state: mojo.MjState) -> Side | None:
        """The side whose goal zone the point is in, which is the side that has been scored on."""
        for side, zone in self.goal_zones.items():
            half = state.model.site_size[zone.get_id(state.model)]
            if np.all(np.abs(point - zone.rt_pos(state)) <= half):
                return side
        return None

    @classmethod
    def new(cls, mojo_model: mojo.MojoModel) -> Self:
        """Builds the table and adds it to the model."""
        assert mojo_model.mjcf.worldbody

        body = mojo.Body(
            name=mojo.BodyName("table"),
            geoms=[
                mojo.GeomBox(
                    name=mojo.GeomName("floor"),
                    size=np.array(
                        (
                            TableDimension.LENGTH,
                            TableDimension.WIDTH,
                            TableDimension.THICKNESS,
                        )
                    )
                    / 2,
                    rgba=mojo.utils.Color.LIME_950.rgba,
                )
            ],
        )

        cls.add_side_wall(body, Side.BLACK)
        cls.add_side_wall(body, Side.YELLOW)

        cls.add_goal_wall(body, Side.BLACK)
        cls.add_goal_wall(body, Side.YELLOW)

        cls.add_field_markings(body)
        goal_zones = {side: cls.add_goal_zone(body, side) for side in Side}

        mojo_model.mjcf.worldbody.bodies.append(body)
        return cls(body=body, goal_zones=goal_zones)


if __name__ == "__main__":
    breakpoint()
