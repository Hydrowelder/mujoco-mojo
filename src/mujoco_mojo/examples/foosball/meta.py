# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""The names, sizes and constants of the foosball table."""

from enum import Enum, StrEnum

import mujoco_mojo as mojo

__all__ = ["US"]

US = mojo.UnitSystem.si()

TIMESTEP = 2 * US.ms
"""The physics step, which the servos' command history is sized from."""


class Algorithm(StrEnum):
    """How a side's bars are controlled."""

    SCRIPTED = "scripted"
    """The hand-written player."""

    NEURAL = "neural"
    """A small neural net, which only plays well once trained."""


class TableDimension(float, Enum):
    LENGTH = 48 * US.inch
    """Length of the table, from goal to goal."""
    WIDTH = 27 * US.inch
    """Width of the table, from side wall to side wall."""
    HEIGHT = 4.25 * US.inch
    """Height of the walls."""
    THICKNESS = 3 / 4 * US.inch
    """Thickness of the walls and floor."""

    GOAL_WIDTH = 8.375 * US.inch
    """Width of a goal's mouth."""
    GOAL_HEIGHT = 3 * US.inch
    """Height of a goal's mouth."""
    GOAL_ZONE_DEPTH = 1.5 * US.inch
    """How far the goal zone reaches back from the goal line, enough that a fast ball cannot skip it in one step."""

    INNER_GOAL_BOX_DEPTH = 5 * US.inch
    """How far the inner goal box reaches from the goal line."""
    OUTER_GOAL_BOX_WIDTH = 16 * US.inch
    """Width of the outer goal box."""
    OUTER_GOAL_BOX_DEPTH = 10 * US.inch
    """How far the outer goal box reaches from the goal line."""

    LINE_WIDTH = 0.5 * US.inch
    """Width of the lines painted on the floor."""
    DOT_DIAMETER = 0.5 * US.inch
    """Diameter of the dots painted on the floor."""
    CENTER_DOT_DIAMETER = 1 * US.inch
    """Diameter of the dot at the center of the floor."""


assert TableDimension.HEIGHT > TableDimension.GOAL_HEIGHT


class BarDimension(float, Enum):
    ROD_HEIGHT = 3.125 * US.inch
    """Height of the rods above the playing surface."""
    DIAMETER = 0.62 * US.inch
    """Diameter of a rod."""

    HANDLE_LENGTH = 4.5 * US.inch
    """The whole handle, from the end of the rod in."""
    HANDLE_DIAMETER = 1.25 * US.inch
    """Diameter of a handle."""
    HANDLE_CAP_LENGTH = 0.5 * US.inch
    """The cap at the end of the handle, which is part of its length."""
    HANDLE_CAP_DIAMETER = 1.5 * US.inch
    """Diameter of the cap at the end of a handle."""


class BarDensity(float, Enum):
    ROD = 7850 * US["kg/m^3"]
    """Density of the rod."""
    HANDLE = 1200 * US["kg/m^3"]
    """Density of the handle."""
    FIGURE = 1050 * US["kg/m^3"]
    """Density of a figure."""


class BarFriction(float, Enum):
    SLIDE = 0.2 * US["N"]
    """Dry friction of the bar sliding along its bearings."""
    ROTATE = 0.002 * US["N*m"]
    """Dry friction of the bar turning in its bearings."""


class BarServo(float, Enum):
    """The position servos that move a bar, standing in for the player's hands."""

    SLIDE_KP = 500 * US["N/m"]
    """Position gain of the slide servo."""
    SLIDE_KV = 20 * US["N*s/m"]
    """Velocity gain of the slide servo."""
    ROTATE_KP = 1 * US["N*m/rad"]
    """Position gain of the rotation servo."""
    ROTATE_KV = 0.03 * US["N*m*s/rad"]
    """Velocity gain of the rotation servo."""
    DELAY = 100 * US.ms
    """How long after a command the servo acts on it, standing in for a player's reaction time."""


class Play(float, Enum):
    """How the controllers move the bars."""

    SWEEP_FRACTION = 0.8
    """How much of its travel each bar sweeps across, either way from center."""
    SWEEP_PERIOD = 1.5 * US.s
    """How long one sweep from side to side and back takes."""
    SWEEP_WAVELENGTH = 24 * US.inch
    """Bars this far apart along the table are a full sweep apart in phase, so the sweeps travel down the table."""
    READY_ANGLE = 80 * US.degree
    """How far back the feet are cocked, ready to strike, which is where every punch starts."""
    STRIKE_ANGLE = 55 * US.degree
    """How far forward the feet are swung."""
    SWING_SPEED = 12 * US["rad/s"]
    """The fastest the commanded angle turns, which sets how hard a punch can be."""
    SWING_PERIOD = 0.5 * US.s
    """One ready and strike, half of it each."""
    SLIDE_SPEED = 20 * US["inch/s"]
    """The fastest the commanded position moves along the bar, which is how quickly a player's hand can go from side to side."""
    LEAD = 0.2 * US.s
    """How far ahead the controllers look along the ball's motion, about how long a command takes to reach the ball."""
    AIM_MIN = 3 * US.degree
    """A shot that has to turn less than this goes straight, off the flat of the figure."""
    AIM_MAX = 35 * US.degree
    """The most a shot is turned toward the goal, since a ball taken on the very edge of a figure is only grazed."""
    ALIGN_TOLERANCE = 0.1 * US.inch
    """How close the bar must be to its place along its axis before a swing is let go, since the aim depends on it."""


class FigureDimension(float, Enum):
    HEIGHT = 4.3 * US.inch
    """From the feet to the top of the head."""
    WIDTH = 1.25 * US.inch
    """Along the bar."""
    THICKNESS = 1.3 * US.inch
    """Across the bar, in the direction the ball travels."""
    HEAD_DIAMETER = 1 * US.inch
    """Diameter of a figure's head."""
    CLEARANCE = 0.125 * US.inch
    """How far the feet hang above the playing surface."""
    WALL_GAP = 0.1 * US.inch
    """How far short of a side wall the outermost figure stops, so it never presses on the wall."""


class BallDimension(float, Enum):
    DIAMETER = 35 * US.mm
    """Diameter of the ball."""
    MASS = 27 * US.gram
    """Mass of the ball."""


class Side(StrEnum):
    BLACK = "black"
    """The black side."""
    YELLOW = "yellow"
    """The yellow side."""

    @property
    def color(self) -> mojo.utils.Color:
        match self:
            case Side.BLACK:
                return mojo.utils.Color.BLACK
            case Side.YELLOW:
                return mojo.utils.Color.AMBER_500

    @property
    def opponent(self) -> "Side":
        """The side across the table."""
        match self:
            case Side.BLACK:
                return Side.YELLOW
            case Side.YELLOW:
                return Side.BLACK

    @property
    def sign(self) -> int:
        """Which way this side's end and side wall lie along their axes, +1 for black and -1 for yellow."""
        match self:
            case Side.BLACK:
                return 1
            case Side.YELLOW:
                return -1


class BarPos(StrEnum):
    GOALIE = "goalie"
    """The bar in front of a side's own goal."""
    DEFENSE = "defense"
    """The bar ahead of the goalie's."""
    MIDFIELD = "midfield"
    """The bar at midfield."""
    FORWARD = "forward"
    """The bar nearest the other side's goal."""

    @property
    def n_figures(self) -> int:
        match self:
            case BarPos.GOALIE:
                return 3
            case BarPos.DEFENSE:
                return 2
            case BarPos.MIDFIELD:
                return 5
            case BarPos.FORWARD:
                return 3

    @property
    def length(self) -> float:
        match self:
            case BarPos.GOALIE:
                return 41.5 * US.inch
            case BarPos.DEFENSE:
                return 48.375 * US.inch
            case BarPos.MIDFIELD:
                return 38.875 * US.inch
            case BarPos.FORWARD:
                return 43.375 * US.inch

    @property
    def spacing(self) -> float:
        """Defines the center to center distance for figures on this bar."""
        match self:
            case BarPos.GOALIE:
                return 8.125 * US.inch
            case BarPos.DEFENSE:
                return 9.5 * US.inch
            case BarPos.MIDFIELD:
                return 4.75 * US.inch
            case BarPos.FORWARD:
                return 7.25 * US.inch

    @property
    def distance_to_centerfield(self) -> float:
        """How far this bar is from the centerfield line.

        A positive value means the bar is on that side's player (defensive zone).
        """
        match self:
            case BarPos.GOALIE:
                return (20 + 9 / 16) * US.inch
            case BarPos.DEFENSE:
                return (14 + 11 / 16) * US.inch
            case BarPos.MIDFIELD:
                return (2 + 15 / 16) * US.inch
            case BarPos.FORWARD:
                return -(8 + 13 / 16) * US.inch

    @property
    def travel(self) -> float:
        """How far this bar can slide either way from center, which stops its outermost figure just short of a side wall."""
        reach = (self.n_figures - 1) / 2 * self.spacing + FigureDimension.WIDTH / 2
        # the wall is centered on half the table's width, so its inner face is half its thickness closer
        wall = (TableDimension.WIDTH - TableDimension.THICKNESS) / 2
        return wall - reach - FigureDimension.WALL_GAP
