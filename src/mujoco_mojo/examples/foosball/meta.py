from enum import Enum, StrEnum

import mujoco_mojo as mojo

__all__ = ["US"]

US = mojo.UnitSystem.si()


class TableDimension(float, Enum):
    LENGTH = 48 * US.inch
    WIDTH = 27 * US.inch
    HEIGHT = 4.25 * US.inch
    THICKNESS = 3 / 4 * US.inch

    GOAL_WIDTH = 8.375 * US.inch
    GOAL_HEIGHT = 3 * US.inch

    INNER_GOAL_BOX_DEPTH = 5 * US.inch
    OUTER_GOAL_BOX_WIDTH = 16 * US.inch
    OUTER_GOAL_BOX_DEPTH = 10 * US.inch

    LINE_WIDTH = 0.5 * US.inch
    DOT_DIAMETER = 0.5 * US.inch
    CENTER_DOT_DIAMETER = 1 * US.inch


assert TableDimension.HEIGHT > TableDimension.GOAL_HEIGHT


class BarDimension(float, Enum):
    ROD_HEIGHT = 3.125 * US.inch
    DIAMETER = 0.62 * US.inch

    HANDLE_LENGTH = 4.5 * US.inch
    """The whole handle, from the end of the rod in."""
    HANDLE_DIAMETER = 1.25 * US.inch
    HANDLE_CAP_LENGTH = 0.5 * US.inch
    """The cap at the end of the handle, which is part of its length."""
    HANDLE_CAP_DIAMETER = 1.5 * US.inch


class BarDensity(float, Enum):
    ROD = 7850 * US["kg/m^3"]
    HANDLE = 1200 * US["kg/m^3"]
    FIGURE = 1050 * US["kg/m^3"]


class BarFriction(float, Enum):
    SLIDE = 0.2 * US["N"]
    """Dry friction of the bar sliding along its bearings."""
    ROTATE = 0.002 * US["N*m"]
    """Dry friction of the bar turning in its bearings."""


class FigureDimension(float, Enum):
    HEIGHT = 4.3 * US.inch
    """From the feet to the top of the head."""
    WIDTH = 1.25 * US.inch
    """Along the bar."""
    THICKNESS = 1.3 * US.inch
    """Across the bar, in the direction the ball travels."""
    HEAD_DIAMETER = 1 * US.inch
    CLEARANCE = 0.125 * US.inch
    """How far the feet hang above the playing surface."""


class BallDimension(float, Enum):
    DIAMETER = 35 * US.mm
    MASS = 27 * US.gram


class Side(StrEnum):
    BLACK = "black"
    YELLOW = "yellow"

    @property
    def color(self) -> mojo.utils.Color:
        match self:
            case Side.BLACK:
                return mojo.utils.Color.BLACK
            case Side.YELLOW:
                return mojo.utils.Color.AMBER_500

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
    DEFENSE = "defense"
    MIDFIELD = "midfield"
    FORWARD = "forward"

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
        """
        Defines the center to center distance for figures on this bar.
        """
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
        """
        How far this bar is from the centerfield line.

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
