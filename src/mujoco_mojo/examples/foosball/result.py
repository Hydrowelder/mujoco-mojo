# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""The score of a game."""

from pydantic import BaseModel, Field

from .meta import Side

CONCEDED_POINTS = 2.0
"""What a goal against costs, against the one point a goal for earns. A net that leaves its own goal open should lose more than a cautious one gains."""

SPEED_BONUS = 0.5
"""How much more a goal is worth, for or against, the moment the game starts than at its end. Scaling both ways means a net cannot do better by losing early."""

SHOT_POINTS = 0.5
"""What a ball sent the length of the table at a goal is worth, in the same points as a goal. Kept under a goal's, so that shots guide the search without standing in for scoring."""

OWN_SHOT_POINTS = 1.0
"""What a ball sent the length of the table at a side's own goal costs it. More than a shot earns, so that a net which leaves its goal open for a shot that is stopped short still pays for it, and learns to cover the goal before a goal is ever scored on it."""


class Result(BaseModel):
    """How the game stands, which the runtime keeps up to date and the video's labels read."""

    status: str = "ball in play"
    """What the video's label says about the game."""
    scored_on: Side | None = None
    """The side whose goal the ball went into, once it has."""

    goal_time: float | None = None
    """When that happened."""

    length: float = 1.0
    """How long the game may go, which the speed of a goal is measured against."""

    mean_x: float = 0.0
    """Where the ball was on average while in play, from -1 at yellow's end to 1 at black's."""

    shots_at: dict[Side, float] = Field(
        default_factory=lambda: {side: 0.0 for side in Side}
    )
    """For each side's goal, how far the ball traveled toward it while headed for its mouth, in table lengths."""

    def goals_for(self, side: Side) -> float:
        """1 when `side` scored, else 0."""
        return float(self.scored_on is side.opponent)

    def goals_against(self, side: Side) -> float:
        """1 when `side` was scored on, else 0."""
        return float(self.scored_on is side)

    def territory_for(self, side: Side) -> float:
        """How far toward the opponent's end the ball was on average while in play, from -1 at `side`'s own end to 1 at the opponent's."""
        # a side's own end is toward its sign
        return -side.sign * self.mean_x

    def score_for(self, side: Side) -> float:
        """How the game went for `side`: a goal for it earns a point and one against costs `CONCEDED_POINTS`, either more the sooner it comes, plus how far the ball was sent at the other goal against how far it was sent at its own, so that a game without a goal still says which way is better. Where the ball spent its time is left out, since a side that keeps the ball at the other end and then concedes a long shot has not played well."""
        goal = 0.0
        if self.scored_on is not None:
            goal = -CONCEDED_POINTS if self.scored_on is side else 1.0
            if self.goal_time is not None:
                late = min(1.0, max(0.0, self.goal_time / self.length))
                goal *= 1.0 + SPEED_BONUS * (1.0 - late)
        shots = (
            SHOT_POINTS * self.shots_at[side.opponent]
            - OWN_SHOT_POINTS * self.shots_at[side]
        )
        return goal + shots

    @property
    def in_play(self) -> bool:
        """Whether the game is still going."""
        return self.status == "ball in play"
