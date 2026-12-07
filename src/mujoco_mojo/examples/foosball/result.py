from pydantic import BaseModel

from .meta import Side


class Result(BaseModel):
    """How the game stands, which the runtime keeps up to date and the video's labels read."""

    status: str = "ball in play"
    scored_on: Side | None = None
    """The side whose goal the ball went into, once it has."""

    @property
    def in_play(self) -> bool:
        """Whether the game is still going."""
        return self.status == "ball in play"
