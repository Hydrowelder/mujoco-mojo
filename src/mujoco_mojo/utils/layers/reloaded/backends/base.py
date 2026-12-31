# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""What a viewer backend has to provide and may ask of Reloaded."""

from collections.abc import Callable
from contextlib import AbstractContextManager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol

from mujoco_mojo.mj_state import MjState
from mujoco_mojo.visualization import ArrowConfig, LineConfig

if TYPE_CHECKING:
    from ..controller import ControllerStatus

__all__ = ["ConnectionInfo", "OnReloadCallback", "ViewerBackend", "ViewerControls"]


class OnReloadCallback(Protocol):
    """Called with the model once it has been generated, so a viewer can show it."""

    def __call__(self, state: MjState) -> Any:
        """Called with the state of a newly built model."""
        ...


class ViewerControls(Protocol):
    """What a viewer's own buttons can ask of Reloaded. The controller implements it, so a button and the same word typed in the terminal do the same thing."""

    @property
    def paused(self) -> bool:
        """Whether the run in progress is being held."""
        ...

    @property
    def speed(self) -> float:
        """The playback speed: a multiple of real time, 0 for stepping by hand, or `inf`."""
        ...

    @property
    def position(self) -> tuple[float, int]:
        """The simulation time and step count of the run in progress, or where the last run ended."""
        ...

    @property
    def has_runtime(self) -> bool:
        """Whether `run` has a runtime to run, or only generates."""
        ...

    def status(self) -> "ControllerStatus":
        """The state of the controller."""
        ...

    def submit(self, text: str) -> None:
        """Handles `text` as if it were typed in the terminal."""
        ...

    def pause(self) -> None:
        """Pauses the run."""
        ...

    def resume(self) -> None:
        """Resumes the run."""
        ...

    def step(self, arg: str = "") -> None:
        """Steps a paused run."""
        ...

    def set_speed(self, arg: str) -> None:
        """Sets the playback speed."""
        ...

    def rerun(self) -> None:
        """Runs the last command again, if nothing is running."""
        ...


@dataclass(frozen=True)
class ConnectionInfo:
    """How to reach a browser based viewer, shown in the Reloaded terminal UI."""

    url: str
    """Address to open in a browser on the machine running Reloaded."""

    tunnel_command: str | None = None
    """Command to run on a local machine to forward the viewer's port, when Reloaded is on a remote host."""

    warning: str | None = None
    """Standing caution about the viewer, e.g. that it listens on every network interface without authentication."""


class ViewerBackend(Protocol):
    """What Reloaded needs from a viewer.

    A backend only shows state. It never owns the command loop, so the terminal UI and the unit tests can drive every backend the same way.
    """

    def attach(self, controls: ViewerControls) -> None:
        """Hands the viewer what its own buttons may ask for. Called once, before `start`."""
        ...

    def start(self, state: MjState) -> None:
        """Opens the viewer on the initial model."""
        ...

    def close(self) -> None:
        """Shuts the viewer down and releases its resources."""
        ...

    def is_running(self) -> bool:
        """Whether the viewer is still alive, e.g. its window has not been closed."""
        ...

    @property
    def failure(self) -> str | None:
        """Why the viewer stopped when it was not the user closing it, or `None`."""
        ...

    def on_reload(self, state: MjState) -> None:
        """Shows a new or refreshed model. Called once the model is generated and again after a run finishes."""
        ...

    def sync_hook(
        self, state: MjState, arrows: list[ArrowConfig], lines: list[LineConfig]
    ) -> None:
        """Pushes the current physics state and overlays to the viewer. Called by the `RuntimeManager` after every step."""
        ...

    @property
    def viewer_lock(self) -> Callable[[], AbstractContextManager[Any]] | None:
        """Lock the `RuntimeManager` holds while mutating model and data, or `None` if the viewer works on its own copy."""
        ...

    def pump(self) -> None:
        """Keeps the viewer responsive while no run is stepping physics, i.e. while idle or paused."""
        ...

    def connection_info(self) -> ConnectionInfo | None:
        """How to reach the viewer from a browser, or `None` for a native window."""
        ...
