# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""MuJoCo's passive viewer as a backend."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import AbstractContextManager
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from mujoco_mojo.mj_state import MjState
from mujoco_mojo.visualization import ArrowConfig, LineConfig

from .base import ConnectionInfo, ViewerControls

if TYPE_CHECKING:
    import mujoco.viewer

__all__ = ["OpenGLBackend"]


@dataclass(eq=False)
class OpenGLBackend:
    """The classic MuJoCo viewer (`mujoco.viewer.launch_passive`): a native window drawn with OpenGL.

    It needs a display, so over SSH it needs X11 forwarding. The viewer reads the model and data from its own thread, which is why the `RuntimeManager` holds `viewer_lock` while it steps physics.
    """

    xml_path: Callable[[], Path]
    """Gives the file the current model was written to, which the viewer shows in its title and reloads from."""
    _viewer: mujoco.viewer.Handle | None = field(default=None, init=False, repr=False)

    def attach(self, controls: ViewerControls) -> None:
        """Does nothing, since this viewer has no buttons of its own."""
        # the classic viewer has no buttons of its own for pausing or stepping
        pass

    @property
    def failure(self) -> str | None:
        """Why the viewer failed, which it does not report."""
        return None

    def start(self, state: MjState) -> None:
        """Opens the viewer on the model."""
        import mujoco.viewer

        self._viewer = mujoco.viewer.launch_passive(state.model, state.data)
        self.on_reload(state)

    def close(self) -> None:
        """Closes the viewer."""
        if self._viewer is not None:
            self._viewer.close()
            self._viewer = None

    def is_running(self) -> bool:
        """Whether the viewer is open."""
        return self._viewer is not None and self._viewer.is_running()

    def on_reload(self, state: MjState) -> None:
        """Shows a newly built model."""
        viewer = self._viewer
        if viewer is None:
            raise RuntimeError("The viewer is not open")
        sim = viewer._get_sim()
        if sim:
            if viewer.user_scn and state.data.time <= 0.0:
                # ensure the custom visual layer is wiped on every model reload
                with viewer.lock():
                    viewer.user_scn.ngeom = 0
            sim.load(state.model, state.data, str(self.xml_path()))
            viewer.sync()

    def sync_hook(
        self, state: MjState, arrows: list[ArrowConfig], lines: list[LineConfig]
    ) -> None:
        """Draws a step's arrows and lines and syncs the viewer."""
        viewer = self._viewer
        if viewer is None or not viewer.user_scn:
            raise RuntimeError("The viewer is not open")
        # the viewer's GUI thread reads user_scn while rendering, so edits
        # must happen under the viewer lock. viewer.sync() locks internally,
        # so it stays outside to avoid nesting
        with viewer.lock():
            viewer.user_scn.ngeom = 0

            for arrow in arrows:
                arrow.draw_in_scene(mj_model=state.model, scene=viewer.user_scn)

            for line in lines:
                line.draw_in_scene(scene=viewer.user_scn)

        viewer.sync()

    @property
    def viewer_lock(self) -> Callable[[], AbstractContextManager[Any]] | None:
        """The lock that guards the viewer's data."""
        # the viewer's GUI thread reads model/data under this lock (e.g. the
        # sensor/profiler panels), so physics stepping must hold it too
        return None if self._viewer is None else self._viewer.lock

    def pump(self) -> None:
        """Does nothing, since this viewer redraws on its own."""
        # the viewer runs its own thread, so there is nothing to keep alive
        pass

    def connection_info(self) -> ConnectionInfo | None:
        """How to reach the viewer from elsewhere, which is not possible."""
        return None
