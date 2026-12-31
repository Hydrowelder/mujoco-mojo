# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""Whether to offer each Dojo page's quick tour. The steps are the browser's, in `frontend/src/lib/shell/quick-tours.json`."""

from __future__ import annotations

from enum import StrEnum
from typing import Any

from mujoco_mojo.settings import MujocoMojoSettings


class QuickTourPage(StrEnum):
    """A page with a quick tour."""

    MONITOR = "monitor"
    """The progress of the running job."""

    MOSAIC = "mosaic"
    """Every trial of the job and what they say about it."""

    TRIAL_VIEWER = "trial_viewer"
    """One trial's plots, video and logs."""

    SIGNAL_LAB = "signal_lab"
    """The node editor over the trial viewer, offered once it is open."""

    @property
    def setting(self) -> str:
        """The setting that says whether to offer this page's tour."""
        return f"dojo.offer_{self.value}_tour"


def quick_tour(page: str, local: bool) -> dict[str, Any]:
    """What the page's template hands to the browser.

    Args:
        page: The page's `QuickTourPage` value.
        local: Whether the request is from the machine running the Dojo, the only one that is offered the tour.

    Returns:
        The page and whether to offer its tour.

    """
    tour = QuickTourPage(page)
    offered = getattr(MujocoMojoSettings().dojo, f"offer_{tour.value}_tour")
    return {"page": tour.value, "offer": local and bool(offered)}
