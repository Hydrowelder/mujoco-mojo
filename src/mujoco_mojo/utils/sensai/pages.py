# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""The Dojo page a chat message was sent from, and what the agents are told about it, so that a question about "this page" can be answered."""

from pydantic import BaseModel, ConfigDict


class DojoPage(BaseModel):
    """One page of the Dojo."""

    model_config = ConfigDict(frozen=True)

    title: str
    """The name the page's header and sidebar show."""

    about: str
    """What the page is for, in a sentence."""

    guides: tuple[str, ...]
    """The docs pages that describe it, by their path under `docs/`, the first being the one to read first."""


FRAME_GUIDE = "user-guides/features/dojo/dojo.md"
"""The page frame (header, sidebar, settings, What's Changed) that every Dojo page shares."""

DOJO_PAGES: dict[str, DojoPage] = {
    "monitor": DojoPage(
        title="Monitor",
        about="It shows a job live: the overall progress, the timeline, the statistics of the trials and the lists of the ones that succeeded, failed a requirement or errored.",
        guides=("user-guides/features/dojo/monitor.md", FRAME_GUIDE),
    ),
    "mosaic": DojoPage(
        title="Mosaic",
        about="It lists the job's trials as tiles to open, and holds the requirements, the statistics, the correlations and the input distributions of the whole job.",
        guides=("user-guides/features/dojo/mosaic.md", FRAME_GUIDE),
    ),
    "trial_viewer": DojoPage(
        title="Trial Viewer",
        about="It shows one trial: a plot of its signals, which the selection ribbon and the sidebar tools change, with its animation, input distributions, execution steps and logs below, and the Signal Lab, which opens from the plot.",
        guides=(
            "user-guides/features/dojo/mosaic.md",
            "user-guides/features/dojo/trial-details.md",
            "user-guides/features/dojo/signal-lab.md",
            FRAME_GUIDE,
        ),
    ),
    "morph": DojoPage(
        title="Morph",
        about="It shows an optimization study, which only an optimization job has.",
        guides=("user-guides/features/dojo/morph.md", FRAME_GUIDE),
    ),
}


def page_note(key: str | None) -> str | None:
    """What an agent is told about the page the user is on, or `None` when the message did not say or the page is not one the Dojo has."""
    page = DOJO_PAGES.get(key) if key else None
    if page is None:
        return None
    guides = ", ".join(f"`{path}`" for path in page.guides)
    return (
        f"The user is on the Dojo's {page.title} page. {page.about} "
        f'"This page", "here" and a feature, button or section the user names without saying where all mean this page. '
        f"Its guides are {guides}. The docs agent cannot see the dashboard, so a request to it about the page names the page and all of these paths."
    )
