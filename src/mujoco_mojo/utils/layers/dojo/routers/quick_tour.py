# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""Saves the answer to the offer of a page's quick tour (`dojo/quick_tour.py`)."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request, status
from pydantic import BaseModel

from mujoco_mojo.meta import home_relative
from mujoco_mojo.settings import MujocoMojoSettings

from .. import demo_job, shared
from ..quick_tour import QuickTourPage

router = APIRouter()


class TourAnswer(BaseModel):
    """Which tours not to offer again."""

    page: QuickTourPage | None = None
    """The page whose tour was taken, or None for every page."""


class Demo(BaseModel):
    """What the browser needs to show a tour on the demo job."""

    ready: bool
    """Whether the demo has run. When not, it is being run, and is to be asked for again."""

    cookie: str = ""
    """The cookie the browser sets to `1` to be served the demo, and removes to leave it."""

    trial: str = ""
    """The folder name of the demo's first trial, the one with a video."""


def _require_local(request: Request, detail: str) -> None:
    if not shared.is_localhost(request):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=detail)


@router.post("", status_code=status.HTTP_204_NO_CONTENT)
def stop_offering(answer: TourAnswer, request: Request) -> None:
    """Turns offers off in the global settings, for the machine running the Dojo only."""
    _require_local(
        request, "Settings can only be changed from the machine running Dojo."
    )
    pages = list(QuickTourPage) if answer.page is None else [answer.page]
    for page in pages:
        MujocoMojoSettings.set_global_value(page.setting, False)


@router.post("/demo")
def open_demo(request: Request) -> Demo:
    """Has the demo loaded for a tour, running it first when it has not been."""
    _require_local(request, "Tours can only be taken on the machine running the Dojo.")
    if not demo_job.is_ready():
        if demo_job.take_failure():
            log = home_relative(demo_job.workdir().parent)
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"The demo failed to run. See the logs in {log}",
            )
        demo_job.start_building()
        return Demo(ready=False)
    if shared.DEMO_JOB is None:
        shared.DEMO_JOB = demo_job.load()
    return Demo(
        ready=True,
        cookie=shared.demo_cookie(request),
        trial=shared.DEMO_JOB.trial_num_to_path(0).name,
    )
