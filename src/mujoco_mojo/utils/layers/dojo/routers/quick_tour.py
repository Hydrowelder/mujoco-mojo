"""Saves the answer to the offer of a page's quick tour (`dojo/quick_tour.py`)."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request, status
from pydantic import BaseModel

from mujoco_mojo.settings import MujocoMojoSettings

from .. import shared
from ..quick_tour import QuickTourPage

router = APIRouter()


class TourAnswer(BaseModel):
    """Which tours not to offer again."""

    page: QuickTourPage | None = None
    """The page whose tour was taken, or None for every page."""


@router.post("", status_code=status.HTTP_204_NO_CONTENT)
def stop_offering(answer: TourAnswer, request: Request) -> None:
    """Turns offers off in the global settings, for the machine running the Dojo only."""
    if not shared.is_localhost(request):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Settings can only be changed from the machine running Dojo.",
        )
    pages = list(QuickTourPage) if answer.page is None else [answer.page]
    for page in pages:
        MujocoMojoSettings.set_global_value(page.setting, False)
