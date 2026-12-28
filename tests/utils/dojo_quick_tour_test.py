"""The quick tour of a Dojo page: its steps point at controls the page has, and only the machine running the Dojo is offered it or can turn the offer off."""

import json
import re
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import BaseModel, ConfigDict, TypeAdapter

from mujoco_mojo import settings as settings_module
from mujoco_mojo.settings import MujocoMojoSettings
from mujoco_mojo.utils.layers.dojo import shared
from mujoco_mojo.utils.layers.dojo.quick_tour import QuickTourPage, quick_tour
from mujoco_mojo.utils.layers.dojo.routers import quick_tour as tour_router
from mujoco_mojo.utils.sensai.tools.ui_map import area_of, elements, render_page

STEPS_FILE = Path(__file__).parents[2] / "frontend/src/lib/shell/quick-tours.json"


class Step(BaseModel):
    """One step as `STEPS_FILE` writes it, refusing a misspelled key."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    say: str
    area: str = ""
    press: str = ""
    if_shown: bool = False


TOURS = TypeAdapter(dict[QuickTourPage, list[Step]]).validate_json(
    STEPS_FILE.read_bytes()
)


@pytest.fixture
def global_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Settings of the test's own."""
    path = tmp_path / "config" / "settings.toml"
    monkeypatch.setattr(settings_module, "GLOBAL_SETTINGS_FILE", path)
    monkeypatch.chdir(tmp_path)
    for page in QuickTourPage:
        monkeypatch.delenv(f"MUJOCO_MOJO_DOJO__OFFER_{page.name}_TOUR", raising=False)
    return path


def client_at(host: str) -> Iterator[TestClient]:
    app = FastAPI()
    app.include_router(tour_router.router, prefix="/quick-tour")
    with TestClient(app, client=(host, 50000)) as client:
        yield client


@pytest.fixture
def local() -> Iterator[TestClient]:
    yield from client_at("127.0.0.1")


@pytest.fixture
def remote() -> Iterator[TestClient]:
    yield from client_at("10.0.0.7")


@pytest.mark.parametrize("page", list(QuickTourPage))
def test_every_step_is_a_control_of_the_page(page: QuickTourPage) -> None:
    found = elements(render_page(page.value))
    named = {
        (area_of(element), element.attributes.get("data-tour")) for element in found
    }
    # one button for each piece of data, such as `Settings of <signal>`
    items = {
        (area_of(element), element.attributes.get("data-tour-item"))
        for element in found
    }

    missing = [
        step.name
        for step in TOURS[page]
        if (step.area, step.name) not in named
        and (step.area, step.name.removesuffix(" (any)")) not in items
    ]

    assert missing == []


def test_every_page_with_a_tour_has_its_steps() -> None:
    assert set(TOURS) == set(QuickTourPage)
    assert all(TOURS.values())


@pytest.mark.parametrize("page", list(QuickTourPage))
def test_every_page_with_a_tour_has_its_setting(page: QuickTourPage) -> None:
    assert f"offer_{page.value}_tour" in type(MujocoMojoSettings().dojo).model_fields


def test_only_a_local_request_is_offered_the_tour(global_file: Path) -> None:
    assert quick_tour("trial_viewer", local=True)["offer"] is True
    assert quick_tour("trial_viewer", local=False)["offer"] is False


def test_the_card_tells_the_browser_the_page(global_file: Path) -> None:
    html = shared.templates.env.get_template("partials/_quick_tour.html").render(
        tour_page="trial_viewer"
    )

    found = re.search(r"x-data='mojoQuickTour\((.*)\)'", html)

    assert found is not None
    assert json.loads(found[1]) == {"page": "trial_viewer", "offer": False}


@pytest.mark.parametrize("body", [{"page": "trial_viewer"}, {"page": None}])
def test_an_answer_turns_the_offer_off(
    global_file: Path, local: TestClient, body: dict[str, str | None]
) -> None:
    response = local.post("/quick-tour", json=body)

    assert response.status_code == 204
    assert MujocoMojoSettings().dojo.offer_trial_viewer_tour is False
    assert quick_tour("trial_viewer", local=True)["offer"] is False


def test_another_machine_cannot_write_the_settings(
    global_file: Path, remote: TestClient
) -> None:
    response = remote.post("/quick-tour", json={"page": "trial_viewer"})

    assert response.status_code == 403
    assert not global_file.exists()


def test_an_unknown_page_is_refused(global_file: Path, local: TestClient) -> None:
    assert local.post("/quick-tour", json={"page": "nowhere"}).status_code == 422
    assert not global_file.exists()
