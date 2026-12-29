"""The quick tour of a Dojo page: its steps point at controls the page has, and only the machine running the Dojo is offered it or can turn the offer off."""

import json
import re
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

from mujoco_mojo import settings as settings_module
from mujoco_mojo.settings import MujocoMojoSettings
from mujoco_mojo.utils.layers.dojo import shared
from mujoco_mojo.utils.layers.dojo.quick_tour import QuickTourPage, quick_tour
from mujoco_mojo.utils.layers.dojo.routers import quick_tour as tour_router
from mujoco_mojo.utils.sensai.tools.ui_map import (
    TEMPLATES,
    Element,
    area_of,
    elements,
    render_page,
)

FRONTEND = Path(__file__).parents[2] / "frontend/src"
STEPS_FILE = FRONTEND / "lib/shell/quick-tours.json"
# a press on what a script draws, which is looked for in that script
BUILT = {".lab-pick": FRONTEND / "lib/lab/editor/view.ts"}


class Step(BaseModel):
    """One step as `STEPS_FILE` writes it, refusing a misspelled key."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    title: str = Field(min_length=1)
    name: str
    say: str
    area: str = ""
    press: str = ""
    if_shown: bool = False


class Tour(BaseModel):
    """One page's tour as `STEPS_FILE` writes it."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    title: str
    about: str
    covers: list[str] = Field(min_length=1)
    steps: list[Step] = Field(min_length=1)


TOURS = TypeAdapter(dict[QuickTourPage, Tour]).validate_json(STEPS_FILE.read_bytes())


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


def controls_of(page: QuickTourPage) -> list[Element]:
    """What a tour can point at: the page's content and what is around every page. The Signal Lab's is part of the trial viewer."""
    shown = QuickTourPage.TRIAL_VIEWER if page is QuickTourPage.SIGNAL_LAB else page
    found = elements(render_page(shown.value))
    for around in (
        "base.html",
        "partials/_toc.html",
        "partials/_settings_panel.html",
        "partials/_changelog_modal.html",
        "partials/_sensai.html",
    ):
        found += elements((TEMPLATES / around).read_text(encoding="utf-8"))
    return found


def area(element: Element) -> str:
    """The area of an element as the browser says it (`controlArea`), the header and footer included."""
    tags = {part.tag for part in element.parents}
    frame = "Header" if "header" in tags else "Footer" if "footer" in tags else ""
    return area_of(element) or frame


@pytest.mark.parametrize("page", list(QuickTourPage))
def test_every_step_is_a_control_of_the_page(page: QuickTourPage) -> None:
    found = controls_of(page)
    named = {(area(element), element.attributes.get("data-tour")) for element in found}
    # one button for each piece of data, such as `Settings of <signal>`
    items = {
        (area(element), element.attributes.get("data-tour-item")) for element in found
    }

    missing = [
        step.name
        for step in TOURS[page].steps
        if (step.area, step.name) not in named
        and (step.area, step.name.removesuffix(" (any)")) not in items
    ]

    assert missing == []


def matches(element: Element, selector: str) -> bool:
    """Whether `element` matches `selector`, for the forms the steps use: a tag or `*`, `.class`, and `[name=value]`, with spaces between."""
    above = list(element.parents)
    for at, part in enumerate(reversed(selector.split())):
        parsed = re.fullmatch(r"(\*|[a-z]+)?((?:\.[\w-]+|\[[\w-]+=[\w-]+\])*)", part)
        assert parsed, f"teach this test the selector {selector!r}"
        tag, rest = parsed[1], parsed[2]
        classes = re.findall(r"\.([\w-]+)", rest)
        attributes = re.findall(r"\[([\w-]+)=([\w-]+)\]", rest)

        def fits(other: Element) -> bool:
            return (
                tag in {None, "*", other.tag}
                and set(classes) <= set(other.attributes.get("class", "").split())
                and all(other.attributes.get(n) == v for n, v in attributes)
            )

        if at == 0:
            if not fits(element):
                return False
        else:
            while above and not fits(above[-1]):
                above.pop()
            if not above:
                return False
            above.pop()
    return True


@pytest.mark.parametrize("page", list(QuickTourPage))
def test_every_press_is_something_in_the_control_or_its_menu(
    page: QuickTourPage,
) -> None:
    found = controls_of(page)

    def pressable(step: Step) -> bool:
        if script := BUILT.get(step.press):
            return step.press.removeprefix(".") in script.read_text(encoding="utf-8")
        controls = [
            element
            for element in found
            if area(element) == step.area
            and (
                element.attributes.get("data-tour") == step.name
                or element.attributes.get("data-tour-item")
                == step.name.removesuffix(" (any)")
            )
        ]
        for element in found:
            around = (*element.parents, element)
            inside = any(part is control for part in around for control in controls)
            in_menu = any(
                step.name
                in (
                    part.attributes.get("data-tour-list"),
                    part.attributes.get("data-tour-opener"),
                )
                for part in around
            )
            if (inside or in_menu) and matches(element, step.press):
                return True
        return False

    assert [s.name for s in TOURS[page].steps if s.press and not pressable(s)] == []


def test_every_page_with_a_tour_has_its_steps() -> None:
    assert set(TOURS) == set(QuickTourPage)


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
