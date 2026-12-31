# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""Tests of `scripts/dojo_compare.py`, the page that compares two sets of the Dojo screenshots. It writes into the docs, so what it matches with what, and whom it listens to, matter."""

import importlib
import io
import re
import time
from pathlib import Path
from types import ModuleType

import pytest
from fastapi.testclient import TestClient
from PIL import Image

pytest.importorskip("playwright.sync_api")

SCRIPTS = Path(__file__).parents[2] / "scripts"
SHOT = "mosaic/versus"
FROM_PAGE = {"X-Dojo-Compare": "1"}


@pytest.fixture(scope="module")
def app() -> ModuleType:
    """The script as a module."""
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(SCRIPTS))
        return importlib.import_module("dojo_compare")


@pytest.fixture
def library(app: ModuleType, tmp_path: Path) -> object:
    (tmp_path / "docs" / "guides").mkdir(parents=True)
    return app.Library(
        root=tmp_path, assets=tmp_path / "docs" / "assets", runs=tmp_path / "runs"
    )


def drawn(shade: int, kind: str = "WEBP") -> bytes:
    """A plain picture of one shade of gray."""
    out = io.BytesIO()
    image = Image.new("RGB", (40, 30), (shade, shade, shade))
    image.save(out, kind, **({"lossless": True} if kind == "WEBP" else {}))
    return out.getvalue()


def put(folder: Path, theme: str, picture: bytes, shot: str = SHOT) -> Path:
    guide, _, stem = shot.partition("/")
    file = folder / guide / theme / f"{stem}.webp"
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_bytes(picture)
    return file


def client(app: ModuleType, library: object, **options: object) -> TestClient:
    return TestClient(app.create_app(library, **options), base_url="http://127.0.0.1")


def figure(link: str, theme: str = "light") -> str:
    return f"![Versus mode]({link}#only-{theme}){{ width='85%' }}\n"


def test_a_renamed_picture_is_found_by_what_its_figure_says(
    app: ModuleType, library: object, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    page = tmp_path / "docs" / "guides" / "mosaic.md"
    page.write_text(figure("../assets/user-guides/mosaic/light/versus.webp"))
    old_page = figure("../assets/user-guides/light-old-name.jpg")
    old_file = tmp_path / "docs" / "assets" / "user-guides" / "light-old-name.jpg"
    held = {page: old_page.encode(), old_file: b"the old picture"}
    monkeypatch.setattr(app.shots, "committed", lambda file, rev: held.get(file))

    assert app.commit_files(library, "v1") == {(SHOT, "light"): old_file}
    assert app.reader(library, "commit:v1")(SHOT, "light") == b"the old picture"
    assert app.reader(library, "commit:v1")(SHOT, "dark") is None


def test_a_commit_with_no_pictures_is_refused(
    app: ModuleType, library: object, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(app.shots, "committed", lambda file, rev: None)

    with pytest.raises(app.SetError, match="no pictures"):
        app.reader(library, "commit:nowhere")


@pytest.mark.parametrize("name", ["run:..", "run:a/b", "run:", "somewhere", "commit:"])
def test_a_set_that_is_not_one_is_refused(
    app: ModuleType, library: object, name: str
) -> None:
    with pytest.raises(app.SetError):
        app.reader(library, name)


def test_two_sets_are_compared_pixel_by_pixel(
    app: ModuleType, library: object, tmp_path: Path
) -> None:
    put(tmp_path / "runs" / "before", "light", drawn(100))
    put(tmp_path / "runs" / "before", "dark", drawn(100))
    put(tmp_path / "docs" / "assets", "light", drawn(112))
    put(tmp_path / "docs" / "assets", "dark", drawn(100))
    put(tmp_path / "docs" / "assets", "light", drawn(100), "mosaic/share")

    answer = client(app, library).get("/api/compare?a=run:before&b=docs")
    pairs = {(p["shot"], p["theme"]): p for p in answer.json()}

    assert pairs[SHOT, "light"]["levels"][12] == 40 * 30
    # the same file needs no counting, and a shot only one set has says which lacks it
    assert pairs[SHOT, "dark"]["levels"] == []
    assert pairs["mosaic/share", "light"]["missing"] == "a"
    assert len(pairs) == 3


def test_a_jpeg_is_compared_with_the_other_side_saved_the_same_way(
    app: ModuleType,
) -> None:
    """Else what saving as a JPEG loses would count as a change."""
    noisy = io.BytesIO()
    Image.effect_noise((64, 64), 60).convert("RGB").save(noisy, "PNG")
    lossless = noisy.getvalue()

    old, new = app.comparable(app.as_jpeg(lossless), lossless)

    assert app.shots.change_levels(new, old).histogram()[0] == 64 * 64


def test_the_picture_of_a_change_follows_the_tolerance(
    app: ModuleType, library: object, tmp_path: Path
) -> None:
    put(tmp_path / "runs" / "before", "light", drawn(100))
    put(tmp_path / "docs" / "assets", "light", drawn(112))
    page = client(app, library)
    query = f"/api/diff?a=run:before&b=docs&shot={SHOT}&theme=light&tolerance="

    for tolerance, blank in ((8, False), (16, True)):
        answer = page.get(f"{query}{tolerance}")
        with Image.open(io.BytesIO(answer.content)) as picture:
            assert (picture.getbbox() is None) is blank


def test_a_run_is_saved_from_the_docs_and_put_back(
    app: ModuleType, library: object, tmp_path: Path
) -> None:
    in_docs = put(tmp_path / "docs" / "assets", "light", drawn(100))
    page = client(app, library)

    assert page.post("/api/save", json={"run": "a"}, headers=FROM_PAGE).is_success
    in_docs.write_bytes(drawn(200))
    used = page.post(
        "/api/use", json={"source": "run:a", "shot": SHOT}, headers=FROM_PAGE
    )

    assert used.is_success
    assert in_docs.read_bytes() == drawn(100)
    # a second run of the same name would mix the two
    again = page.post("/api/save", json={"run": "a"}, headers=FROM_PAGE)
    assert again.status_code == 400


def test_a_jpeg_put_in_the_docs_becomes_a_webp(
    app: ModuleType, library: object, tmp_path: Path
) -> None:
    put(tmp_path / "runs" / "old", "light", drawn(100, "JPEG"))

    app.use_in_docs(library, "run:old", SHOT)

    with Image.open(tmp_path / "docs/assets/mosaic/light/versus.webp") as picture:
        assert picture.format == "WEBP"


def test_a_shot_is_taken_again_into_a_set(
    app: ModuleType, library: object, tmp_path: Path
) -> None:
    calls: list[tuple[str | None, Path]] = []

    def take(shot: str | None, out: Path) -> list[str]:
        calls.append((shot, out))
        return ["mosaic/versus: boom"]

    page = client(app, library, take=take)
    started = page.post(
        "/api/take", json={"into": "docs", "shot": SHOT}, headers=FROM_PAGE
    )
    assert started.is_success
    for _ in range(100):
        job = page.get("/api/job").json()
        if not job["running"]:
            break
        time.sleep(0.05)

    assert calls == [(SHOT, tmp_path / "docs" / "assets")]
    assert job["failures"] == ["mosaic/versus: boom"]


@pytest.mark.parametrize(
    "request_body",
    [
        {"into": "commit:HEAD", "shot": SHOT},
        {"into": "docs", "shot": "no/such"},
        # every shot at once would rewrite every picture in the docs
        {"into": "docs"},
    ],
)
def test_what_cannot_be_taken_is_refused(
    app: ModuleType, library: object, request_body: dict[str, str]
) -> None:
    calls: list[object] = []
    page = client(app, library, take=lambda *args: calls.append(args) or [])

    answer = page.post("/api/take", json=request_body, headers=FROM_PAGE)

    assert answer.status_code == 400
    assert not calls


@pytest.mark.parametrize("route", ["/api/take", "/api/save", "/api/use"])
def test_another_site_can_change_nothing(
    app: ModuleType, library: object, tmp_path: Path, route: str
) -> None:
    body = {"into": "docs", "shot": SHOT, "run": "x", "source": "run:x"}

    assert client(app, library).post(route, json=body).status_code == 403
    assert not (tmp_path / "runs").exists()


def test_only_this_machines_own_names_are_answered(
    app: ModuleType, library: object
) -> None:
    page = TestClient(app.create_app(library), base_url="http://elsewhere.example")

    assert page.get("/api/sets").status_code == 400


def test_the_graph_is_given_the_states_of_every_shot(
    app: ModuleType, library: object
) -> None:
    found = client(app, library).get("/api/sets").json()
    states = {shot["name"]: shot["states"] for shot in found["shots"]}

    assert states[SHOT] == [step.name for step in app.shots.SHOTS[SHOT].states]
    assert all(name in found["states"] for path in states.values() for name in path)


def test_a_pair_is_told_apart_once_either_picture_changes(app: ModuleType) -> None:
    def seen(first: int, second: int) -> str:
        pair = app.compare_pair(
            lambda *_: drawn(first), lambda *_: drawn(second), SHOT, "light"
        )
        return str(pair.seen)

    once, again = seen(10, 20), seen(10, 20)

    assert once == again
    assert len({once, seen(30, 20), seen(10, 30), seen(20, 10)}) == 4


def test_the_page_is_served(app: ModuleType, library: object) -> None:
    assert "Dojo screenshot compare" in client(app, library).get("/").text


def test_the_page_starts_at_the_limits_the_screenshot_script_uses(
    app: ModuleType, library: object
) -> None:
    text = client(app, library).get("/").text
    starts = dict(re.findall(r'<input id="(tolerance|pixels)"[^>]*value="(\d+)"', text))

    assert starts == {
        "tolerance": str(app.shots.PIXEL_TOLERANCE),
        "pixels": str(app.shots.CHANGED_PIXELS),
    }
