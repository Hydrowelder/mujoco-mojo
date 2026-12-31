# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for moving saved labs between folders (`dojo/lab_move.py` and its route)."""

import json
from pathlib import Path
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from mujoco_mojo.utils.layers.dojo import lab_move
from mujoco_mojo.utils.layers.dojo.routers import mosaic


def reading(column: str) -> dict[str, Any]:
    """A lab whose one Signal In reads `column`."""
    node = {"id": 1, "type": "Signal/signal_in", "properties": {"column": column}}
    return {"nodes": [node], "links": []}


def save(folder: Path, name: str, value: dict[str, Any]) -> None:
    path = folder / f"{name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def load(folder: Path, name: str) -> Any:
    return json.loads((folder / f"{name}.json").read_text(encoding="utf-8"))


@pytest.fixture
def labs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    folder = tmp_path / "lab"
    folder.mkdir()
    monkeypatch.setattr(mosaic, "LAB_DIR", folder)
    monkeypatch.setattr(mosaic, "LAB_TRASH_DIR", tmp_path / "trash")
    return folder.resolve()


@pytest.fixture
def profiles(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    folder = tmp_path / "profiles"
    folder.mkdir()
    monkeypatch.setattr(mosaic, "PROFILES_DIR", folder)
    return folder


@pytest.fixture
def client(labs: Path, profiles: Path) -> TestClient:
    app = FastAPI()
    app.include_router(mosaic.router, prefix="/mosaic")
    return TestClient(app)


@pytest.mark.parametrize(
    "source, into, is_folder, expected",
    [
        ("arm/speed", "", False, {"arm/speed": "speed"}),
        ("arm/speed", "leg/old", False, {"arm/speed": "leg/old/speed"}),
        ("arm/speed", "arm", False, {}),
        (
            "arm",
            "robot",
            True,
            {"arm/speed": "robot/arm/speed", "arm/tip/x": "robot/arm/tip/x"},
        ),
        ("arm/tip", "", True, {"arm/tip/x": "tip/x"}),
    ],
)
def test_a_move_renames_what_it_holds(
    labs: Path, source: str, into: str, is_folder: bool, expected: dict[str, str]
) -> None:
    save(labs, "arm/speed", reading("time"))
    save(labs, "arm/tip/x", reading("time"))

    assert lab_move.plan_move(labs, source, into, is_folder) == expected


@pytest.mark.parametrize(
    "source, into, is_folder, error",
    [
        ("nope", "", False, FileNotFoundError),
        ("nope", "", True, FileNotFoundError),
        ("arm", "arm/tip", True, ValueError),
        ("arm/speed", "../out", False, ValueError),
        ("../speed", "arm", False, ValueError),
        ("arm/speed", "", False, FileExistsError),
    ],
)
def test_a_move_that_cannot_be_made_is_refused(
    labs: Path, source: str, into: str, is_folder: bool, error: type[Exception]
) -> None:
    save(labs, "arm/speed", reading("time"))
    save(labs, "speed", reading("time"))

    with pytest.raises(error):
        lab_move.plan_move(labs, source, into, is_folder)


def test_references_follow_the_new_name() -> None:
    graph = {
        "nodes": [
            {"properties": {"column": "Lab/speed/out"}},
            {"properties": {"column": "Lab/speed/sub/out"}},
            {
                "type": "Template/template_ref",
                "properties": {"name": "speed"},
                "widgets_values": ["speed"],
            },
        ]
    }

    renamed = lab_move.rename_references(graph, {"speed": "arm/speed"})

    first, other, template = renamed["nodes"]
    assert first["properties"]["column"] == "Lab/arm/speed/out"
    # that one is of the lab `speed/sub`, which did not move
    assert other["properties"]["column"] == "Lab/speed/sub/out"
    assert template["properties"]["name"] == "arm/speed"
    assert template["widgets_values"] == ["arm/speed"]


def test_the_route_moves_a_lab_and_rewrites_what_reads_it(
    client: TestClient, labs: Path, profiles: Path
) -> None:
    save(labs, "arm/speed", reading("time"))
    save(labs, "doubled", reading("Lab/arm/speed/out"))
    save(profiles, "mine", {"yAxes": {"Lab/arm/speed/out": {}}})
    save(profiles, "other", {"yAxes": {"time": {}}})

    before = client.get("/mosaic/api/lab/doubled").headers["X-Lab-Revision"]

    response = client.post(
        "/mosaic/api/lab-move", json={"source": "arm/speed", "into": "leg"}
    )

    after = client.get("/mosaic/api/lab/doubled").headers["X-Lab-Revision"]
    assert after != before
    assert response.json() == {
        "path": "leg/speed",
        "moved": {"arm/speed": "leg/speed"},
        "labs": ["doubled"],
        "profiles": ["mine"],
        "revisions": {"doubled": [before, after]},
    }
    assert (labs / "leg" / "speed.json").is_file()
    # the folder it left stays until it is deleted
    assert (labs / "arm").is_dir()
    assert (
        load(labs, "doubled")["nodes"][0]["properties"]["column"] == "Lab/leg/speed/out"
    )
    assert load(profiles, "mine") == {"yAxes": {"Lab/leg/speed/out": {}}}


def test_folders_are_made_listed_and_kept_when_emptied(
    client: TestClient, labs: Path
) -> None:
    response = client.post("/mosaic/api/lab-folder", json={"path": " arm/two words "})

    assert response.json() == {"path": "arm/two_words"}
    assert client.get("/mosaic/api/lab-folders").json() == ["arm", "arm/two_words"]

    save(labs, "arm/two_words/speed", reading("time"))
    assert client.delete("/mosaic/api/lab/arm/two_words/speed").is_success

    assert client.get("/mosaic/api/lab-folders").json() == ["arm", "arm/two_words"]


@pytest.mark.parametrize("path, status", [("..", 400), ("", 400), ("arm", 409)])
def test_a_folder_that_cannot_be_made_is_refused(
    client: TestClient, labs: Path, path: str, status: int
) -> None:
    save(labs, "arm/speed", reading("time"))

    response = client.post("/mosaic/api/lab-folder", json={"path": path})

    assert response.status_code == status


def test_only_a_folder_without_labs_is_deleted(client: TestClient, labs: Path) -> None:
    save(labs, "arm/speed", reading("time"))
    (labs / "leg" / "old").mkdir(parents=True)

    assert client.delete("/mosaic/api/lab-folder/arm").status_code == 409
    assert client.delete("/mosaic/api/lab-folder/nope").status_code == 404
    assert client.delete("/mosaic/api/lab-folder/leg").is_success

    assert client.get("/mosaic/api/lab-folders").json() == ["arm"]


def test_a_folder_moves_with_the_empty_folders_in_it(
    client: TestClient, labs: Path
) -> None:
    (labs / "arm" / "old").mkdir(parents=True)

    response = client.post(
        "/mosaic/api/lab-move",
        json={"source": "arm", "into": "robot", "is_folder": True},
    )

    assert response.json() == {
        "path": "robot/arm",
        "moved": {},
        "labs": [],
        "profiles": [],
        "revisions": {},
    }
    assert client.get("/mosaic/api/lab-folders").json() == [
        "robot",
        "robot/arm",
        "robot/arm/old",
    ]


def test_a_folder_is_not_merged_into_another(labs: Path) -> None:
    save(labs, "arm/speed", reading("time"))
    (labs / "robot" / "arm").mkdir(parents=True)

    with pytest.raises(FileExistsError):
        lab_move.move_labs(labs, "arm", "robot", True)

    assert (labs / "arm" / "speed.json").is_file()


def test_a_lab_is_renamed_where_it_is(client: TestClient, labs: Path) -> None:
    save(labs, "arm/speed", reading("time"))
    save(labs, "doubled", reading("Lab/arm/speed/out"))

    response = client.post(
        "/mosaic/api/lab-move",
        json={"source": "arm/speed", "into": "arm", "name": "tip speed"},
    )

    assert response.json()["moved"] == {"arm/speed": "arm/tip_speed"}
    assert response.json()["path"] == "arm/tip_speed"
    assert (labs / "arm" / "tip_speed.json").is_file()
    assert (
        load(labs, "doubled")["nodes"][0]["properties"]["column"]
        == "Lab/arm/tip_speed/out"
    )


def test_a_folder_is_renamed_with_what_it_holds(client: TestClient, labs: Path) -> None:
    save(labs, "a/arm/tip/speed", reading("time"))

    response = client.post(
        "/mosaic/api/lab-move",
        json={"source": "a/arm", "into": "a", "name": "leg", "is_folder": True},
    )

    assert response.json()["moved"] == {"a/arm/tip/speed": "a/leg/tip/speed"}
    assert client.get("/mosaic/api/lab-folders").json() == ["a", "a/leg", "a/leg/tip"]


@pytest.mark.parametrize(
    "name, status", [("", 400), ("..", 400), ("x/y", 400), ("other", 409)]
)
def test_a_name_that_cannot_be_used_is_refused(
    client: TestClient, labs: Path, name: str, status: int
) -> None:
    save(labs, "speed", reading("time"))
    save(labs, "other", reading("pos"))

    response = client.post(
        "/mosaic/api/lab-move", json={"source": "speed", "name": name}
    )

    assert response.status_code == status
    assert load(labs, "speed") == reading("time")
    assert load(labs, "other") == reading("pos")


@pytest.mark.parametrize(
    "name, status",
    [("arm/new one", 200), ("arm/speed", 409), ("arm/...", 400)],
)
def test_a_new_lab_takes_no_others_place(
    client: TestClient, labs: Path, name: str, status: int
) -> None:
    save(labs, "arm/speed", reading("time"))

    response = client.post(f"/mosaic/api/lab/{name}?create=true", json={"nodes": []})

    assert response.status_code == status
    assert load(labs, "arm/speed") == reading("time")
    assert not (labs / "arm.json").exists()


def test_a_save_over_a_lab_that_changed_since_it_was_read_is_refused(
    client: TestClient, labs: Path
) -> None:
    url = "/mosaic/api/lab/speed"
    first = client.post(url, json={"nodes": []}).json()["revision"]
    assert client.get(url).headers["X-Lab-Revision"] == first
    assert client.get("/mosaic/api/lab").json()[0]["revision"] == first
    second = client.post(url, json=reading("time")).json()["revision"]

    stale = client.post(f"{url}?expect={first}", json={"nodes": []})

    assert stale.status_code == 409
    assert load(labs, "speed") == reading("time")
    assert client.post(f"{url}?expect={second}", json=reading("pos")).is_success
    assert load(labs, "speed") == reading("pos")


def test_a_save_over_a_lab_that_is_gone_is_refused(
    client: TestClient, labs: Path
) -> None:
    response = client.post("/mosaic/api/lab/speed?expect=abc", json={"nodes": []})

    assert response.status_code == 409
    assert not (labs / "speed.json").exists()


def test_the_route_overwrites_nothing(client: TestClient, labs: Path) -> None:
    save(labs, "arm/speed", reading("time"))
    save(labs, "speed", reading("pos"))

    response = client.post("/mosaic/api/lab-move", json={"source": "arm/speed"})

    assert response.status_code == 409
    assert load(labs, "speed") == reading("pos")
    assert load(labs, "arm/speed") == reading("time")
