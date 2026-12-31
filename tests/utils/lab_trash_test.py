# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for deleting labs to the trash and restoring them (`dojo/lab_trash.py` and its routes)."""

from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from mujoco_mojo.utils.layers.dojo.lab_trash import (
    KEEP_DAYS,
    list_trash,
    restore_lab,
    trash_lab,
)
from mujoco_mojo.utils.layers.dojo.routers import mosaic

DAY = 24 * 60 * 60 * 10**9


@pytest.fixture
def labs(tmp_path: Path) -> Path:
    folder = tmp_path / "lab"
    (folder / "arm").mkdir(parents=True)
    (folder / "arm" / "speed.json").write_text("{}", encoding="utf-8")
    return folder


@pytest.fixture
def trash(tmp_path: Path) -> Path:
    return tmp_path / "trash"


def test_a_deleted_lab_comes_back_where_it_was(labs: Path, trash: Path) -> None:
    # undo restores by the id it is given back
    assert trash_lab(labs, trash, labs / "arm" / "speed.json", now=5 * 10**6) == (
        "5000000"
    )

    assert not (labs / "arm" / "speed.json").exists()
    assert list_trash(trash, now=DAY) == [
        {"id": "5000000", "name": "arm/speed", "deleted": 5}
    ]

    assert restore_lab(labs, trash, "5000000", now=DAY) == "arm/speed"
    assert (labs / "arm" / "speed.json").exists()
    assert list_trash(trash, now=DAY) == []


def test_it_is_removed_for_good_after_a_while(labs: Path, trash: Path) -> None:
    trash_lab(labs, trash, labs / "arm" / "speed.json", now=DAY)

    assert list_trash(trash, now=DAY + KEEP_DAYS * DAY)
    assert list_trash(trash, now=DAY + KEEP_DAYS * DAY + 1) == []
    assert list(trash.iterdir()) == []


def test_restoring_takes_no_other_labs_place(labs: Path, trash: Path) -> None:
    lab = labs / "arm" / "speed.json"
    trash_lab(labs, trash, lab, now=DAY)
    lab.write_text('{"new": 1}', encoding="utf-8")

    with pytest.raises(FileExistsError):
        restore_lab(labs, trash, str(DAY), now=DAY)

    assert lab.read_text(encoding="utf-8") == '{"new": 1}'
    assert list_trash(trash, now=DAY)


@pytest.mark.parametrize("entry_id", ["123", "..", "arm"])
def test_only_a_deleted_lab_can_be_restored(
    labs: Path, trash: Path, entry_id: str
) -> None:
    with pytest.raises(FileNotFoundError):
        restore_lab(labs, trash, entry_id, now=DAY)


def test_the_routes_delete_list_and_restore(
    labs: Path, trash: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(mosaic, "LAB_DIR", labs)
    monkeypatch.setattr(mosaic, "LAB_TRASH_DIR", trash)
    app = FastAPI()
    app.include_router(mosaic.router, prefix="/mosaic")
    client = TestClient(app)

    assert client.delete("/mosaic/api/lab/arm/speed").is_success
    [entry] = client.get("/mosaic/api/lab-trash").json()
    assert entry["name"] == "arm/speed"
    assert client.get("/mosaic/api/lab").json() == []

    restored = client.post(f"/mosaic/api/lab-trash/{entry['id']}")

    assert restored.json() == {"name": "arm/speed"}
    assert client.post(f"/mosaic/api/lab-trash/{entry['id']}").status_code == 404
