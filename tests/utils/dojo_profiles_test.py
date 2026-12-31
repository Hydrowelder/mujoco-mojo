# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for saving a plot profile through the Dojo's mosaic router, in particular when a save would replace one that is already stored."""

from pathlib import Path
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from mujoco_mojo.utils.layers.dojo.routers import mosaic

PROFILE: dict[str, Any] = {"version": 2, "tabs": [{}]}


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    """A client for the mosaic router with the profiles stored under a temporary directory."""
    profiles = tmp_path / "profiles"
    profiles.mkdir()
    monkeypatch.setattr(mosaic, "_get_profiles_dir", lambda: profiles)
    app = FastAPI()
    app.include_router(mosaic.router, prefix="/mosaic")
    return TestClient(app)


def _save(client: TestClient, name: str, **params: str) -> Any:
    return client.post(f"/mosaic/api/profiles/{name}", json=PROFILE, params=params)


def test_a_save_stores_the_profile_under_its_sanitized_name(
    client: TestClient,
) -> None:
    response = _save(client, "My Plots/arm.v2")
    assert response.status_code == 200
    assert response.json() == {"name": "My_Plots/armv2"}
    assert client.get("/mosaic/api/profiles/My_Plots/armv2").status_code == 200


def test_a_save_replaces_a_stored_profile_by_default(client: TestClient) -> None:
    assert _save(client, "p1").status_code == 200
    again = _save(client, "p1")
    assert again.status_code == 200
    assert again.json() == {"name": "p1"}


def test_a_save_that_must_not_overwrite_goes_through_when_nothing_is_stored(
    client: TestClient,
) -> None:
    response = _save(client, "fresh", overwrite="false")
    assert response.status_code == 200
    assert response.json() == {"name": "fresh"}


def test_a_save_that_must_not_overwrite_is_refused_with_the_stored_name(
    client: TestClient,
) -> None:
    _save(client, "p1")
    response = _save(client, "p1", overwrite="false")
    assert response.status_code == 409
    assert response.json() == {"detail": {"name": "p1"}}


@pytest.mark.parametrize(
    ("stored", "typed"),
    [
        ("ab", "a.b"),
        ("my_plots", "my plots"),
        ("my_plots", "  my   plots  "),
        ("folder/p", "folder//p"),
        ("folder/p", "/folder/ p /"),
        ("p", "p!?"),
    ],
)
def test_a_name_that_sanitizes_to_a_stored_one_is_a_conflict(
    client: TestClient, stored: str, typed: str
) -> None:
    _save(client, stored)
    response = _save(client, typed, overwrite="false")
    assert response.status_code == 409
    assert response.json() == {"detail": {"name": stored}}


def test_a_profile_that_cannot_be_loaded_says_only_what_is_wrong(
    client: TestClient,
) -> None:
    (mosaic._get_profiles_dir() / "old.json").write_text('{"refFrame": ""}')

    response = client.get("/mosaic/api/profiles/old")

    assert response.status_code == 422
    assert response.json() == {"detail": "refFrame: Input should be a valid tuple"}


def test_a_refused_save_leaves_the_stored_profile_as_it_was(
    client: TestClient,
) -> None:
    original: dict[str, Any] = {**PROFILE, "vsEnabled": True}
    client.post("/mosaic/api/profiles/p1", json=original)
    _save(client, "p1", overwrite="false")
    assert client.get("/mosaic/api/profiles/p1").json()["vsEnabled"] is True


def test_a_name_that_sanitizes_to_a_different_profile_is_not_a_conflict(
    client: TestClient,
) -> None:
    _save(client, "ab")
    response = _save(client, "a-b", overwrite="false")
    assert response.status_code == 200
    assert response.json() == {"name": "a-b"}


def test_an_invalid_payload_is_rejected_before_the_conflict_check(
    client: TestClient,
) -> None:
    _save(client, "p1")
    response = client.post(
        "/mosaic/api/profiles/p1",
        json={"tabs": "not a list"},
        params={"overwrite": "false"},
    )
    assert response.status_code == 422


def test_a_profiles_folder_reached_through_a_symlink_saves_and_deletes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A home folder that is a symlink made every save a 500."""
    real = tmp_path / "real"
    real.mkdir()
    link = tmp_path / "link"
    link.symlink_to(real, target_is_directory=True)
    monkeypatch.setattr(mosaic, "PROFILES_DIR", link / "profiles")
    app = FastAPI()
    app.include_router(mosaic.router, prefix="/mosaic")
    client = TestClient(app)

    saved = _save(client, "folder/p1")

    assert saved.status_code == 200
    assert saved.json() == {"name": "folder/p1"}
    assert client.delete("/mosaic/api/profiles/folder/p1").status_code == 200
    assert (real / "profiles").is_dir()
    assert not (real / "profiles" / "folder").exists()


def test_a_save_that_cannot_write_says_why(client: TestClient) -> None:
    # a file where the profile's folder would go
    assert _save(client, "taken").status_code == 200
    (mosaic._get_profiles_dir() / "blocked").write_text("")

    response = _save(client, "blocked/p1")

    assert response.status_code == 500
    assert "blocked" in response.json()["detail"]
