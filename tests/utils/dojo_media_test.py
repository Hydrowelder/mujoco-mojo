# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""How the Dojo's Animation panel lists and plays animated WebP files."""

import shutil
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image

from mujoco_mojo.utils.layers.dojo.routers import mosaic


def make_webp(path: Path, durations: list[int], size: tuple[int, int] = (9, 7)) -> None:
    """An animated WebP whose pictures differ, each held for its own time in milliseconds."""
    images = [Image.new("RGB", size, (i * 60, 0, 0)) for i in range(len(durations))]
    images[0].save(path, save_all=True, append_images=images[1:], duration=durations)


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    monkeypatch.setattr(mosaic, "_resolve_trial_dir", lambda trial_id: tmp_path)
    app = FastAPI()
    app.include_router(mosaic.router, prefix="/mosaic")
    return TestClient(app)


def test_a_still_webp_is_not_listed(tmp_path: Path, client: TestClient) -> None:
    make_webp(tmp_path / "run.webp", [50, 50])
    Image.new("RGB", (4, 4)).save(tmp_path / "snapshot.webp")
    (tmp_path / "broken.webp").write_bytes(b"not an image")

    files = client.get("/mosaic/0/media").json()["files"]

    assert [f["name"] for f in files] == ["run.webp"]


def test_a_picture_held_longer_counts_as_more_frames(tmp_path: Path) -> None:
    path = tmp_path / "run.webp"
    make_webp(path, [100, 50, 50])

    fps, repeats = mosaic._webp_timing(path)

    assert fps == pytest.approx(20.0)
    assert repeats == [2, 1, 1]


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg is not installed")
def test_a_webp_is_converted_to_a_video_to_scrub(
    tmp_path: Path, client: TestClient
) -> None:
    import mediapy as media

    # odd sizes, which the video has to round down
    make_webp(tmp_path / "run.webp", [100, 50, 50], size=(33, 25))

    reply = client.get("/mosaic/0/media/run.webp/as-webm")

    assert reply.headers["content-type"] == "video/webm"
    (tmp_path / "out.webm").write_bytes(reply.content)
    frames = media.read_video(str(tmp_path / "out.webm"))
    assert frames.shape == (4, 24, 32, 3)
