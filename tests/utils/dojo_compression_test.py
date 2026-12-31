# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""The Dojo compresses what it sends, for a Dojo viewed over a slow link, except what compression would break."""

from collections.abc import Awaitable, Callable

import pytest
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.testclient import TestClient
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import Response
from starlette.routing import Route

from mujoco_mojo.utils.layers.dojo.main import dojo_app

BODY = "x" * 5000


def _respond_as(media_type: str) -> Callable[[Request], Awaitable[Response]]:
    async def endpoint(request: Request) -> Response:
        return Response(BODY, media_type=media_type)

    return endpoint


@pytest.fixture
def configured() -> TestClient:
    """The Dojo's own GZip middleware, as `main.py` configures it, in front of routes that answer with each kind of content."""
    middleware = next(m for m in dojo_app.user_middleware if m.cls is GZipMiddleware)
    routes = [
        Route("/js", _respond_as("text/javascript")),
        Route("/json", _respond_as("application/json")),
        Route("/stream", _respond_as("text/event-stream")),
        Route("/video", _respond_as("video/mp4")),
        Route("/audio", _respond_as("audio/mpeg")),
    ]
    return TestClient(
        middleware.cls(Starlette(routes=routes), *middleware.args, **middleware.kwargs)
    )


def test_a_built_bundle_is_sent_gzipped() -> None:
    response = TestClient(dojo_app).get(
        "/mojo-static/dist/main.js", headers={"Accept-Encoding": "gzip"}
    )

    assert response.status_code == 200
    assert response.headers["content-encoding"] == "gzip"


@pytest.mark.parametrize("path", ["/js", "/json"])
def test_code_and_data_are_compressed(configured: TestClient, path: str) -> None:
    response = configured.get(path, headers={"Accept-Encoding": "gzip"})

    assert response.headers["content-encoding"] == "gzip"
    assert response.text == BODY


@pytest.mark.parametrize("path", ["/stream", "/video", "/audio"])
def test_the_status_stream_and_media_are_left_alone(
    configured: TestClient, path: str
) -> None:
    """Gzip buffers a stream and breaks a media file's byte ranges, which live updates and seeking need."""
    response = configured.get(path, headers={"Accept-Encoding": "gzip"})

    assert "content-encoding" not in response.headers


def test_nothing_is_compressed_for_a_client_that_did_not_ask(
    configured: TestClient,
) -> None:
    response = configured.get("/js", headers={"Accept-Encoding": "identity"})

    assert "content-encoding" not in response.headers
