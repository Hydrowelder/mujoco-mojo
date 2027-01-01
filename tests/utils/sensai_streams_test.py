# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""A failed model reply leaves its stream open, which SensAI closes after each message. Checked with a stand-in Gemini server on this machine."""

import json
import logging
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import pydantic_ai.models
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import BaseModel

from mujoco_mojo.settings import SensAIModelEntry, SensAISettings
from mujoco_mojo.typing import ModelProvider
from mujoco_mojo.utils.layers.dojo.routers import sensai as sensai_router
from mujoco_mojo.utils.layers.reloaded import sensai as reloaded_sensai
from mujoco_mojo.utils.sensai import model as sensai_model

BROKEN = "broken-model"
WORKING = "working-model"


class Gemini(BaseHTTPRequestHandler):
    """Answers a streamed request with a word, or for `BROKEN` with the error a busy model sends."""

    def do_POST(self) -> None:
        self.rfile.read(int(self.headers.get("content-length", 0)))
        reply: dict[str, Any] = {
            "candidates": [
                {
                    "content": {"role": "model", "parts": [{"text": "hi"}]},
                    "finishReason": "STOP",
                }
            ]
        }
        if f"/{BROKEN}:" in self.path:
            reply = {"error": {"code": 503, "message": "high demand"}}
        body = f"data: {json.dumps(reply)}\r\n\r\n".encode()
        self.send_response(200)
        self.send_header("content-type", "text/event-stream")
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: Any) -> None:
        pass


@pytest.fixture(scope="module")
def url() -> Iterator[str]:
    server = ThreadingHTTPServer(("127.0.0.1", 0), Gemini)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()
    server.server_close()
    thread.join()


class Closing(logging.Handler):
    """What asyncio said of closing generators. Only the text, since holding a record would hold its error."""

    def __init__(self) -> None:
        super().__init__()
        self.said: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.said.append(record.getMessage())


@pytest.fixture
def complaints() -> Iterator[list[str]]:
    handler = Closing()
    logger = logging.getLogger("asyncio")
    logger.addHandler(handler)
    yield handler.said
    logger.removeHandler(handler)


def configure(monkeypatch: pytest.MonkeyPatch, url: str, *names: str) -> None:
    """Gives SensAI the models `names`, tried in turn, all served at `url`."""
    models = [
        SensAIModelEntry(provider=ModelProvider.GOOGLE, model_name=name, base_url=url)
        for name in names
    ]

    class Settings(BaseModel):
        sensai: SensAISettings = SensAISettings(enabled=True, models=models)

    for module in (sensai_model, sensai_router, reloaded_sensai):
        monkeypatch.setattr(module, "MujocoMojoSettings", Settings)
    monkeypatch.setenv("GOOGLE_API_KEY", "not-a-key")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr(pydantic_ai.models, "ALLOW_MODEL_REQUESTS", True)
    # pytest keeps the records it captures, and so their errors, which a real log file does not
    for module in (sensai_router, reloaded_sensai):
        monkeypatch.setattr(module.logger, "warning", lambda *args, **kwargs: None)


@pytest.mark.parametrize(
    ("names", "event"), [((BROKEN,), "error"), ((BROKEN, WORKING), "result")]
)
def test_a_dojo_message_leaves_no_stream_open(
    monkeypatch: pytest.MonkeyPatch,
    url: str,
    complaints: list[str],
    names: tuple[str, ...],
    event: str,
) -> None:
    configure(monkeypatch, url, *names)
    app = FastAPI()
    app.include_router(sensai_router.router, prefix="/sensai")

    # each request has a loop of its own here, which closes what is still open as it shuts down
    response = TestClient(app, client=("127.0.0.1", 50000)).post(
        "/sensai/chat", json={"chat_id": "t1", "message": "hello", "all_columns": []}
    )

    assert f"event: {event}" in response.text
    assert complaints == []


def test_a_reloaded_question_with_no_answer_leaves_no_stream_open(
    monkeypatch: pytest.MonkeyPatch, url: str, complaints: list[str]
) -> None:
    configure(monkeypatch, url, BROKEN)

    with pytest.raises(reloaded_sensai.NoAnswer, match="high demand"):
        reloaded_sensai.ask("hello")

    assert complaints == []


def test_a_reloaded_answer_from_a_backup_model_leaves_no_stream_open(
    monkeypatch: pytest.MonkeyPatch, url: str, complaints: list[str]
) -> None:
    configure(monkeypatch, url, BROKEN, WORKING)

    assert reloaded_sensai.ask("hello").text == "hi"
    assert complaints == []
