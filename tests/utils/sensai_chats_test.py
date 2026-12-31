# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""The Dojo's saved SensAI chats, and that SensAI is only served to the machine running the Dojo."""

import json
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

pytest.importorskip("pydantic_ai")

import mujoco_mojo.utils.layers.dojo.shared as shared
from mujoco_mojo.utils.layers.dojo.routers import sensai, sensai_chats, sensai_lazy

CHAT = {
    "title": "Which trials failed?",
    "autoTitled": True,
    "open": True,
    "job": "/jobs/one",
    "messages": [{"role": "user", "content": "Which trials failed?", "ts": 1}],
}


@pytest.fixture
def app(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> FastAPI:
    monkeypatch.setattr(shared, "WORKDIR", tmp_path / "job")
    monkeypatch.setattr(sensai_chats, "SENSAI_DIR", tmp_path / "sensai")
    app = FastAPI()
    app.include_router(sensai_lazy.router, prefix="/sensai")
    return app


@pytest.fixture
def local(app: FastAPI) -> TestClient:
    return TestClient(app, client=("127.0.0.1", 50000))


@pytest.fixture
def remote(app: FastAPI) -> TestClient:
    return TestClient(app, client=("192.168.1.20", 50000))


class TestSavedChats:
    def test_a_chat_is_a_json_file_in_the_data_folder(
        self, local: TestClient, tmp_path: Path
    ) -> None:
        assert local.put("/sensai/chats/t1", json=CHAT).status_code == 204

        saved = json.loads((tmp_path / "sensai" / "t1.json").read_text())
        assert saved == CHAT
        assert local.get("/sensai/chats/t1").json() == CHAT

    def test_what_the_server_does_not_read_is_kept(self, local: TestClient) -> None:
        context = [{"role": "summary", "content": "so far"}]
        local.put("/sensai/chats/t1", json={**CHAT, "context": context})

        assert local.get("/sensai/chats/t1").json()["context"] == context

    def test_the_list_has_each_chat_without_its_messages(
        self, local: TestClient
    ) -> None:
        local.put("/sensai/chats/t1", json=CHAT)
        local.put("/sensai/chats/t2", json={**CHAT, "open": False})

        chats = {c["id"]: c for c in local.get("/sensai/chats").json()["chats"]}

        assert chats["t1"]["open"] is True
        assert chats["t2"]["open"] is False
        assert chats["t1"]["messages"] == 1
        assert chats["t1"]["title"] == CHAT["title"]
        assert chats["t1"]["job"] == "/jobs/one"

    def test_closing_a_chat_does_not_change_its_time(self, local: TestClient) -> None:
        local.put("/sensai/chats/t1", json=CHAT)

        local.put("/sensai/chats/t1", json={**CHAT, "open": False})

        assert local.get("/sensai/chats").json()["chats"][0]["updated"] == 1

    def test_a_chat_whose_messages_have_no_time_takes_its_files(
        self, local: TestClient, tmp_path: Path
    ) -> None:
        local.put("/sensai/chats/t1", json={**CHAT, "messages": [{"role": "user"}]})
        written = int((tmp_path / "sensai" / "t1.json").stat().st_mtime * 1000)

        assert local.get("/sensai/chats").json()["chats"][0]["updated"] == written

    def test_no_chats_yet_is_an_empty_list(self, local: TestClient) -> None:
        assert local.get("/sensai/chats").json() == {"chats": []}

    def test_another_job_has_the_same_chats(
        self, local: TestClient, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        local.put("/sensai/chats/t1", json=CHAT)
        monkeypatch.setattr(shared, "WORKDIR", tmp_path / "other")

        assert local.get("/sensai/chats/t1").json() == CHAT

    def test_a_file_that_is_not_a_chat_is_left_out(
        self, local: TestClient, tmp_path: Path
    ) -> None:
        (tmp_path / "sensai").mkdir()
        (tmp_path / "sensai" / "broken.json").write_text("{not json")

        assert local.get("/sensai/chats").json() == {"chats": []}
        assert local.get("/sensai/chats/broken").status_code == 404

    def test_an_unchanged_chat_is_not_written_again(
        self, local: TestClient, tmp_path: Path
    ) -> None:
        local.put("/sensai/chats/t1", json=CHAT)
        path = tmp_path / "sensai" / "t1.json"
        before = path.stat().st_mtime_ns

        local.put("/sensai/chats/t1", json=CHAT)

        assert path.stat().st_mtime_ns == before

    def test_a_save_leaves_only_the_chat(
        self, local: TestClient, tmp_path: Path
    ) -> None:
        local.put("/sensai/chats/t1", json=CHAT)
        local.put("/sensai/chats/t1", json={**CHAT, "title": "New"})

        assert [p.name for p in (tmp_path / "sensai").iterdir()] == ["t1.json"]

    def test_a_chat_can_be_deleted(self, local: TestClient) -> None:
        local.put("/sensai/chats/t1", json=CHAT)

        assert local.delete("/sensai/chats/t1").status_code == 204
        assert local.delete("/sensai/chats/t1").status_code == 204
        assert local.get("/sensai/chats/t1").status_code == 404

    @pytest.mark.parametrize("chat_id", ["..%2Fescape", "a.b", "x" * 65])
    def test_an_id_that_could_leave_the_folder_is_refused(
        self, local: TestClient, tmp_path: Path, chat_id: str
    ) -> None:
        assert local.put(f"/sensai/chats/{chat_id}", json=CHAT).status_code in (
            404,
            422,
        )
        assert not list(tmp_path.rglob("*.json"))


class TestOnlyThisMachine:
    @pytest.mark.parametrize(
        ("method", "path"),
        [
            ("GET", "/sensai/chats"),
            ("GET", "/sensai/chats/t1"),
            ("PUT", "/sensai/chats/t1"),
            ("DELETE", "/sensai/chats/t1"),
            ("POST", "/sensai/chat"),
            ("POST", "/sensai/compact"),
            ("POST", "/sensai/config"),
        ],
    )
    def test_another_machine_is_refused(
        self, remote: TestClient, method: str, path: str
    ) -> None:
        reply = remote.request(method, path, json=CHAT)

        assert reply.status_code == 403
        assert "machine running Dojo" in reply.json()["detail"]

    def test_the_agent_routes_refuse_it_too(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        app = FastAPI()
        app.include_router(sensai.router, prefix="/sensai")
        remote = TestClient(app, client=("192.168.1.20", 50000))

        for path in ("/sensai/chat", "/sensai/compact"):
            reply = remote.post(path, json={"message": "hi"})
            assert reply.status_code == 403
            assert "machine running Dojo" in reply.json()["detail"]

    def test_the_config_says_who_is_asking_and_for_which_job(
        self, local: TestClient, remote: TestClient, tmp_path: Path
    ) -> None:
        assert local.get("/sensai/config").json()["is_localhost"] is True
        assert remote.get("/sensai/config").json()["is_localhost"] is False
        assert local.get("/sensai/config").json()["workdir"] == str(tmp_path / "job")
