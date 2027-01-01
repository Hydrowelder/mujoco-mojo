# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""The Dojo's saved SensAI chats, what the chat route adds to them, and that SensAI is only served to the machine running the Dojo."""

import json
import os
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

pytest.importorskip("pydantic_ai")

from pydantic_ai.messages import ModelMessage, ModelRequest, UserPromptPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

import mujoco_mojo.utils.layers.dojo.shared as shared
from mujoco_mojo.settings import MujocoMojoSettings, SensAISettings
from mujoco_mojo.utils import chat_store
from mujoco_mojo.utils.layers.dojo.routers import sensai, sensai_chats, sensai_lazy

QUESTION = {"role": "user", "content": "Which trials failed?", "ts": 1}
CHAT = {
    "title": "Which trials failed?",
    "autoTitled": True,
    "job": "/jobs/one",
    "messages": [QUESTION],
}


class _Settings(MujocoMojoSettings):
    """SensAI on, whatever the settings of the machine say."""

    sensai: SensAISettings = SensAISettings(enabled=True)


@pytest.fixture
def folder(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """The chats folder, where these tests look for the files."""
    monkeypatch.setattr(chat_store, "SENSAI_DIR", tmp_path / "sensai")
    return tmp_path / "sensai"


@pytest.fixture
def app(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, folder: Path) -> FastAPI:
    monkeypatch.setattr(shared, "WORKDIR", tmp_path / "job")
    app = FastAPI()
    app.include_router(sensai_lazy.router, prefix="/sensai")
    return app


@pytest.fixture
def local(app: FastAPI) -> TestClient:
    return TestClient(app, client=("127.0.0.1", 50000))


@pytest.fixture
def remote(app: FastAPI) -> TestClient:
    return TestClient(app, client=("192.168.1.20", 50000))


def put(chat_id: str = "t1", *messages: dict[str, Any]) -> None:
    """Saves a chat as the routes that run the agents do."""
    for message in messages or (QUESTION,):
        chat_store.append(
            chat_id, {"job": "/jobs/one", **message}, title=str(CHAT["title"])
        )


def files(folder: Path) -> list[str]:
    """The names of the files of the chats folder, but for its lock."""
    return sorted(
        str(p.relative_to(folder))
        for p in folder.rglob("*")
        if p.is_file() and p.name != ".lock"
    )


def logged(folder: Path, chat_id: str = "t1") -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in (folder / f"{chat_id}.jsonl").read_text().splitlines()
    ]


def said(role: str, content: str, ts: int = 1) -> dict[str, Any]:
    return {"role": role, "content": content, "ts": ts}


def written_at(folder: Path, chat_id: str, seconds: int) -> None:
    """A chat last spoken in that many seconds after the epoch, by its message and its log."""
    chat_store.append(chat_id, said("user", "q", seconds * 1000), title=chat_id)
    os.utime(folder / f"{chat_id}.jsonl", (seconds, seconds))


class TestSavedChats:
    def test_a_chat_is_a_log_and_a_meta_file_in_the_data_folder(
        self, local: TestClient, tmp_path: Path
    ) -> None:
        put()

        folder = tmp_path / "sensai"
        assert files(folder) == ["t1.jsonl", "t1.meta.json"]
        assert (
            json.loads((folder / "t1.meta.json").read_text())["title"]
            == (CHAT["title"])
        )
        assert logged(folder) == [{**QUESTION, "number": 1, "job": "/jobs/one"}]
        got = local.get("/sensai/chats/t1").json()
        assert got["autoTitled"] is True
        assert got["messages"][0]["number"] == 1

    def test_what_sensai_goes_on_from_is_kept_and_not_sent(
        self, local: TestClient
    ) -> None:
        context = [{"role": "summary", "content": "so far"}]
        put()
        chat_store.set_context("t1", context, {"fraction": 0.5, "estimated": False})

        got = local.get("/sensai/chats/t1").json()

        assert "context" not in got
        assert got["contextUsage"] == {"fraction": 0.5, "estimated": False}
        saved = chat_store.get("t1")
        assert saved is not None and saved.context == context

    def test_the_list_has_each_chat_without_its_messages(
        self, local: TestClient
    ) -> None:
        put()

        [chat] = local.get("/sensai/chats").json()["chats"]

        assert chat == {
            "id": "t1",
            "title": CHAT["title"],
            "job": "/jobs/one",
            "updated": 1,
            "messages": 1,
        }

    def test_no_chats_yet_is_an_empty_list(self, local: TestClient) -> None:
        assert local.get("/sensai/chats").json() == {"chats": [], "older": None}

    def test_a_chat_can_be_renamed(self, local: TestClient) -> None:
        put()

        reply = local.patch("/sensai/chats/t1", json={"title": "Mine"})

        assert reply.status_code == 204
        got = local.get("/sensai/chats/t1").json()
        assert (got["title"], got["autoTitled"]) == ("Mine", False)
        assert local.patch("/sensai/chats/t2", json={"title": "x"}).status_code == 404

    def test_what_the_browser_did_with_a_reply_shows_on_it(
        self, local: TestClient
    ) -> None:
        reply = {"role": "assistant", "content": "Done.", "lab_moves": [{}, {}]}
        put("t1", QUESTION, reply)
        lab = {"tab_id": "lab1", "name": "speed", "graph": {}}

        local.post("/sensai/chats/t1/marks", json={"number": 2, "moves_done": [1]})
        local.post("/sensai/chats/t1/marks", json={"number": 2, "lab_update": lab})

        got = local.get("/sensai/chats/t1").json()["messages"][1]
        assert got["lab_moves"] == [{}, {"done": True}]
        assert got["lab_update"] == lab

    def test_a_file_that_is_not_a_chat_is_left_out(
        self, local: TestClient, tmp_path: Path
    ) -> None:
        (tmp_path / "sensai").mkdir()
        (tmp_path / "sensai" / "broken.jsonl").write_text("{not json")

        assert local.get("/sensai/chats").json()["chats"] == []
        assert local.get("/sensai/chats/broken").status_code == 500

    def test_a_save_leaves_only_the_chat(
        self, local: TestClient, tmp_path: Path
    ) -> None:
        put()
        local.patch("/sensai/chats/t1", json={"title": "New"})

        assert files(tmp_path / "sensai") == ["t1.jsonl", "t1.meta.json"]

    def test_a_chat_can_be_deleted(self, local: TestClient, tmp_path: Path) -> None:
        put()
        put("t1-other")

        assert local.delete("/sensai/chats/t1").status_code == 204
        assert local.delete("/sensai/chats/t1").status_code == 204
        assert local.get("/sensai/chats/t1").status_code == 404
        assert files(tmp_path / "sensai") == ["t1-other.jsonl", "t1-other.meta.json"]

    def test_a_reply_to_a_chat_deleted_meanwhile_does_not_bring_it_back(self) -> None:
        assert chat_store.append("t1", {"role": "assistant", "content": "late"}) is None
        assert chat_store.get("t1") is None

    @pytest.mark.parametrize("chat_id", ["..%2Fescape", "a.b", "x" * 65])
    def test_an_id_that_could_leave_the_folder_is_refused(
        self, local: TestClient, tmp_path: Path, chat_id: str
    ) -> None:
        reply = local.patch(f"/sensai/chats/{chat_id}", json={"title": "x"})

        assert reply.status_code in (404, 422)
        assert not list(tmp_path.rglob("*.json*"))


@pytest.mark.usefixtures("folder")
class TestTheLog:
    def test_a_message_is_added_without_rewriting_the_ones_before(
        self, folder: Path
    ) -> None:
        chat_store.append("t1", said("user", "one"), title="one")
        before = (folder / "t1.jsonl").read_bytes()

        chat_store.append("t1", said("assistant", "two\nlines \u2028 more"))

        assert (folder / "t1.jsonl").read_bytes().startswith(before)
        chat = chat_store.get("t1")
        assert chat is not None
        assert [m["content"] for m in chat.messages] == [
            "one",
            "two\nlines \u2028 more",
        ]

    def test_half_a_line_a_crash_left_costs_only_that_line(self, folder: Path) -> None:
        chat_store.append("t1", said("user", "one"), title="one")
        with (folder / "t1.jsonl").open("ab") as log:
            log.write(b'{"role":"assistant","content":"cut o')

        assert chat_store.append("t1", said("user", "two")) == 2

        chat = chat_store.get("t1")
        assert chat is not None
        assert [m["content"] for m in chat.messages] == ["one", "two"]

    def test_a_long_last_line_is_read_whole_from_the_end(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(chat_store, "_CHUNK", 16)
        chat_store.append("t1", said("user", "one"), title="one")
        chat_store.append("t1", said("assistant", "long " * 40))

        assert chat_store.append("t1", said("user", "three")) == 3
        assert chat_store.page().chats[0].messages == 3

    def test_a_message_with_no_job_takes_the_one_before_it(self) -> None:
        chat_store.append("t1", {**said("user", "one"), "job": "/job"}, title="one")
        chat_store.append("t1", said("assistant", "Summarized."))

        assert chat_store.page().chats[0].job == "/job"

    def test_a_lost_meta_file_leaves_the_messages_and_a_title_from_the_first(
        self, local: TestClient, tmp_path: Path
    ) -> None:
        put()
        chat_store.set_context("t1", [{"role": "summary", "content": "so far"}], None)
        (tmp_path / "sensai" / "t1.meta.json").write_text("{half")

        got = local.get("/sensai/chats/t1").json()

        assert got["title"] == QUESTION["content"]
        assert len(got["messages"]) == 1
        chat = chat_store.get("t1")
        assert chat is not None and chat.context is None

    def test_a_log_with_no_message_in_it_is_damaged_and_not_empty(
        self, local: TestClient, tmp_path: Path
    ) -> None:
        put()
        (tmp_path / "sensai" / "t1.jsonl").write_text("garbled\n")

        assert local.get("/sensai/chats/t1").status_code == 500


@pytest.mark.usefixtures("folder")
class TestOnePage:
    @staticmethod
    def long_chat(exchanges: int = 25) -> None:
        for number in range(1, exchanges + 1):
            chat_store.append("t1", said("user", f"q{number}"), title="q1")
            chat_store.append("t1", said("assistant", f"a{number}"))

    @staticmethod
    def numbers(chat: chat_store.Chat | None) -> list[int]:
        assert chat is not None
        return [message["number"] for message in chat.messages]

    def test_a_chat_is_read_from_its_latest_messages(self) -> None:
        self.long_chat()

        chat = chat_store.get("t1")

        assert self.numbers(chat) == list(range(31, 51))
        assert chat is not None and chat.older

    def test_the_messages_before_come_a_page_at_a_time(self) -> None:
        self.long_chat()

        middle = chat_store.get("t1", before=31)
        first = chat_store.get("t1", before=11)

        assert self.numbers(middle) == list(range(11, 31))
        assert middle is not None and middle.older
        assert self.numbers(first) == list(range(1, 11))
        assert first is not None and not first.older

    def test_a_page_does_not_start_partway_through_an_exchange(self) -> None:
        self.long_chat()
        chat_store.append("t1", said("assistant", "Summarized."))

        assert self.numbers(chat_store.get("t1")) == list(range(31, 52))

    def test_a_short_chat_has_nothing_before_it(self) -> None:
        self.long_chat(2)

        chat = chat_store.get("t1")

        assert self.numbers(chat) == [1, 2, 3, 4]
        assert chat is not None and not chat.older

    def test_every_message_from_one_on_can_be_asked_for(self) -> None:
        self.long_chat()

        chat = chat_store.get("t1", since=5)

        assert self.numbers(chat) == list(range(5, 51))
        assert chat is not None and chat.older

    def test_the_route_takes_which_messages(self, local: TestClient) -> None:
        self.long_chat()

        latest = local.get("/sensai/chats/t1").json()
        before = local.get("/sensai/chats/t1", params={"before": 31}).json()
        since = local.get("/sensai/chats/t1", params={"since": 1}).json()

        assert (latest["messages"][0]["number"], latest["older"]) == (31, True)
        assert [m["number"] for m in before["messages"]] == list(range(11, 31))
        assert (len(since["messages"]), since["older"]) == (50, False)
        assert local.get("/sensai/chats/t1", params={"before": 0}).status_code == 422


@pytest.mark.usefixtures("folder")
class TestTheList:
    def test_it_comes_a_page_at_a_time_latest_first(self, folder: Path) -> None:
        for number in range(5):
            written_at(folder, f"t{number}", number + 1)

        first = chat_store.page(limit=2)
        second = chat_store.page(first.older, limit=2)
        last = chat_store.page(second.older, limit=2)

        assert [c.id for c in first.chats] == ["t4", "t3"]
        assert [c.id for c in second.chats] == ["t2", "t1"]
        assert [c.id for c in last.chats] == ["t0"]
        assert last.older is None

    def test_a_chat_spoken_in_meanwhile_is_not_given_twice(self, folder: Path) -> None:
        for number in range(3):
            written_at(folder, f"t{number}", number + 1)
        first = chat_store.page(limit=1)

        chat_store.append("t0", said("user", "again"))

        assert [c.id for c in chat_store.page(first.older).chats] == ["t1"]

    def test_the_route_takes_where_the_last_page_ended(self, local: TestClient) -> None:
        put()

        assert local.get("/sensai/chats?before=1:t0").json() == {
            "chats": [],
            "older": None,
        }
        assert local.get("/sensai/chats?before=nonsense").status_code == 422


class TestWhatAMessageAdds:
    @pytest.fixture
    def seen(self, monkeypatch: pytest.MonkeyPatch) -> list[list[str]]:
        """The questions each run of a model that answers "ok" was sent."""
        runs: list[list[str]] = []

        async def stream(
            messages: list[ModelMessage], _info: AgentInfo
        ) -> AsyncIterator[str]:
            runs.append(
                [
                    str(part.content)
                    for message in messages
                    if isinstance(message, ModelRequest)
                    for part in message.parts
                    if isinstance(part, UserPromptPart)
                ]
            )
            yield "ok"

        monkeypatch.setattr(sensai, "MujocoMojoSettings", _Settings)
        monkeypatch.setattr(
            sensai,
            "build_fallback_model",
            lambda: FunctionModel(stream_function=stream),
        )
        return runs

    @staticmethod
    def ask(local: TestClient, message: str, **extra: Any) -> str:
        reply = local.post(
            "/sensai/chat", json={"chat_id": "t1", "message": message, **extra}
        )
        assert reply.status_code == 200
        return reply.text

    def test_the_question_and_the_reply_are_saved(
        self, local: TestClient, seen: list[list[str]], tmp_path: Path
    ) -> None:
        text = self.ask(local, "Which  trials\nfailed?")

        assert 'event: accepted\r\ndata: {"number": 1}' in text
        got = local.get("/sensai/chats/t1").json()
        assert got["title"] == "Which trials failed?"
        assert [(m["role"], m["content"], m["number"]) for m in got["messages"]] == [
            ("user", "Which  trials\nfailed?", 1),
            ("assistant", "ok", 2),
        ]
        assert got["messages"][0]["job"] == str(tmp_path / "job")
        assert got["contextUsage"]["fraction"] > 0

    def test_the_next_message_carries_what_came_before(
        self, local: TestClient, seen: list[list[str]]
    ) -> None:
        self.ask(local, "one")
        self.ask(local, "two")

        assert seen[-1] == ["one", "two"]

    def test_a_title_the_user_gave_is_kept(
        self, local: TestClient, seen: list[list[str]]
    ) -> None:
        self.ask(local, "one", title="Mine")

        got = local.get("/sensai/chats/t1").json()
        assert (got["title"], got["autoTitled"]) == ("Mine", False)

    def test_a_long_first_message_titles_its_start(
        self, local: TestClient, seen: list[list[str]]
    ) -> None:
        self.ask(local, "word " * 40)

        title = local.get("/sensai/chats/t1").json()["title"]
        assert len(title) <= 80
        assert title.endswith("\u2026")

    def test_a_chat_being_answered_takes_no_second_message(
        self, local: TestClient, seen: list[list[str]]
    ) -> None:
        with chat_store.claimed("t1"):
            reply = local.post(
                "/sensai/chat", json={"chat_id": "t1", "message": "again"}
            )
            compact = local.post("/sensai/compact", json={"chat_id": "t1"})

        assert reply.status_code == 409
        assert compact.status_code == 409
        assert chat_store.get("t1") is None

    def test_an_undo_is_saved_too(
        self, local: TestClient, seen: list[list[str]]
    ) -> None:
        self.ask(local, "undo that")

        got = local.get("/sensai/chats/t1").json()["messages"]
        assert got[-1]["routed_to"] == "undo"
        assert seen == []

    def test_compacting_a_chat_that_is_not_there_is_refused(
        self, local: TestClient, seen: list[list[str]]
    ) -> None:
        assert local.post("/sensai/compact", json={"chat_id": "t1"}).status_code == 404


class TestOnlyThisMachine:
    @pytest.mark.parametrize(
        ("method", "path"),
        [
            ("GET", "/sensai/chats"),
            ("GET", "/sensai/chats/t1"),
            ("PATCH", "/sensai/chats/t1"),
            ("POST", "/sensai/chats/t1/marks"),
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

    def test_the_agent_routes_refuse_it_too(self) -> None:
        app = FastAPI()
        app.include_router(sensai.router, prefix="/sensai")
        remote = TestClient(app, client=("192.168.1.20", 50000))

        for path in ("/sensai/chat", "/sensai/compact"):
            reply = remote.post(path, json={"message": "hi"})
            assert reply.status_code == 403
            assert "machine running Dojo" in reply.json()["detail"]

    def test_the_config_says_who_is_asking(
        self, local: TestClient, remote: TestClient
    ) -> None:
        assert local.get("/sensai/config").json()["is_localhost"] is True
        assert remote.get("/sensai/config").json()["is_localhost"] is False


def test_the_router_for_chats_has_no_way_to_add_a_message() -> None:
    methods = {
        method
        for route in sensai_chats.router.routes
        for method in getattr(route, "methods", set())
    }

    assert "PUT" not in methods
