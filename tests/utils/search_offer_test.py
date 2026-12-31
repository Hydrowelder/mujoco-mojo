# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for what Reloaded and the Dojo do to get search by meaning ready (`utils/search_offer.py`), with a stand-in for the embedding model: nothing is downloaded."""

import logging
import threading
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from mujoco_mojo import settings as settings_module
from mujoco_mojo.settings import MujocoMojoSettings
from mujoco_mojo.typing import SearchModel
from mujoco_mojo.utils import index_progress, search_offer
from mujoco_mojo.utils.search_offer import SearchStatus
from mujoco_mojo.utils.layers.dojo import shared
from mujoco_mojo.utils.layers.dojo.routers import search_offer as offer_router
from mujoco_mojo.utils.sensai.tools import semantic_search
from mujoco_mojo.utils.sensai.tools.api_catalog import index_api
from mujoco_mojo.utils.sensai.tools.docs_catalog import index_docs, search_docs


def stand_in(texts: Sequence[str], kind: str = "document") -> np.ndarray:
    return np.ones((len(texts), 4), dtype=np.float32) / 2


@dataclass
class Started:
    """Stands in for starting the indexing process, counting how often it is asked."""

    count: int = 0

    def __call__(self) -> None:
        self.count += 1


@pytest.fixture
def global_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Settings of the test's own, and a search folder with nothing in it."""
    path = tmp_path / "config" / "settings.toml"
    monkeypatch.setattr(settings_module, "GLOBAL_SETTINGS_FILE", path)
    monkeypatch.setattr(semantic_search, "SEARCH_DIR", tmp_path / "search")
    monkeypatch.setattr(index_progress, "SEARCH_DIR", tmp_path / "search")
    monkeypatch.chdir(tmp_path)
    for name in ("ENABLED", "SEARCH_MODEL", "SEARCH_SIGNALS", "PROMPT_TO_INDEX"):
        monkeypatch.delenv(f"MUJOCO_MOJO_SENSAI__{name}", raising=False)
    return path


@pytest.fixture
def started(monkeypatch: pytest.MonkeyPatch) -> Started:
    started = Started()
    monkeypatch.setattr(search_offer, "start_indexing", started)
    return started


@pytest.fixture
def stand_in_model(
    global_file: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[None]:
    """Makes Granite look downloaded, and loads the stand-in for it."""
    monkeypatch.setattr(semantic_search, "load_embedder", lambda model: stand_in)
    for name in semantic_search.MODELS[SearchModel.GRANITE].files:
        file = semantic_search.model_dir(SearchModel.GRANITE) / name
        file.parent.mkdir(parents=True, exist_ok=True)
        file.touch()
    semantic_search.forget()
    yield
    semantic_search.forget()


def configure(global_file: Path, text: str) -> None:
    global_file.parent.mkdir(parents=True, exist_ok=True)
    global_file.write_text(text)


SENSAI_ON = "[sensai]\nenabled = true\n"
GRANITE_CHOSEN = f'[sensai]\nsearch_model = "{SearchModel.GRANITE}"\n'


CHOSEN_AND_ON = f'{SENSAI_ON}search_model = "{SearchModel.GRANITE}"\n'


class TestWhenToAsk:
    @pytest.mark.parametrize(
        "text",
        [
            "",
            "[sensai]\nenabled = true\nprompt_to_index = false\n",
            "[sensai]\nenabled = true\n[sensai.features]\ndocs = false\n",
            CHOSEN_AND_ON,
            f'{SENSAI_ON}search_model = "{SearchModel.NONE}"\n',
        ],
        ids=[
            "nothing on",
            "turned off",
            "no docs answers",
            "already chosen",
            "chose none",
        ],
    )
    def test_nobody_else_is_asked(self, global_file: Path, text: str) -> None:
        configure(global_file, text)

        assert search_offer.index_offer() is None

    def test_saving_the_settings_does_not_choose_for_the_user(
        self, global_file: Path
    ) -> None:
        configure(global_file, SENSAI_ON)

        MujocoMojoSettings().save(global_file.parent)

        assert search_offer.index_offer() is not None

    def test_saving_keeps_a_choice_of_none(self, global_file: Path) -> None:
        configure(global_file, f'{SENSAI_ON}search_model = "{SearchModel.GRANITE}"\n')
        chosen = MujocoMojoSettings()
        off = chosen.sensai.model_copy(update={"search_model": SearchModel.NONE})

        chosen.model_copy(update={"sensai": off}).save(global_file.parent)

        assert MujocoMojoSettings().sensai.search_model is SearchModel.NONE
        assert search_offer.index_offer() is None

    def test_sensai_with_no_search_model_is_offered_granite(
        self, global_file: Path
    ) -> None:
        configure(global_file, SENSAI_ON)

        offer = search_offer.index_offer()

        assert offer is not None
        assert offer.model is SearchModel.GRANITE
        assert "policy on AI models" in offer.message

    def test_nothing_is_asked_while_an_index_is_being_made(
        self, global_file: Path
    ) -> None:
        configure(global_file, SENSAI_ON)
        assert not semantic_search.is_building()

        with semantic_search.building():
            assert semantic_search.is_building()
            assert search_offer.index_offer() is None


class TestIndexingAtLaunch:
    @pytest.mark.parametrize(
        "text",
        [GRANITE_CHOSEN, f"{GRANITE_CHOSEN}prompt_to_index = false\n"],
        ids=["SensAI off", "never ask"],
    )
    def test_a_chosen_model_with_no_index_starts_without_asking(
        self, global_file: Path, started: Started, text: str
    ) -> None:
        configure(global_file, text)

        search_offer.index_if_stale()

        assert started.count == 1

    @pytest.mark.parametrize(
        "text",
        ["", SENSAI_ON, '[sensai]\nsearch_model = "folder"\n'],
        ids=["nothing on", "no model", "not set up"],
    )
    def test_no_usable_model_starts_nothing(
        self, global_file: Path, started: Started, text: str
    ) -> None:
        configure(global_file, text)

        search_offer.index_if_stale()

        assert started.count == 0

    def test_it_starts_until_both_the_docs_and_the_api_are_indexed(
        self, global_file: Path, stand_in_model: None, started: Started
    ) -> None:
        configure(global_file, GRANITE_CHOSEN)
        index_docs(SearchModel.GRANITE)
        search_offer.index_if_stale()
        assert started.count == 1

        index_api(SearchModel.GRANITE)
        search_offer.index_if_stale()

        assert started.count == 1

    def test_nothing_starts_while_an_index_is_being_made(
        self, global_file: Path, started: Started
    ) -> None:
        configure(global_file, GRANITE_CHOSEN)

        with semantic_search.building():
            search_offer.index_if_stale()

        assert started.count == 0


class TestHowItSearches:
    @pytest.mark.parametrize(
        "text",
        ["", "[sensai]\nenabled = true\n[sensai.features]\ndocs = false\n"],
        ids=["SensAI off", "no docs answers"],
    )
    def test_nothing_is_said_while_sensai_reads_no_docs(
        self, global_file: Path, text: str
    ) -> None:
        configure(global_file, text)

        assert search_offer.search_status() is None

    @pytest.mark.parametrize(
        ("text", "advice"),
        [
            (SENSAI_ON, "Set sensai.search_model"),
            (f'{SENSAI_ON}search_model = "folder"\n', "cannot be used here"),
            (CHOSEN_AND_ON, "Run mujoco-mojo docs index"),
        ],
        ids=["no model", "not set up", "not indexed"],
    )
    def test_words_come_with_what_to_do_about_it(
        self, global_file: Path, text: str, advice: str
    ) -> None:
        configure(global_file, text)

        status = search_offer.search_status()

        assert status is not None
        assert not status.by_meaning
        assert advice in status.detail

    def test_it_is_by_meaning_once_everything_is_indexed(
        self, global_file: Path, stand_in_model: None
    ) -> None:
        configure(global_file, CHOSEN_AND_ON)
        index_docs(SearchModel.GRANITE)
        index_api(SearchModel.GRANITE)

        status = search_offer.search_status()

        assert status is not None
        assert status.by_meaning
        assert str(SearchModel.GRANITE) in status.detail

    def test_it_is_by_words_while_indexing(
        self, global_file: Path, stand_in_model: None
    ) -> None:
        configure(global_file, CHOSEN_AND_ON)

        with semantic_search.building():
            status = search_offer.search_status()

        assert status is not None
        assert "once indexing is done" in status.detail

    def test_a_model_that_failed_a_search_is_not_claimed(
        self, global_file: Path, stand_in_model: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        configure(global_file, CHOSEN_AND_ON)
        index_docs(SearchModel.GRANITE)
        index_api(SearchModel.GRANITE)

        def broken(texts: Sequence[str], kind: str) -> np.ndarray:
            raise OSError("gone")

        # as the next start of an app would find it
        semantic_search.forget()
        monkeypatch.setattr(semantic_search, "load_embedder", lambda model: broken)
        # every test searches by words unless it says otherwise
        monkeypatch.setattr(
            semantic_search, "chosen_model", lambda: SearchModel.GRANITE
        )
        assert search_docs("record a video") != []

        status = search_offer.search_status()

        assert status is not None
        assert "could not be used" in status.detail


class TestHowItSearchesSignals:
    PIECES: ClassVar[list[tuple[str, str]]] = [
        ("Bodies box1 xvelp", "Linear velocity"),
        ("time", "Simulation time"),
    ]

    @pytest.fixture
    def chosen(self, stand_in_model: None, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(
            semantic_search, "chosen_model", lambda: SearchModel.GRANITE
        )

    def status(self, global_file: Path, text: str = CHOSEN_AND_ON) -> SearchStatus:
        configure(global_file, text)
        status = search_offer.search_status(with_signals=True)
        assert status is not None
        return status

    def test_reloaded_has_no_signals_to_say_anything_of(
        self, global_file: Path, chosen: None
    ) -> None:
        configure(global_file, CHOSEN_AND_ON)

        status = search_offer.search_status()

        assert status is not None
        assert status.signals == ""
        assert "signals" not in status.detail

    def test_nothing_is_said_until_a_search_asks(
        self, global_file: Path, chosen: None
    ) -> None:
        status = self.status(global_file)

        assert status.signals == ""
        assert "once a trial is open" in status.detail

    def test_it_says_while_signals_are_embedded_and_when_they_are_done(
        self, global_file: Path, chosen: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        held = threading.Event()

        def slow(model: SearchModel) -> semantic_search.Embed:
            held.wait(timeout=10)
            return stand_in

        monkeypatch.setattr(semantic_search, "load_embedder", slow)
        assert semantic_search.similarities_in_memory(self.PIECES, "velocity") is None

        embedding = self.status(global_file)
        held.set()
        semantic_search.wait()
        done = self.status(global_file)

        assert embedding.signals == "indexing"
        assert "being embedded" in embedding.detail
        assert done.signals == "ready"
        assert "signal pickers and SensAI's plot and lab agents" in done.detail

    def test_it_says_nothing_of_signals_when_they_are_switched_off(
        self, global_file: Path, chosen: None
    ) -> None:
        semantic_search.similarities_in_memory(self.PIECES, "velocity")
        semantic_search.wait()

        status = self.status(global_file, f"{CHOSEN_AND_ON}search_signals = false\n")

        assert status.signals == ""
        assert "signals" not in status.detail

    @pytest.fixture
    def client(self, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
        monkeypatch.setattr(shared, "is_localhost", lambda request: True)
        app = FastAPI()
        app.include_router(offer_router.router, prefix="/search-offer")
        with TestClient(app) as client:
            yield client

    BODY: ClassVar[dict[str, object]] = {
        "columns": ["Bodies/box1/xvelp:x", "time"],
        "column_metadata": {
            "Bodies/box1/xvelp:x": {"description": "Linear velocity", "unit": "m/s"},
            "time": {"description": "Simulation time", "unit": "s"},
        },
    }

    def test_the_picker_registers_signals_and_they_are_embedded(
        self, global_file: Path, chosen: None, client: TestClient
    ) -> None:
        configure(global_file, CHOSEN_AND_ON)

        registered = client.post("/search-offer/signals", json=self.BODY).json()
        semantic_search.wait()
        again = client.post("/search-offer/signals", json=self.BODY).json()

        assert registered["enabled"] is True
        assert registered["ready"] is False
        assert again["ready"] is True
        assert again["key"] == registered["key"]
        assert semantic_search.signals_state() == "ready"

    def test_registering_does_nothing_with_the_search_off(
        self, global_file: Path, chosen: None, client: TestClient
    ) -> None:
        configure(global_file, f"{CHOSEN_AND_ON}search_signals = false\n")

        assert client.post("/search-offer/signals", json=self.BODY).json() == {
            "enabled": False,
            "key": "",
            "ready": False,
        }
        assert semantic_search.signals_state() == ""

    def test_registering_does_nothing_while_sensai_is_off(
        self, global_file: Path, chosen: None, client: TestClient
    ) -> None:
        configure(global_file, GRANITE_CHOSEN)

        assert (
            client.post("/search-offer/signals", json=self.BODY).json()["enabled"]
            is False
        )

    def test_a_search_waits_for_the_signals_and_then_answers(
        self, global_file: Path, chosen: None, client: TestClient
    ) -> None:
        configure(global_file, CHOSEN_AND_ON)
        key = client.post("/search-offer/signals", json=self.BODY).json()["key"]
        semantic_search.wait()

        found = client.post("/search-offer/signals/search", json={"key": key, "q": "x"})

        assert found.status_code == 200
        assert found.json()["ready"] is True
        assert isinstance(found.json()["names"], list)

    def test_a_key_the_server_does_not_know_is_a_404(
        self, global_file: Path, chosen: None, client: TestClient
    ) -> None:
        configure(global_file, CHOSEN_AND_ON)

        found = client.post(
            "/search-offer/signals/search", json={"key": "nope", "q": "x"}
        )

        assert found.status_code == 404

    # the stand-in takes every signal to be as near as any other, so what a search
    # leaves out is down to the request's `only`
    COLUMNS: ClassVar[list[str]] = [
        "Bodies/b/quat:w",
        "Bodies/b/quat:x",
        "Bodies/c/xvelp:x",
        "time",
    ]

    def searched(self, client: TestClient, **scope: object) -> list[str]:
        key = client.post(
            "/search-offer/signals", json={"columns": self.COLUMNS}
        ).json()["key"]
        semantic_search.wait()
        found = client.post(
            "/search-offer/signals/search", json={"key": key, "q": "anything", **scope}
        )
        return sorted(found.json()["names"])

    def test_a_search_finds_every_signal_that_is_near(
        self, global_file: Path, chosen: None, client: TestClient
    ) -> None:
        configure(global_file, CHOSEN_AND_ON)

        assert self.searched(client) == sorted(self.COLUMNS)

    def test_a_picker_that_lists_only_some_signals_searches_only_those(
        self, global_file: Path, chosen: None, client: TestClient
    ) -> None:
        configure(global_file, CHOSEN_AND_ON)

        assert self.searched(client, only=["Bodies/b/quat"]) == [
            "Bodies/b/quat:w",
            "Bodies/b/quat:x",
        ]
        assert self.searched(client, only=["time"]) == ["time"]

    def test_only_the_last_few_trials_are_kept(
        self, global_file: Path, chosen: None, client: TestClient
    ) -> None:
        configure(global_file, CHOSEN_AND_ON)
        offer_router._REGISTERED.clear()

        for n in range(offer_router._KEPT_TRIALS + 2):
            client.post("/search-offer/signals", json={"columns": [f"sig{n}"]})

        assert len(offer_router._REGISTERED) == offer_router._KEPT_TRIALS

    def test_the_log_says_when_they_are_done(
        self, chosen: None, caplog: pytest.LogCaptureFixture
    ) -> None:
        with caplog.at_level(logging.INFO, logger=semantic_search.logger.name):
            semantic_search.similarities_in_memory(self.PIECES, "velocity")
            semantic_search.wait()

        assert any("embedded 2 signal(s)" in r.getMessage() for r in caplog.records)


class TestAnswering:
    def test_a_yes_writes_only_the_model_and_starts(
        self, global_file: Path, started: Started
    ) -> None:
        configure(global_file, f"# mine\n{SENSAI_ON}")
        offer = search_offer.index_offer()
        assert offer is not None

        search_offer.accept_offer(offer)

        assert global_file.read_text() == (
            f'# mine\n{SENSAI_ON}search_model = "{SearchModel.GRANITE}"\n'
        )
        assert started.count == 1

    def test_a_setting_that_outranks_the_file_stops_a_yes(
        self,
        global_file: Path,
        started: Started,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        configure(global_file, SENSAI_ON)
        offer = search_offer.index_offer()
        assert offer is not None
        monkeypatch.setenv("MUJOCO_MOJO_SENSAI__SEARCH_MODEL", "none")

        with pytest.raises(ValueError, match="outranks"):
            search_offer.accept_offer(offer)

        assert started.count == 0

    def test_never_turns_the_offer_off(self, global_file: Path) -> None:
        configure(global_file, SENSAI_ON)

        search_offer.stop_offering()

        assert MujocoMojoSettings().sensai.prompt_to_index is False
        assert search_offer.index_offer() is None

    def test_the_process_runs_the_index_command(
        self, global_file: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        log = tmp_path / "index.log"
        monkeypatch.setattr(search_offer, "SEARCH_INDEX_LOG_FILE", log)
        # so the real command has nothing to download
        monkeypatch.setenv("MUJOCO_MOJO_SENSAI__SEARCH_MODEL", "none")
        # a module planted where the command is started from, which must not be imported
        (tmp_path / "typer.py").write_text("raise SystemExit(7)")
        monkeypatch.chdir(tmp_path)

        process = search_offer.start_indexing()

        assert process.wait(timeout=60) == 1
        assert "no embedding model is configured" in " ".join(log.read_text().split())


class TestTheDojo:
    @pytest.fixture
    def client(self, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
        monkeypatch.setattr(shared, "is_localhost", lambda request: True)
        app = FastAPI()
        app.include_router(offer_router.router, prefix="/search-offer")
        with TestClient(app) as client:
            yield client

    def test_the_offer_is_served_and_a_yes_starts_it(
        self, global_file: Path, started: Started, client: TestClient
    ) -> None:
        configure(global_file, SENSAI_ON)

        assert client.get("/search-offer").json()["model"] == SearchModel.GRANITE
        assert client.post("/search-offer", json={"answer": "yes"}).status_code == 200
        assert started.count == 1

    def test_how_sensai_searches_is_served(
        self, global_file: Path, client: TestClient
    ) -> None:
        assert client.get("/search-offer/status").json() is None
        configure(global_file, SENSAI_ON)

        assert client.get("/search-offer/status").json()["by_meaning"] is False

    def test_how_far_indexing_has_got_is_served(
        self, global_file: Path, client: TestClient
    ) -> None:
        assert client.get("/search-offer/progress").json() is None

        with semantic_search.building():
            index_progress.report_progress("Indexing the docs", 3, 12)
            served = client.get("/search-offer/progress").json()

        assert served == {
            "stage": "Indexing the docs",
            "done": 3,
            "total": 12,
            "left": "",
        }

    def test_another_machine_is_neither_asked_nor_heard(
        self,
        global_file: Path,
        started: Started,
        client: TestClient,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        configure(global_file, SENSAI_ON)
        monkeypatch.setattr(shared, "is_localhost", lambda request: False)

        assert client.get("/search-offer").json() is None
        assert client.post("/search-offer", json={"answer": "yes"}).status_code == 403
        assert started.count == 0
