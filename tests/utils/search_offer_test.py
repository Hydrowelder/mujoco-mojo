"""Tests for the offer Reloaded and the Dojo make to get search by meaning ready (`utils/search_offer.py`), with a stand-in for the embedding model: nothing is downloaded."""

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from mujoco_mojo import settings as settings_module
from mujoco_mojo.settings import MujocoMojoSettings
from mujoco_mojo.typing import SearchModel
from mujoco_mojo.utils import index_progress, search_offer
from mujoco_mojo.utils.layers.dojo import shared
from mujoco_mojo.utils.layers.dojo.routers import search_offer as offer_router
from mujoco_mojo.utils.sensai.tools import semantic_search
from mujoco_mojo.utils.sensai.tools.api_catalog import index_api
from mujoco_mojo.utils.sensai.tools.docs_catalog import index_docs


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
    for name in ("ENABLED", "SEARCH_MODEL", "PROMPT_TO_INDEX"):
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


class TestWhenToAsk:
    @pytest.mark.parametrize(
        "text",
        [
            "",
            "[sensai]\nenabled = true\nprompt_to_index = false\n",
            "[sensai]\nenabled = true\n[sensai.features]\ndocs = false\n",
            f"{GRANITE_CHOSEN}prompt_to_index = false\n",
        ],
        ids=["nothing on", "turned off", "no docs answers", "turned off, chosen"],
    )
    def test_nobody_else_is_asked(self, global_file: Path, text: str) -> None:
        configure(global_file, text)

        assert search_offer.index_offer() is None

    def test_sensai_with_no_search_model_is_offered_granite(
        self, global_file: Path
    ) -> None:
        configure(global_file, SENSAI_ON)

        offer = search_offer.index_offer()

        assert offer is not None
        assert (offer.model, offer.chosen) == (SearchModel.GRANITE, False)
        assert "policy on AI models" in offer.message

    def test_a_chosen_model_with_no_index_is_asked_about(
        self, global_file: Path
    ) -> None:
        configure(global_file, GRANITE_CHOSEN)

        offer = search_offer.index_offer()

        assert offer is not None
        assert offer.chosen
        assert "downloaded first" in offer.message

    def test_a_chosen_model_that_has_indexed_everything_is_not(
        self, global_file: Path, stand_in_model: None
    ) -> None:
        configure(global_file, GRANITE_CHOSEN)
        index_docs(SearchModel.GRANITE)
        assert search_offer.index_offer() is not None

        index_api(SearchModel.GRANITE)

        assert search_offer.index_offer() is None

    def test_nothing_is_asked_while_an_index_is_being_made(
        self, global_file: Path
    ) -> None:
        configure(global_file, GRANITE_CHOSEN)
        assert not semantic_search.is_building()

        with semantic_search.building():
            assert semantic_search.is_building()
            assert search_offer.index_offer() is None

    def test_a_model_that_is_not_set_up_is_not_offered(self, global_file: Path) -> None:
        configure(global_file, '[sensai]\nsearch_model = "folder"\n')

        assert search_offer.index_offer() is None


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
