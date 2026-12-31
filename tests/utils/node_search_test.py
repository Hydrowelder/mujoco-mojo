# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for finding Signal Lab nodes by meaning (`sensai/tools/node_search.py` and its route), with a stand-in for the embedding model: nothing is downloaded."""

from collections.abc import Iterator, Sequence
from pathlib import Path

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from mujoco_mojo.typing import SearchModel
from mujoco_mojo.utils import index_progress
from mujoco_mojo.utils.layers.dojo import shared
from mujoco_mojo.utils.layers.dojo.lab_graph import node_catalog
from mujoco_mojo.utils.layers.dojo.routers import search_offer as offer_router
from mujoco_mojo.utils.sensai.tools import node_search, semantic_search

MEANINGS = (("ternary",), ("latch",), ("derivative", "slope"))
"""Words the stand-in takes to mean something. Anything else means nothing to it."""


class Embedder:
    """Stands in for the model, keeping the texts it was asked to embed."""

    def __init__(self) -> None:
        self.documents: list[str] = []

    def __call__(self, texts: Sequence[str], kind: str = "document") -> np.ndarray:
        if kind == "document":
            self.documents.extend(texts)
        rows = []
        for text in texts:
            counts = [
                float(sum(text.lower().count(w) for w in words)) for words in MEANINGS
            ]
            # a query that means nothing to the model is far from every text
            unknown = kind == "query" and not any(counts)
            rows.append([*counts, 0.1, 1.0 if unknown else 0.0])
            if unknown:
                rows[-1][3] = 0.0
        vectors = np.array(rows, dtype=np.float32)
        return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


@pytest.fixture
def embedder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Embedder]:
    """Turns search of nodes by meaning on, with the stand-in model."""
    embedder = Embedder()
    monkeypatch.setattr(semantic_search, "SEARCH_DIR", tmp_path / "search")
    monkeypatch.setattr(index_progress, "SEARCH_DIR", tmp_path / "search")
    monkeypatch.setattr(semantic_search, "load_embedder", lambda model: embedder)
    monkeypatch.setattr(semantic_search, "chosen_model", lambda: SearchModel.GRANITE)
    monkeypatch.setenv("MUJOCO_MOJO_SENSAI__ENABLED", "true")
    semantic_search.forget()
    yield embedder
    semantic_search.forget()


def meant(query: str) -> list[str]:
    """What a search finds once the nodes are embedded, which the first search only starts."""
    node_search.by_meaning(query)
    node_search.prepare()
    semantic_search.wait()
    return node_search.by_meaning(query)


class TestThePieces:
    def test_every_node_is_one_and_the_choices_of_its_first_setting_are_too(
        self,
    ) -> None:
        pieces = node_search.node_pieces()

        assert {node["type"] for node in node_catalog()} <= set(pieces)
        heading, text = pieces["Comparison/compare:gt"]
        assert heading == "compare gt"
        assert text.startswith("a is greater than b. ")
        # only the first setting is what a node is
        assert not any(
            key.startswith("Bounding/round:") and "decimals" in key for key in pieces
        )

    def test_a_piece_says_what_a_node_is_also_called(self) -> None:
        heading, text = node_search.node_pieces()["Logic/select"]

        assert heading == "select"
        assert "Also called if, else" in text


class TestWhenItRuns:
    def test_it_needs_a_search_model(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("MUJOCO_MOJO_SENSAI__ENABLED", "true")

        assert node_search.enabled() is False
        assert node_search.prepare() is False
        assert node_search.by_meaning("ternary") == []

    def test_and_sensai_on(
        self, embedder: Embedder, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("MUJOCO_MOJO_SENSAI__ENABLED", "false")

        assert node_search.enabled() is False
        assert meant("ternary") == []
        assert embedder.documents == []

    def test_but_not_the_switch_of_the_signals(
        self, embedder: Embedder, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("MUJOCO_MOJO_SENSAI__SEARCH_SIGNALS", "false")

        assert node_search.enabled() is True


class TestSearching:
    def test_a_node_with_the_same_meaning_is_found(self, embedder: Embedder) -> None:
        assert "Logic/select" in meant("ternary")
        assert "Logic/timing:latch" in meant("latch")

    def test_what_is_far_from_the_query_is_left_out(self, embedder: Embedder) -> None:
        found = meant("ternary")

        assert "Signal/constant" not in found
        assert "Logic/timing" not in found

    def test_nothing_near_in_meaning_finds_nothing(self, embedder: Embedder) -> None:
        assert meant("database") == []

    def test_the_first_search_only_starts_embedding(self, embedder: Embedder) -> None:
        assert node_search.by_meaning("ternary") == []
        semantic_search.wait()
        assert node_search.by_meaning("ternary") != []

    def test_an_empty_query_finds_nothing(self, embedder: Embedder) -> None:
        assert meant("  ") == []


class TestTheRoute:
    @pytest.fixture
    def client(self, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
        monkeypatch.setattr(shared, "is_localhost", lambda request: True)
        app = FastAPI()
        app.include_router(offer_router.router, prefix="/search-offer")
        with TestClient(app) as client:
            yield client

    def test_it_waits_for_the_nodes_and_then_answers(
        self, embedder: Embedder, client: TestClient
    ) -> None:
        first = client.post("/search-offer/nodes/search", json={"q": "ternary"}).json()
        semantic_search.wait()
        then = client.post("/search-offer/nodes/search", json={"q": "ternary"}).json()

        assert first == {"enabled": True, "ready": False, "keys": []}
        assert then["ready"] is True
        assert "Logic/select" in then["keys"]

    def test_it_is_off_with_no_search_model(self, client: TestClient) -> None:
        answer = client.post("/search-offer/nodes/search", json={"q": "ternary"})

        assert answer.json() == {"enabled": False, "ready": False, "keys": []}

    def test_only_the_machine_running_the_dojo_may_ask(
        self, embedder: Embedder, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        app = FastAPI()
        app.include_router(offer_router.router, prefix="/search-offer")
        with TestClient(app, client=("203.0.113.9", 5000)) as remote:
            answer = remote.post("/search-offer/nodes/search", json={"q": "ternary"})

        assert answer.status_code == 403
        assert embedder.documents == []
