# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for searching the docs and API by meaning (`sensai/tools/semantic_search.py`), with a stand-in for the embedding model: nothing is downloaded."""

import hashlib
import logging
import threading
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Self

import numpy as np
import pytest
from filelock import FileLock
from typer.testing import CliRunner

from mujoco_mojo.settings import SensAISettings
from mujoco_mojo.typing import ModelProvider, SearchModel
from mujoco_mojo.utils import index_progress
from mujoco_mojo.utils.layers.cli import cli_app
from mujoco_mojo.utils.sensai.tools import api_catalog, docs_catalog, semantic_search
from mujoco_mojo.utils.sensai.tools.api_catalog import search_api
from mujoco_mojo.utils.sensai.tools.docs_catalog import search_docs

MEANINGS = (("video", "movie", "film"), ("weld", "glue"), ("sphere", "ball"))
"""Words the stand-in takes to mean the same. Anything else means nothing to it."""


def stand_in(texts: Sequence[str], kind: str = "document") -> np.ndarray:
    vectors = np.array(
        [
            [float(sum(text.lower().count(w) for w in words)) for words in MEANINGS]
            + [0.1]
            for text in texts
        ],
        dtype=np.float32,
    )
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


@dataclass
class Loads:
    """Stands in for loading a model, counting how often it is asked for."""

    count: int = 0
    error: Exception | None = None

    def __call__(self, model: SearchModel) -> semantic_search.Embed:
        self.count += 1
        if self.error is not None:
            raise self.error
        return stand_in


@pytest.fixture
def search_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Keeps what searching saves in a folder of its own, and starts with nothing loaded."""
    monkeypatch.setattr(semantic_search, "SEARCH_DIR", tmp_path / "search")
    monkeypatch.setattr(index_progress, "SEARCH_DIR", tmp_path / "search")
    semantic_search.forget()
    yield
    semantic_search.forget()


def choose(monkeypatch: pytest.MonkeyPatch, model: SearchModel) -> None:
    monkeypatch.setattr(semantic_search, "chosen_model", lambda: model)


@pytest.fixture
def loads(search_dir: None, monkeypatch: pytest.MonkeyPatch) -> Loads:
    """Turns search by meaning on with the stand-in model."""
    loads = Loads()
    monkeypatch.setattr(semantic_search, "load_embedder", loads)
    choose(monkeypatch, SearchModel.GRANITE)
    return loads


@pytest.fixture
def pages(tmp_path: Path) -> Path:
    """A docs source of two pages."""
    docs = tmp_path / "source" / "docs"
    docs.mkdir(parents=True)
    (docs / "recording.md").write_text("# Recording\n\nSave a video of a run.\n")
    (docs / "joining.md").write_text("# Joining\n\nWeld two bodies to make a part.\n")
    return docs.parent


def found(query: str, pages: Path) -> list[str]:
    return [hit.section.path for hit in search_docs(query, directory=pages)]


def pretend_downloaded(model: SearchModel) -> None:
    for name in semantic_search.MODELS[model].files:
        file = semantic_search.model_dir(model) / name
        file.parent.mkdir(parents=True, exist_ok=True)
        file.touch()


def indexes() -> list[Path]:
    return sorted((semantic_search.SEARCH_DIR / "indexes").glob("*.npz"))


class TestSearchingByMeaning:
    def test_every_listed_choice_has_a_model_to_download(self) -> None:
        own = {SearchModel.FOLDER, SearchModel.PROVIDER, SearchModel.NONE}

        assert set(semantic_search.MODELS) == set(SearchModel) - own

    def test_no_model_is_used_until_one_is_chosen(self) -> None:
        # the field's own default, whatever the settings files of the machine say
        assert SensAISettings().search_model is SearchModel.NONE

    def test_with_no_model_chosen_nothing_is_loaded(
        self, loads: Loads, pages: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        choose(monkeypatch, SearchModel.NONE)

        assert found("movie", pages) == []
        assert loads.count == 0

    def test_words_are_matched_until_the_index_is_built(
        self, loads: Loads, pages: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        searched = threading.Event()

        def held(model: SearchModel) -> semantic_search.Embed:
            # keeps the background thread from finishing before the first search reads the index
            searched.wait(timeout=10)
            return loads(model)

        monkeypatch.setattr(semantic_search, "load_embedder", held)

        # no page has the word, so matching words finds nothing
        assert found("movie", pages) == []

        searched.set()
        semantic_search.wait()

        assert found("movie", pages)[0] == "recording.md"
        assert found("glue", pages)[0] == "joining.md"

    def test_a_saved_index_is_used_by_the_first_search(
        self, loads: Loads, pages: Path
    ) -> None:
        pretend_downloaded(SearchModel.GRANITE)
        found("movie", pages)
        semantic_search.forget()

        assert found("movie", pages)[0] == "recording.md"
        assert len(indexes()) == 1

    def test_changed_docs_get_an_index_of_their_own(
        self, loads: Loads, pages: Path
    ) -> None:
        found("movie", pages)
        semantic_search.forget()
        before = indexes()
        (pages / "docs" / "joining.md").write_text("# Joining\n\nSomething else.\n")
        other = pages.parent / "copy"
        pages.rename(other)

        found("movie", other)
        semantic_search.wait()

        assert set(before) < set(indexes())

    def test_a_model_that_cannot_be_used_leaves_matching_words(
        self, loads: Loads, pages: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        loads.error = ConnectionError("no network")

        with caplog.at_level(logging.WARNING, logger=semantic_search.__name__):
            found("video", pages)
            semantic_search.wait()
            assert found("video", pages) == ["recording.md"]

        assert loads.count == 1
        assert "no network" in caplog.text

    def test_an_entry_is_as_near_as_its_nearest_piece(self, loads: Loads) -> None:
        pretend_downloaded(SearchModel.GRANITE)
        shared = ("size", "A ball.")
        entries = [[("Box", "A box."), shared], [("Cam", "A film.")], [shared]]

        semantic_search.similarities("pieces", lambda: entries, "sphere")
        semantic_search.wait()
        near = semantic_search.similarities("pieces", lambda: entries, "sphere")

        assert near is not None
        assert near[0] == near[2] > near[1]

    def test_a_name_spelled_out_comes_before_what_only_means_the_same(
        self, loads: Loads
    ) -> None:
        pretend_downloaded(SearchModel.GRANITE)
        search_api("ball")
        semantic_search.wait()

        # the stand-in makes this a question about spheres, which `GeomBox` is not
        assert search_api("ball GeomBox")[0].name == "mojo.GeomBox"


def make_model_folder(root: Path) -> Path:
    (root / "onnx").mkdir(parents=True)
    (root / "onnx" / "model.onnx").write_bytes(b"first")
    (root / "tokenizer.json").write_text("{}")
    return root


class TestAModelInAFolder:
    @pytest.fixture
    def folder(
        self, loads: Loads, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> Path:
        """Chooses a model of the user's own, whose loading the stand-in takes over."""
        root = make_model_folder(tmp_path / "mine")
        choose(monkeypatch, SearchModel.FOLDER)
        monkeypatch.setenv("MUJOCO_MOJO_SENSAI__SEARCH_FOLDER__PATH", str(root))
        return root

    def test_it_ranks_by_meaning(self, folder: Path, pages: Path) -> None:
        found("movie", pages)
        semantic_search.wait()

        assert found("movie", pages)[0] == "recording.md"

    def test_a_replaced_model_gets_an_index_of_its_own(
        self, folder: Path, pages: Path
    ) -> None:
        found("movie", pages)
        semantic_search.wait()
        (folder / "onnx" / "model.onnx").write_bytes(b"retrained")

        found("movie", pages)
        semantic_search.wait()

        assert len(indexes()) == 2

    @pytest.mark.parametrize("missing", ["onnx/model.onnx", "tokenizer.json"])
    def test_a_missing_file_leaves_matching_words(
        self,
        folder: Path,
        pages: Path,
        missing: str,
        loads: Loads,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        (folder / missing).unlink()

        with caplog.at_level(logging.WARNING, logger=semantic_search.__name__):
            assert found("video", pages) == ["recording.md"]
            found("video", pages)

        assert caplog.text.count("Searching by words") == 1
        assert Path(missing).name in caplog.text
        assert loads.count == 0

    def test_no_folder_named_leaves_matching_words(
        self,
        folder: Path,
        pages: Path,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        monkeypatch.setenv("MUJOCO_MOJO_SENSAI__SEARCH_FOLDER__PATH", "")

        with caplog.at_level(logging.WARNING, logger=semantic_search.__name__):
            assert found("video", pages) == ["recording.md"]

        assert "sensai.search_folder.path is not set" in caplog.text


@dataclass
class Served:
    """Stands in for a provider's embedding model, keeping what it was sent."""

    sent: list[tuple[str, list[str]]] = field(default_factory=list)
    down: bool = False

    async def embed(self, inputs: list[str], *, input_type: str) -> SimpleNamespace:
        if self.down:
            raise ConnectionError("server is down")
        self.sent.append((input_type, inputs))
        return SimpleNamespace(embeddings=stand_in(inputs).tolist())


class TestAModelFromAProvider:
    @pytest.fixture
    def served(self, search_dir: None, monkeypatch: pytest.MonkeyPatch) -> Served:
        """Chooses a model from a provider, standing in for the server."""
        served = Served()
        choose(monkeypatch, SearchModel.PROVIDER)
        monkeypatch.setattr(
            ModelProvider, "build_embedding_model", lambda *a, **kw: served
        )
        prefix = "MUJOCO_MOJO_SENSAI__SEARCH_PROVIDER__"
        monkeypatch.setenv(f"{prefix}MODEL_NAME", "mine")
        monkeypatch.setenv(f"{prefix}QUERY_PREFIX", "{ask} ")
        monkeypatch.setenv(f"{prefix}PASSAGE_PREFIX", "doc: ")
        return served

    def test_it_is_sent_prefixed_texts_of_each_kind(
        self, served: Served, pages: Path
    ) -> None:
        found("movie", pages)
        semantic_search.wait()

        assert found("movie", pages)[0] == "recording.md"
        assert served.sent[-1] == ("query", ["{ask} movie"])
        kind, texts = served.sent[0]
        assert kind == "document"
        assert all(text.startswith("doc: ") for text in texts)

    def test_a_server_that_goes_away_leaves_matching_words(
        self, served: Served, pages: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        found("video", pages)
        semantic_search.wait()
        served.down = True

        with caplog.at_level(logging.WARNING, logger=semantic_search.__name__):
            assert found("video", pages) == ["recording.md"]

        assert "server is down" in caplog.text

    def test_no_model_named_leaves_matching_words(
        self,
        served: Served,
        pages: Path,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        monkeypatch.setenv("MUJOCO_MOJO_SENSAI__SEARCH_PROVIDER__MODEL_NAME", "")

        with caplog.at_level(logging.WARNING, logger=semantic_search.__name__):
            assert found("video", pages) == ["recording.md"]

        assert "model_name is not set" in caplog.text
        assert served.sent == []


def test_a_providers_embedding_model_uses_the_given_address() -> None:
    model = ModelProvider.OLLAMA.build_embedding_model(
        "granite-embedding", base_url="http://localhost:11434/v1"
    )

    assert model.model_name == "granite-embedding"
    assert str(model.base_url).startswith("http://localhost:11434/v1")


@dataclass
class Response:
    """Stands in for a streamed download."""

    content: bytes

    headers: dict[str, str] = field(default_factory=dict)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *args: object) -> None:
        return None

    def raise_for_status(self) -> None:
        return None

    def iter_content(self, chunk_size: int) -> Iterator[bytes]:
        yield self.content


class TestDownloading:
    @pytest.fixture
    def spec(self, loads: Loads, monkeypatch: pytest.MonkeyPatch) -> None:
        """Makes the chosen model a single small file."""
        small = semantic_search.MODELS[SearchModel.GRANITE].model_copy(
            update={"files": {"onnx/model.onnx": hashlib.sha256(b"model").hexdigest()}}
        )
        monkeypatch.setitem(semantic_search.MODELS, SearchModel.GRANITE, small)

    def test_the_pinned_revision_is_fetched_once(
        self, spec: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        asked: list[str] = []

        def get(url: str, **kwargs: object) -> Response:
            asked.append(url)
            return Response(b"model")

        monkeypatch.setattr(semantic_search.requests, "get", get)

        folder = semantic_search.download(SearchModel.GRANITE)
        semantic_search.download(SearchModel.GRANITE)

        assert (folder / "onnx" / "model.onnx").read_bytes() == b"model"
        revision = semantic_search.MODELS[SearchModel.GRANITE].revision
        assert len(asked) == 1
        assert f"/resolve/{revision}/onnx/model.onnx" in asked[0]

    @pytest.mark.parametrize(
        ("above", "expected"),
        [(0, [("Downloading the search model", 5, 5)]), (100, [])],
        ids=["a large file", "a small one"],
    )
    def test_how_far_a_large_file_has_got_is_reported(
        self,
        spec: None,
        monkeypatch: pytest.MonkeyPatch,
        above: int,
        expected: list[tuple[str, int, int]],
    ) -> None:
        monkeypatch.setattr(semantic_search, "_REPORTED_SIZE", above)
        reported: list[tuple[str, int, int]] = []
        monkeypatch.setattr(
            semantic_search, "report_progress", lambda *args: reported.append(args)
        )
        monkeypatch.setattr(
            semantic_search.requests,
            "get",
            lambda url, **kw: Response(b"model", {"Content-Length": "5"}),
        )

        semantic_search.download(SearchModel.GRANITE)

        assert reported == expected

    def test_a_file_with_the_wrong_hash_is_not_kept(
        self, spec: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            semantic_search.requests, "get", lambda url, **kw: Response(b"other")
        )

        with pytest.raises(ValueError, match="not the expected file"):
            semantic_search.download(SearchModel.GRANITE)

        folder = semantic_search.model_dir(SearchModel.GRANITE)
        assert not [p for p in folder.rglob("*") if p.is_file()]


class TestIndexingAgain:
    @pytest.fixture
    def embedded(self, loads: Loads, monkeypatch: pytest.MonkeyPatch) -> list[str]:
        """The texts the model is given to embed."""
        given: list[str] = []

        def keeping(texts: Sequence[str], kind: str) -> np.ndarray:
            given.extend(texts)
            return stand_in(texts, kind)

        monkeypatch.setattr(semantic_search, "load_embedder", lambda model: keeping)
        return given

    def index(self, *bodies: str, corpus: str = "api") -> None:
        semantic_search.build_index(
            SearchModel.GRANITE, corpus, lambda: [[("h", body)] for body in bodies]
        )

    def test_only_text_that_changed_is_embedded(self, embedded: list[str]) -> None:
        self.index("video", "weld")
        del embedded[:]

        self.index("video", "ball", "weld")

        assert embedded == ["h\nball\n"]

    def test_what_is_reused_keeps_its_place(self, embedded: list[str]) -> None:
        self.index("video", "weld")
        self.index("weld", "video")

        near = semantic_search.similarities("api", lambda: [], "glue")

        assert near is not None
        assert near[0] > near[1]

    def test_text_another_index_has_is_reused(self, embedded: list[str]) -> None:
        self.index("video", corpus="docs here")
        del embedded[:]

        self.index("video")

        assert embedded == []

    def test_another_models_vectors_are_not(
        self, embedded: list[str], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self.index("video")
        del embedded[:]
        other = semantic_search.MODELS[SearchModel.GRANITE].model_copy(
            update={"revision": "0" * 40}
        )
        monkeypatch.setitem(semantic_search.MODELS, SearchModel.GRANITE, other)

        self.index("video", "weld")

        assert len(embedded) == 2

    def test_a_damaged_index_is_passed_over(self, embedded: list[str]) -> None:
        self.index("video")
        indexes()[0].write_bytes(b"PK\x03\x04 cut short")
        del embedded[:]

        self.index("video", "weld")

        assert len(embedded) == 2


class TestHowFarItHasGot:
    def test_it_can_be_read_while_an_index_is_made(
        self, loads: Loads, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        read: list[index_progress.IndexProgress | None] = []

        def reading(texts: Sequence[str], kind: str) -> np.ndarray:
            read.append(index_progress.indexing_progress())
            return stand_in(texts, kind)

        monkeypatch.setattr(semantic_search, "load_embedder", lambda model: reading)

        semantic_search.build_index(
            SearchModel.GRANITE, "api", lambda: [[("a", "one")], [("b", "two")]]
        )

        assert read == [
            index_progress.IndexProgress(stage="Getting ready to index"),
            index_progress.IndexProgress(
                stage="Indexing the Python API", done=1, total=2
            ),
        ]
        assert index_progress.indexing_progress() is None

    def test_the_time_left_follows_the_pace_of_the_stage(
        self, search_dir: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        now = [0.0]
        monkeypatch.setattr(index_progress.time, "monotonic", lambda: now[0])

        def left_at(seconds: float, done: int, stage: str = "docs") -> str:
            now[0] = seconds
            index_progress.report_progress(stage, done, 100)
            progress = index_progress.indexing_progress()
            assert progress is not None
            return progress.left

        with semantic_search.building():
            assert left_at(0, 0) == ""
            # too soon to judge the pace
            assert left_at(1, 2) == ""
            assert left_at(10, 20) == "about 40s left"
            assert left_at(20, 25) == "about 1m left"
            assert left_at(30, 27) == "about 1m 20s left"
            assert left_at(40, 100) == ""
            # the next stage is timed on its own
            assert left_at(50, 10, "api") == ""
            assert left_at(60, 55, "api") == "about 10s left"

    def test_a_report_left_by_a_killed_process_is_not_shown(
        self, search_dir: None
    ) -> None:
        index_progress.report_progress("Indexing the docs", 3, 4)
        assert index_progress.indexing_progress() is None

        with semantic_search.building():
            progress = index_progress.indexing_progress()

        assert progress is not None
        assert progress.total == 0

    def test_the_index_command_lets_nobody_in_between_the_docs_and_the_api(
        self, loads: Loads, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        let_in = threading.Event()
        waiting: list[threading.Thread] = []
        was_let_in: list[bool] = []

        def wait_for_a_turn() -> None:
            with FileLock(index_progress.build_lock(), timeout=10):
                let_in.set()

        def docs(model: SearchModel, **kwargs: object) -> None:
            waiting.append(threading.Thread(target=wait_for_a_turn))
            waiting[-1].start()

        def api(model: SearchModel, **kwargs: object) -> None:
            was_let_in.append(let_in.wait(0.3))

        monkeypatch.setattr(docs_catalog, "index_docs", docs)
        monkeypatch.setattr(api_catalog, "index_api", api)

        result = CliRunner().invoke(cli_app, ["docs", "index"])
        waiting[0].join()

        assert result.exit_code == 0
        assert was_let_in == [False]
        assert let_in.is_set()


def test_the_index_command_with_no_model_says_it_cannot_run() -> None:
    result = CliRunner().invoke(cli_app, ["docs", "index"])

    assert result.exit_code == 1
    assert "no embedding model is configured" in " ".join(result.output.split())
