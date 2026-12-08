"""Tests for searching the docs and API by meaning (`sensai/tools/semantic_search.py`), with a stand-in for the embedding model: nothing is downloaded."""

import hashlib
import logging
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Self

import numpy as np
import pytest
from typer.testing import CliRunner

from mujoco_mojo.settings import SensAISettings
from mujoco_mojo.typing import ModelProvider, SearchModel
from mujoco_mojo.utils.layers.cli import cli_app
from mujoco_mojo.utils.sensai.tools import semantic_search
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
    return sorted((semantic_search.SEARCH_DIR / "indexes").glob("*.npy"))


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
        self, loads: Loads, pages: Path
    ) -> None:
        # no page has the word, so matching words finds nothing
        assert found("movie", pages) == []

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


def test_the_index_command_with_no_model_has_nothing_to_do() -> None:
    result = CliRunner().invoke(cli_app, ["docs", "index"])

    assert result.exit_code == 0
    assert "nothing to get ready" in " ".join(result.output.split())
