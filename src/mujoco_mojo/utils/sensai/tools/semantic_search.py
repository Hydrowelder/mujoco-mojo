# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""Ranking by meaning for the docs and Python API searches, with the embedding model that `sensai.search_model` names.

A listed model is downloaded once into `SEARCH_DIR`, pinned to a revision and its files to their hashes. A model of the user's own is read from their folder, or asked for from their provider. The vectors of what is searched are built from the installed docs and code and kept in `SEARCH_DIR`, so neither ships with the package. An index is named by what went into it, so installs of different Mojo versions can share the folder.

`similarities` answers None whenever there is no ranking to give, and the search then matches words.
"""

from __future__ import annotations

import asyncio
import atexit
import hashlib
import importlib.util
import os
import threading
import time
from collections.abc import Callable, Generator, Sequence
from contextlib import contextmanager, nullcontext, suppress
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Literal
from zipfile import BadZipFile

import numpy as np
import requests
from filelock import FileLock, Timeout
from pydantic import BaseModel, ConfigDict

from mujoco_mojo.meta import SEARCH_DIR
from mujoco_mojo.settings import MujocoMojoSettings, SearchFolder, SearchProvider
from mujoco_mojo.typing import SearchModel
from mujoco_mojo.utils.index_progress import (
    build_lock,
    clear_progress,
    is_building,
    report_progress,
)
from mujoco_mojo.utils.log import get_logger

__all__ = [
    "MODELS",
    "ModelSpec",
    "build_index",
    "building",
    "can_use",
    "chosen_model",
    "download",
    "forget",
    "has_failed",
    "is_building",
    "is_downloaded",
    "is_indexed",
    "load_embedder",
    "model_dir",
    "prepare_in_memory",
    "signals_state",
    "similarities",
    "similarities_in_memory",
    "wait",
]

logger = get_logger(__name__)

Kind = Literal["query", "document"]
Pooling = Literal["first", "mean"]

Embed = Callable[[Sequence[str], Kind], np.ndarray]
"""Turns texts, all of one kind, into one unit vector each."""

Entries = Callable[[], Sequence[Sequence[tuple[str, str]]]]
"""What is searched. An entry is one or more pieces, each a heading and the text under it, and is as near to a search as its nearest piece."""

Progress = Callable[[int, int], None]
"""Told how many texts of an index are done, out of how many."""

_PART_LENGTH = 1500
# on this machine's processors a batch only adds padding and memory
_LOCAL_BATCH = 1
# over a network it saves round trips
_PROVIDER_BATCH = 16
# few enough to leave a running simulation its processors
_THREADS = min(4, os.cpu_count() or 1)
_HOST = "https://huggingface.co"
_REQUEST_SECONDS = 120
_REPORTED_SIZE = 1 << 20
_QUERY = "{query}"
_PASSAGE = "{heading}\n{body}"


class ModelSpec(BaseModel):
    """Where a listed model's files are and how it wants to be used."""

    model_config = ConfigDict(frozen=True)

    repo: str
    """The model's repository."""
    revision: str
    """The pinned revision."""

    files: dict[str, str]
    """The SHA-256 of each file to download, by its path in the repo. The first is the ONNX model."""

    pooling: Pooling = "mean"
    """How one vector is made from the tokens', for a model that does not give one itself."""

    max_tokens: int
    """The longest text the model takes, in tokens."""
    padding: str
    """The tokenizer's text for the padding added to a short input."""
    pad_id: int
    """The token used for padding."""
    query: str = _QUERY
    """The template a query is put into."""
    passage: str = _PASSAGE
    """The template a passage is put into."""


MODELS: dict[SearchModel, ModelSpec] = {
    SearchModel.GRANITE: ModelSpec(
        repo="onnx-community/granite-embedding-small-english-r2-ONNX",
        revision="1dc7835ba0cb9c76a3618d0bf0c427c97671b3c8",
        files={
            "onnx/model.onnx": "cddb145cd1147ec24a3908b2ca2602b98b20a3d198365cff270b7cb26c98179e",
            "onnx/model.onnx_data": "86a3a705d4598615894d89540ea71a3d9bbdb17a315e79edcd5dfc737222834b",
            "tokenizer.json": "feeb83348dcb033bc6b9d2e1f7906ca9eb2d122845000c9416d894d7c2927149",
        },
        max_tokens=8192,
        padding="[PAD]",
        pad_id=50283,
    ),
    SearchModel.ARCTIC_S: ModelSpec(
        repo="Snowflake/snowflake-arctic-embed-s",
        revision="e596f507467533e48a2e17c007f0e1dacc837b33",
        files={
            "onnx/model.onnx": "579c1f1778a0993eb0d2a1403340ffb491c769247fb46acc4f5cf8ac5b89c1e1",
            "tokenizer.json": "91f1def9b9391fdabe028cd3f3fcc4efd34e5d1f08c3bf2de513ebb5911a1854",
        },
        pooling="first",
        max_tokens=512,
        padding="[PAD]",
        pad_id=0,
        query="Represent this sentence for searching relevant passages: {query}",
    ),
    SearchModel.ARCTIC_XS: ModelSpec(
        repo="Snowflake/snowflake-arctic-embed-xs",
        revision="d8c86521100d3556476a063fc2342036d45c106f",
        files={
            "onnx/model.onnx": "cf2698d30ff05da02c70a088313bad56e5c2f401d734cb24a8390d446111936c",
            "tokenizer.json": "91f1def9b9391fdabe028cd3f3fcc4efd34e5d1f08c3bf2de513ebb5911a1854",
        },
        pooling="first",
        max_tokens=512,
        padding="[PAD]",
        pad_id=0,
        query="Represent this sentence for searching relevant passages: {query}",
    ),
    SearchModel.NOMIC: ModelSpec(
        repo="nomic-ai/nomic-embed-text-v1.5",
        revision="e9b6763023c676ca8431644204f50c2b100d9aab",
        files={
            "onnx/model_quantized.onnx": "b4342336debaea79de872370664b0aaeb67dea4605513d00ee236ea871a81f27",
            "tokenizer.json": "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66",
        },
        max_tokens=8192,
        padding="[PAD]",
        pad_id=0,
        query="search_query: {query}",
        passage="search_document: {heading}\n{body}",
    ),
    SearchModel.EMBEDDING_GEMMA: ModelSpec(
        repo="onnx-community/embeddinggemma-300m-ONNX",
        revision="5090578d9565bb06545b4552f76e6bc2c93e4a66",
        files={
            "onnx/model.onnx": "ea91fd315a7c152d427d231746f0f811a1ac93beaba656abfdf2b24e091265e4",
            "onnx/model.onnx_data": "ef835ae565d8695236652475903078e8ed794c7c35faf1164d78ec3238e8a88d",
            "tokenizer.json": "4dda02faaf32bc91031dc8c88457ac272b00c1016cc679757d1c441b248b9c47",
        },
        max_tokens=2048,
        padding="<pad>",
        pad_id=0,
        query="task: search result | query: {query}",
        passage="title: {heading} | text: {body}",
    ),
}
"""The models Mojo can download."""


class _Stopped(Exception):
    """The process is exiting, so what was being prepared is given up."""


@dataclass(frozen=True)
class _Source:
    """The chosen model as it is set up now."""

    key: str
    """Everything about the model that changes the vectors of the entries."""
    query: str
    passage: str


@dataclass
class _Index:
    """The vectors of one set of entries, a row for each part of an entry."""

    embed: Embed
    vectors: np.ndarray
    owners: np.ndarray
    """The entry each row is a part of."""
    size: int
    """How many entries there are."""


# what the in-memory search is called in `_failed`, and how many vectors it keeps
_MEMORY_CORPUS = "signals"
_MEMORY_LIMIT = 20_000

_memory: dict[tuple[str, str], np.ndarray] = {}
"""The vector of each text the in-memory search has embedded, by the model's setup and a hash of the text."""
_filling: set[tuple[str, str]] = set()
"""The texts a thread is embedding now."""
_indexes: dict[tuple[str, str], _Index] = {}
_tried: set[tuple[str, str]] = set()
_failed: set[tuple[str, str]] = set()
_names: dict[tuple[str, str], str] = {}
_embedders: dict[str, Embed] = {}
_lock = threading.Lock()
_stopping = threading.Event()
_workers: list[threading.Thread] = []


@atexit.register
def _stop_workers() -> None:
    # a thread cut off inside ONNX Runtime can crash the exit
    _stopping.set()
    for worker in _workers:
        worker.join(timeout=10)


def chosen_model() -> SearchModel:
    """`sensai.search_model`."""
    return MujocoMojoSettings().sensai.search_model


def wait() -> None:
    """Blocks until every index being got ready in the background is done or given up."""
    for worker in list(_workers):
        worker.join()


def forget() -> None:
    """Drops what this process has loaded and tried, as if it had just started."""
    wait()
    _memory.clear()
    _filling.clear()
    _indexes.clear()
    _tried.clear()
    _failed.clear()
    _names.clear()
    _embedders.clear()
    _workers.clear()


def model_dir(model: SearchModel) -> Path:
    """Where a listed model's files are kept."""
    return SEARCH_DIR / "models" / f"{model}-{MODELS[model].revision[:8]}"


def _downloaded(model: SearchModel) -> bool:
    return all((model_dir(model) / name).is_file() for name in MODELS[model].files)


def download(model: SearchModel) -> Path:
    """The folder with a listed model's files, fetching any that are not there. A file only appears once it is whole and its hash is right."""
    spec = MODELS[model]
    folder = model_dir(model)
    for name, digest in spec.files.items():
        target = folder / name
        if target.is_file():
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_name(f"{target.name}.{os.getpid()}.partial")
        found = hashlib.sha256()
        url = f"{_HOST}/{spec.repo}/resolve/{spec.revision}/{name}"
        try:
            with requests.get(url, stream=True, timeout=30) as response:
                response.raise_for_status()
                size = int(response.headers.get("Content-Length", 0))
                done = 0
                with partial.open("wb") as file:
                    for chunk in response.iter_content(chunk_size=1 << 20):
                        if _stopping.is_set():
                            raise _Stopped
                        found.update(chunk)
                        file.write(chunk)
                        done += len(chunk)
                        # the small files would only make the bar jump
                        if max(done, size) > _REPORTED_SIZE:
                            # a compressed transfer unpacks to more than its length
                            report_progress(
                                "Downloading the search model", min(done, size), size
                            )
            if found.hexdigest() != digest:
                msg = f"{url} is not the expected file: its SHA-256 is {found.hexdigest()}."
                raise ValueError(msg)
            partial.replace(target)
        finally:
            partial.unlink(missing_ok=True)
    return folder


def _folder_files(own: SearchFolder) -> list[Path]:
    """The ONNX file of the user's own model, its `tokenizer.json`, and any files the ONNX file keeps its weights in."""
    if not own.path:
        msg = "sensai.search_folder.path is not set."
        raise ValueError(msg)
    root = Path(own.path).expanduser()
    names = [own.onnx_file] if own.onnx_file else ["onnx/model.onnx", "model.onnx"]
    onnx = next((root / name for name in names if (root / name).is_file()), None)
    if onnx is None:
        msg = f"{root} has no {' or '.join(names)}."
        raise FileNotFoundError(msg)
    tokenizer = root / "tokenizer.json"
    if not tokenizer.is_file():
        msg = f"{root} has no tokenizer.json."
        raise FileNotFoundError(msg)
    weights = sorted(onnx.parent.glob(f"{onnx.stem}*data*"))
    return [onnx, tokenizer, *weights]


def _prefixed(prefix: str, template: str) -> str:
    # a prefix is the user's own text, braces and all
    return prefix.replace("{", "{{").replace("}", "}}") + template


def _source(model: SearchModel) -> _Source:
    """How `model` is set up.

    Returns:
        The setup.

    Raises:
        ValueError: If a model of the user's own is not fully set up.
        FileNotFoundError: If its folder is missing a file.

    """
    match model:
        case SearchModel.FOLDER:
            folder = MujocoMojoSettings().sensai.search_folder
            # size and time tell a replaced file from the one that was indexed
            stamps = [
                f"{file.resolve()} {file.stat().st_size} {file.stat().st_mtime_ns}"
                for file in _folder_files(folder)
            ]
            parts = [folder.pooling, str(folder.max_tokens), folder.passage_prefix]
            return _Source(
                "\0".join([model, *parts, *stamps]),
                _prefixed(folder.query_prefix, _QUERY),
                _prefixed(folder.passage_prefix, _PASSAGE),
            )
        case SearchModel.PROVIDER:
            served = MujocoMojoSettings().sensai.search_provider
            if not served.model_name:
                msg = "sensai.search_provider.model_name is not set."
                raise ValueError(msg)
            parts = [served.provider, served.model_name, str(served.base_url or "")]
            return _Source(
                "\0".join([model, *parts, served.passage_prefix]),
                _prefixed(served.query_prefix, _QUERY),
                _prefixed(served.passage_prefix, _PASSAGE),
            )
        case _:
            spec = MODELS[model]
            return _Source(f"{model}\0{spec.revision}", spec.query, spec.passage)


def _unit(vectors: np.ndarray) -> np.ndarray:
    length = np.linalg.norm(vectors, axis=1, keepdims=True)
    return (vectors / np.maximum(length, 1e-12)).astype(np.float32)


def _onnx_embedder(
    onnx: Path,
    tokenizer_file: Path,
    *,
    max_tokens: int,
    pooling: Pooling,
    pad_id: int = 0,
    pad_token: str | None = None,
) -> Embed:
    import onnxruntime
    from tokenizers import Tokenizer

    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = _THREADS
    session = onnxruntime.InferenceSession(
        str(onnx), sess_options=options, providers=["CPUExecutionProvider"]
    )
    tokenizer = Tokenizer.from_file(str(tokenizer_file))
    tokenizer.enable_truncation(max_length=max_tokens)
    tokenizer.enable_padding(
        pad_id=pad_id,
        pad_token=pad_token or tokenizer.id_to_token(pad_id) or "[PAD]",
    )
    wanted = {node.name for node in session.get_inputs()}
    outputs = [node.name for node in session.get_outputs()]
    output = "sentence_embedding" if "sentence_embedding" in outputs else outputs[0]

    def embed(texts: Sequence[str], kind: Kind) -> np.ndarray:
        encoded = tokenizer.encode_batch(list(texts))
        ids = np.array([e.ids for e in encoded], dtype=np.int64)
        mask = np.array([e.attention_mask for e in encoded], dtype=np.int64)
        feed = {"input_ids": ids, "attention_mask": mask}
        if "token_type_ids" in wanted:
            feed["token_type_ids"] = np.zeros_like(ids)
        vectors = np.asarray(session.run([output], feed)[0])
        # three dimensions means a vector for each token, to be made into one
        if vectors.ndim == 3:
            if pooling == "first":
                vectors = vectors[:, 0]
            else:
                weight = mask[:, :, None]
                vectors = (vectors * weight).sum(axis=1) / weight.sum(axis=1)
        return _unit(vectors)

    return embed


@cache
def _request_loop() -> asyncio.AbstractEventLoop:
    # a provider's client has to stay on one event loop, and a search may be made from inside another
    loop = asyncio.new_event_loop()
    threading.Thread(
        target=loop.run_forever, daemon=True, name="sensai-search-requests"
    ).start()
    return loop


def _provider_embedder(served: SearchProvider) -> Embed:
    model = served.provider.build_embedding_model(
        served.model_name,
        base_url=str(served.base_url) if served.base_url else None,
    )

    def embed(texts: Sequence[str], kind: Kind) -> np.ndarray:
        request = asyncio.run_coroutine_threadsafe(
            model.embed(list(texts), input_type=kind), _request_loop()
        )
        result = request.result(timeout=_REQUEST_SECONDS)
        return _unit(np.asarray(result.embeddings, dtype=np.float32))

    return embed


def load_embedder(model: SearchModel) -> Embed:
    """The model ready to use. A listed one is downloaded first if it has to be."""
    match model:
        case SearchModel.FOLDER:
            own = MujocoMojoSettings().sensai.search_folder
            onnx, tokenizer, *_ = _folder_files(own)
            return _onnx_embedder(
                onnx, tokenizer, max_tokens=own.max_tokens, pooling=own.pooling
            )
        case SearchModel.PROVIDER:
            return _provider_embedder(MujocoMojoSettings().sensai.search_provider)
        case _:
            # fails before the download on a machine ONNX Runtime has no release for
            importlib.import_module("onnxruntime")
            spec = MODELS[model]
            folder = download(model)
            return _onnx_embedder(
                folder / next(iter(spec.files)),
                folder / "tokenizer.json",
                max_tokens=spec.max_tokens,
                pooling=spec.pooling,
                pad_id=spec.pad_id,
                pad_token=spec.padding,
            )


def _embedder(model: SearchModel, source: _Source) -> Embed:
    if source.key not in _embedders:
        _embedders[source.key] = load_embedder(model)
    return _embedders[source.key]


def _parts(body: str) -> list[str]:
    """A long text cut at line ends, since a model reads only so much of one at a time. A single line longer than a part is cut short."""
    parts: list[str] = []
    current = ""
    for line in body.splitlines() or [""]:
        if current and len(current) + len(line) > _PART_LENGTH:
            parts.append(current)
            current = ""
        current += line[:_PART_LENGTH] + "\n"
    parts.append(current)
    return parts


def _passages(
    source: _Source, entries: Sequence[Sequence[tuple[str, str]]]
) -> tuple[list[str], np.ndarray, Path]:
    """The texts to embed, the entry each is a part of, and where their vectors are kept."""
    texts: list[str] = []
    owners: list[int] = []
    for i, pieces in enumerate(entries):
        for heading, body in pieces:
            for part in _parts(body):
                texts.append(source.passage.format(heading=heading, body=part))
                owners.append(i)
    # named for the model first, so that the indexes it has made can be found
    path = (
        SEARCH_DIR
        / "indexes"
        / f"{_digest(source.key)[:8]}-{_digest(chr(0).join([source.key, *texts]))[:32]}.npz"
    )
    return texts, np.array(owners), path


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _saved(path: Path) -> dict[str, np.ndarray]:
    """The vector of each text, by its digest, from every index saved by the model that `path` is for."""
    known: dict[str, np.ndarray] = {}
    for other in path.parent.glob(f"{path.name.partition('-')[0]}-*.npz"):
        try:
            # opened here, since NumPy leaves a file it cannot read open
            with other.open("rb") as file, np.load(file) as saved:
                known.update(zip(saved["digests"].tolist(), saved["vectors"]))
        except (OSError, ValueError, KeyError, BadZipFile):
            # a damaged file only means its texts are embedded again
            continue
    return known


def build_index(
    model: SearchModel,
    corpus: str,
    entries: Entries,
    on_progress: Progress | None = None,
) -> None:
    """Makes `entries` searchable by meaning, doing whatever is left to do: downloading a listed model, then embedding the entries or reading their saved vectors."""
    source = _source(model)
    found = entries()
    texts, owners, path = _passages(source, found)
    stage = "Indexing the Python API" if corpus == "api" else "Indexing the docs"

    def report(done: int, total: int) -> None:
        report_progress(stage, done, total)
        if on_progress is not None:
            on_progress(done, total)

    # reading a saved index need not wait for anyone
    ready = path.is_file() and is_downloaded(model)
    with nullcontext() if ready else building():
        embed = _embedder(model, source)
        # another process may have made it while this one waited
        if path.is_file():
            with np.load(path) as saved:
                vectors = saved["vectors"]
        else:
            digests = [_digest(text) for text in texts]
            vectors = _vectors(model, embed, texts, digests, _saved(path), report)
            path.parent.mkdir(parents=True, exist_ok=True)
            partial = path.with_name(f"{path.stem}.{os.getpid()}.partial")
            with partial.open("wb") as file:
                np.savez(file, digests=np.array(digests), vectors=vectors)
            partial.replace(path)
    _indexes[source.key, corpus] = _Index(
        embed, vectors.astype(np.float32), owners, len(found)
    )
    _failed.discard((source.key, corpus))


def _vectors(
    model: SearchModel,
    embed: Embed,
    texts: Sequence[str],
    digests: Sequence[str],
    known: dict[str, np.ndarray],
    on_progress: Progress,
) -> np.ndarray:
    """A row for each of `texts`, whose `digests` say which are in `known` already. Only the rest are embedded."""
    # a text many entries share, such as a field of their base class, is embedded once
    new = {d: t for d, t in zip(digests, texts) if d not in known}
    wanted = list(new)
    rows = dict(known)
    size = _PROVIDER_BATCH if model is SearchModel.PROVIDER else _LOCAL_BATCH
    for start in range(0, len(wanted), size):
        if _stopping.is_set():
            raise _Stopped
        batch = wanted[start : start + size]
        vectors = embed([new[d] for d in batch], "document").astype(np.float16)
        rows.update(zip(batch, vectors))
        on_progress(start + len(batch), len(wanted))
    return np.stack([rows[d] for d in digests])


@contextmanager
def building() -> Generator[None]:
    """Held while indexes are made, so that processes after the same one make it once. Its holder may take it again, so that several made under one hold are not shared out to whoever is waiting."""
    path = build_lock()
    path.parent.mkdir(parents=True, exist_ok=True)
    lock = FileLock(path, is_singleton=True)
    while True:
        try:
            lock.acquire(timeout=0.5)
            break
        except Timeout:
            if _stopping.is_set():
                raise _Stopped from None
    try:
        # a process that was killed leaves its last report behind
        if lock.lock_counter == 1:
            clear_progress()
        yield
    finally:
        lock.release()


def can_use(model: SearchModel) -> bool:
    """Whether `model` is set up well enough to be tried on this machine."""
    local = model is not SearchModel.PROVIDER
    if local and importlib.util.find_spec("onnxruntime") is None:
        return False
    try:
        _source(model)
    except (OSError, ValueError):
        return False
    return True


def is_downloaded(model: SearchModel) -> bool:
    """Whether nothing has to be fetched before `model` can be used."""
    return model not in MODELS or _downloaded(model)


def is_indexed(model: SearchModel, corpus: str, entries: Entries) -> bool:
    """Whether `entries` have a saved index for `model`, with the model there to use it."""
    if not is_downloaded(model):
        return False
    source = _source(model)
    key = (source.key, corpus)
    # naming the file reads every text, which is too much to repeat each time the apps ask
    if key not in _names:
        _names[key] = _passages(source, entries())[2].name
    return (SEARCH_DIR / "indexes" / _names[key]).is_file()


def has_failed(model: SearchModel) -> bool:
    """Whether this process could not use `model` when it last tried, so that its searches match words."""
    try:
        source = _source(model)
    except (OSError, ValueError):
        return True
    return any(key == source.key for key, _ in list(_failed))


def _warn(model: SearchModel, exc: Exception) -> None:
    logger.warning(
        "Searching by words, since the %s search model could not be used: %s: %s",
        model,
        type(exc).__name__,
        exc,
    )


def _prepare(model: SearchModel, corpus: str, entries: Entries) -> None:
    """`build_index` for a search, where a failure only means matching words."""
    try:
        build_index(model, corpus, entries)
    except _Stopped:
        pass
    except Exception as exc:
        with suppress(OSError, ValueError):
            _failed.add((_source(model).key, corpus))
        _warn(model, exc)


def _start(model: SearchModel, source: _Source, corpus: str, entries: Entries) -> None:
    """Reads an index that is on disk now, and leaves downloading or building one to a thread."""
    fetch = model in MODELS and not _downloaded(model)
    if not fetch and _passages(source, entries())[2].is_file():
        _prepare(model, corpus, entries)
        return
    if fetch:
        logger.warning(
            "Downloading the %s search model to %s. Searches match words until it is ready.",
            model,
            SEARCH_DIR,
        )
    worker = threading.Thread(
        target=_prepare,
        args=(model, corpus, entries),
        daemon=True,
        name="sensai-search-index",
    )
    _workers.append(worker)
    worker.start()


def _fill_memory(
    model: SearchModel,
    source: _Source,
    texts: dict[str, str],
    keep: set[tuple[str, str]],
) -> None:
    """Embeds the texts that `_memory` lacks, one at a time so each is searchable as soon as it is done. A failure only means the search matches words."""
    key = (source.key, _MEMORY_CORPUS)
    started = time.monotonic()
    try:
        embed = _embedder(model, source)
        for digest, text in texts.items():
            if _stopping.is_set():
                raise _Stopped
            if (source.key, digest) in _memory:
                continue
            vector = embed([text], "document")[0].astype(np.float16)
            with _lock:
                _memory[source.key, digest] = vector
        _failed.discard(key)
        logger.info(
            "SensAI embedded %d signal(s) for search by meaning in %.1fs, %d held",
            len(texts),
            time.monotonic() - started,
            len(_memory),
        )
    except _Stopped:
        pass
    except Exception as exc:
        _failed.add(key)
        _warn(model, exc)
    finally:
        with _lock:
            _filling.difference_update((source.key, d) for d in texts)
            # the oldest go first, and never what the search being served needs
            for old in [k for k in _memory if k not in keep]:
                if len(_memory) <= _MEMORY_LIMIT:
                    break
                del _memory[old]


def signals_state() -> Literal["", "indexing", "ready"]:
    """Where the signals held in memory (`similarities_in_memory`) have got: being embedded, embedded, or nothing yet (empty)."""
    with _lock:
        if _filling:
            return "indexing"
        return "ready" if _memory else ""


def prepare_in_memory(pieces: Sequence[tuple[str, str]]) -> bool:
    """Starts embedding the `pieces` that are not in memory, so a later search of them has their vectors, and says whether all are there already. See `similarities_in_memory`."""
    return _in_memory(pieces) is not None


def _in_memory(
    pieces: Sequence[tuple[str, str]],
) -> tuple[SearchModel, _Source] | None:
    """The model and its setup when every piece has its vector in memory, starting a thread for the ones that have not, or None when the search has to match words."""
    model = chosen_model()
    if model is SearchModel.NONE:
        return None
    try:
        source = _source(model)
    except (OSError, ValueError) as exc:
        with _lock:
            if (str(exc), "") not in _tried:
                _tried.add((str(exc), ""))
                _warn(model, exc)
        return None
    if (source.key, _MEMORY_CORPUS) in _failed:
        return None
    texts = {
        _digest(text): text
        for heading, body in pieces
        if (text := source.passage.format(heading=heading, body=body))
    }
    wanted = {(source.key, d) for d in texts}
    with _lock:
        missing = {d: t for d, t in texts.items() if (source.key, d) not in _memory}
        # what a thread is already embedding is left to it
        new = {d: t for d, t in missing.items() if (source.key, d) not in _filling}
        _filling.update((source.key, d) for d in new)
    if new:
        _workers[:] = [w for w in _workers if w.is_alive()]
        worker = threading.Thread(
            target=_fill_memory,
            args=(model, source, new, wanted),
            daemon=True,
            name="sensai-signal-index",
        )
        _workers.append(worker)
        worker.start()
    return None if missing else (model, source)


def similarities_in_memory(
    pieces: Sequence[tuple[str, str]], query: str
) -> list[float] | None:
    """How near in meaning each of `pieces` is to `query`, higher being nearer, or None when the search has to match words.

    A piece is a heading and the text under it, such as a signal's name and its description. Each is embedded once and its vector kept in memory, found again by a hash of its text, so what is searched can change from one call to the next (another trial's signals, a lab saved since) and only the texts not seen before are embedded. They are embedded by a thread, and the search matches words until all of them are done. Nothing is written to disk.

    Args:
        pieces: What is searched, in the order the scores are wanted.
        query: What is searched for.

    Returns:
        A score for each piece, or None.

    """
    ready = _in_memory(pieces)
    if ready is None:
        return None
    model, source = ready
    try:
        embed = _embedder(model, source)
        vector = embed([source.query.format(query=query)], "query")[0]
        with _lock:
            rows = np.stack(
                [
                    _memory[
                        source.key, _digest(source.passage.format(heading=h, body=b))
                    ]
                    for h, b in pieces
                ]
            ).astype(np.float32)
        return [float(score) for score in rows @ vector]
    except Exception as exc:
        _failed.add((source.key, _MEMORY_CORPUS))
        _warn(model, exc)
        return None


def similarities(corpus: str, entries: Entries, query: str) -> list[float] | None:
    """How near in meaning each entry is to `query`, higher being nearer, or None when the search has to match words.

    That is when no model is chosen, while its index is not ready, and when the model cannot be used. The first search starts getting the index ready, and one that fails is not tried again by this process.

    Args:
        corpus: A name for this set of entries, the same each time.
        entries: Gives what is searched, only called when an index has to be made.
        query: What is searched for.

    Returns:
        A score for each entry, or None.

    """
    model = chosen_model()
    if model is SearchModel.NONE:
        return None
    try:
        source = _source(model)
    except (OSError, ValueError) as exc:
        with _lock:
            if (str(exc), "") not in _tried:
                _tried.add((str(exc), ""))
                _warn(model, exc)
        return None
    key = (source.key, corpus)
    with _lock:
        if key not in _tried:
            _tried.add(key)
            _start(model, source, corpus, entries)
    index = _indexes.get(key)
    if index is None:
        return None
    try:
        vector = index.embed([source.query.format(query=query)], "query")[0]
        near = index.vectors @ vector
    except Exception as exc:
        _failed.add(key)
        _warn(model, exc)
        return None
    _failed.discard(key)
    best = np.full(index.size, -np.inf)
    np.maximum.at(best, index.owners, near)
    return [float(score) for score in best]
