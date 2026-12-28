"""What Reloaded and the Dojo do about search by meaning: indexing as they start when the chosen model's index is out of date, offering a model when none is chosen, and saying whether searches use it now.

Nothing of SensAI's is imported until the settings call for it, so this can be used without the `sensai` extra.
"""

from __future__ import annotations

import subprocess
import sys
import threading
from typing import Literal

from pydantic import BaseModel, ConfigDict

from mujoco_mojo.meta import SEARCH_INDEX_LOG_FILE
from mujoco_mojo.settings import MujocoMojoSettings
from mujoco_mojo.typing import SearchModel

__all__ = [
    "IndexOffer",
    "SearchStatus",
    "accept_offer",
    "index_if_stale",
    "index_offer",
    "search_status",
    "start_indexing",
    "stop_offering",
]


class SearchStatus(BaseModel):
    """How SensAI searches the docs and API now."""

    model_config = ConfigDict(frozen=True)

    by_meaning: bool
    """Whether searches rank by meaning."""
    detail: str
    """What to say about that, with how to search by meaning when it does not."""

    signals: Literal["", "indexing", "ready"] = ""
    """Where the open trial's signals have got in being embedded for `by_meaning` search of them, or empty when they are not searched that way or nothing has asked yet."""


def search_status(with_signals: bool = False) -> SearchStatus | None:
    """How SensAI searches now, or None while it does not answer from the docs. It reads the docs and the API the first time, so call it off the thread that draws.

    Args:
        with_signals: Whether to say how a trial's signals are searched too, which only the Dojo has.

    Returns:
        The status, or None.

    """
    sensai = MujocoMojoSettings().sensai
    if not (sensai.enabled and sensai.features.docs):
        return None
    try:
        from mujoco_mojo.utils.sensai.tools import semantic_search
        from mujoco_mojo.utils.sensai.tools.api_catalog import api_indexed
        from mujoco_mojo.utils.sensai.tools.docs_catalog import docs_indexed
    except ModuleNotFoundError:
        return None

    model = sensai.search_model
    signals: Literal["", "indexing", "ready"] = ""
    note = ""
    if (
        with_signals
        and sensai.search_signals
        and model is not SearchModel.NONE
        and semantic_search.can_use(model)
        and not semantic_search.has_failed(model)
    ):
        signals = semantic_search.signals_state()
        note = {
            "indexing": " Your trial's signals are being embedded, and until they are, searches for one match words.",
            "ready": " The signal pickers and SensAI's plot and lab agents use RAG search on your trial's signals too.",
            "": " The signal pickers and SensAI's plot and lab agents will use RAG search on your trial's signals once a trial is open.",
        }[signals]

    def basic(advice: str) -> SearchStatus:
        return SearchStatus(
            by_meaning=False,
            detail=f"SensAI only finds docs that use the same words you do. {advice}{note}",
            signals=signals,
        )

    if model is SearchModel.NONE:
        return basic(
            "Set sensai.search_model to turn on RAG search, which also finds them by what you mean."
        )
    if not semantic_search.can_use(model):
        return basic(
            "The search model you set cannot be used here. Run mujoco-mojo docs index to see why."
        )
    if semantic_search.is_building():
        return basic("RAG search starts once indexing is done.")
    if semantic_search.has_failed(model):
        return basic(
            "The search model could not be used, and mojo.log says why. Restart once that is fixed."
        )
    if not (docs_indexed(model) and api_indexed(model)):
        return basic(
            "The docs or API are not indexed as they are now. Run mujoco-mojo docs index to turn on RAG search."
        )
    match model:
        case SearchModel.FOLDER:
            name = "your own model"
        case SearchModel.PROVIDER:
            served = sensai.search_provider
            name = f"{served.model_name} from {served.provider.value}"
        case _:
            name = str(model)
    return SearchStatus(
        by_meaning=True,
        detail=f"SensAI finds docs by what you mean, using {name}.{note}",
        signals=signals,
    )


class IndexOffer(BaseModel):
    """What to ask the user."""

    model_config = ConfigDict(frozen=True)

    model: SearchModel
    """The model offered."""
    title: str
    """The title of the question."""
    message: str
    """The text of the question."""


def index_offer() -> IndexOffer | None:
    """The offer to turn on search by meaning, made while SensAI answers from the docs and `sensai.search_model` is not set, or None when there is nothing to ask."""
    sensai = MujocoMojoSettings().sensai
    if not (sensai.prompt_to_index and sensai.enabled and sensai.features.docs):
        return None
    # `none` is also the default, so what counts is whether anything set it
    if "search_model" in sensai.model_fields_set:
        return None
    try:
        from mujoco_mojo.utils.sensai.tools import semantic_search
    except ModuleNotFoundError:
        return None
    model = SearchModel.GRANITE
    if not semantic_search.can_use(model) or semantic_search.is_building():
        return None
    return IndexOffer(
        model=model,
        title="Turn on RAG search?",
        message="SensAI can find docs and API by what you mean, using IBM's Granite embedding model: a download of about 200 MB that runs on your machine. Indexing takes a minute or two in the background. If your organization has a policy on AI models, check that it allows this one.",
    )


def accept_offer(offer: IndexOffer) -> subprocess.Popen[bytes]:
    """Names the offered model in the global settings and starts indexing.

    Returns:
        The indexing process.

    Raises:
        ValueError: If a project settings file or an environment variable still names another model, so indexing would not use the one offered.
        OSError: If the settings cannot be written or the process cannot be started.

    """
    MujocoMojoSettings.set_global_value("sensai.search_model", offer.model)
    if MujocoMojoSettings().sensai.search_model is not offer.model:
        msg = f"A project settings file or environment variable sets sensai.search_model, which outranks your global settings. Set it to {offer.model} there to use it."
        raise ValueError(msg)
    return start_indexing()


def index_if_stale() -> subprocess.Popen[bytes] | None:
    """Starts indexing when a search model is chosen and the docs or API, as they are now, have no index. Choosing the model was the yes, so nothing is asked. It reads the docs and the API, so call it off the thread that draws.

    Returns:
        The indexing process, or None when there was nothing to start.

    Raises:
        ValueError: If a settings file cannot be read.
        OSError: If the process cannot be started.

    """
    model = MujocoMojoSettings().sensai.search_model
    if model is SearchModel.NONE:
        return None
    try:
        from mujoco_mojo.utils.sensai.tools import semantic_search
        from mujoco_mojo.utils.sensai.tools.api_catalog import api_indexed
        from mujoco_mojo.utils.sensai.tools.docs_catalog import docs_indexed
    except ModuleNotFoundError:
        return None
    if not semantic_search.can_use(model) or semantic_search.is_building():
        return None
    if docs_indexed(model) and api_indexed(model):
        return None
    return start_indexing()


def stop_offering() -> None:
    """Turns the offer off for good, in the global settings."""
    MujocoMojoSettings.set_global_value("sensai.prompt_to_index", False)


def start_indexing() -> subprocess.Popen[bytes]:
    """Runs `mujoco-mojo docs index` in a process of its own, which goes on if this one exits. What it prints goes to `SEARCH_INDEX_LOG_FILE`."""
    # -P keeps the folder this was started from off the import path, which -m would put first
    command = [
        sys.executable,
        "-P",
        "-m",
        "mujoco_mojo.utils.layers.cli",
        "docs",
        "index",
    ]
    SEARCH_INDEX_LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    with SEARCH_INDEX_LOG_FILE.open("wb") as log:
        # its own group, so that Ctrl+C in this terminal does not stop it
        if sys.platform == "win32":
            process = subprocess.Popen(  # noqa: S603, this program started again
                command,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                creationflags=subprocess.CREATE_NEW_PROCESS_GROUP,
            )
        else:
            process = subprocess.Popen(  # noqa: S603, this program started again
                command,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
    # collects it when it ends, however long this process lives on
    threading.Thread(target=process.wait, daemon=True).start()
    return process
