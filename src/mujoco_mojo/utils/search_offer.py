"""
The offer Reloaded and the Dojo make, as they start, to get search by meaning ready, and what a yes does.

Nothing of SensAI's is imported until the settings say there may be something to offer, so this can be used without the `sensai` extra.
"""

from __future__ import annotations

import subprocess
import sys
import threading

from pydantic import BaseModel, ConfigDict

from mujoco_mojo.meta import SEARCH_INDEX_LOG_FILE
from mujoco_mojo.settings import MujocoMojoSettings
from mujoco_mojo.typing import SearchModel

__all__ = [
    "IndexOffer",
    "accept_offer",
    "index_offer",
    "start_indexing",
    "stop_offering",
]


class IndexOffer(BaseModel):
    """What to ask the user."""

    model_config = ConfigDict(frozen=True)

    model: SearchModel
    chosen: bool
    """Whether `sensai.search_model` already names the model, or a yes has to."""
    title: str
    message: str


def index_offer() -> IndexOffer | None:
    """
    The offer to make, or None when there is nothing to ask.

    It is made when a search model is chosen and the docs and API of this version have no index yet, and, while SensAI answers from the docs, when no model is chosen at all. It reads the docs and the API, so call it off the thread that draws.
    """
    sensai = MujocoMojoSettings().sensai
    chosen = sensai.search_model is not SearchModel.NONE
    if not sensai.prompt_to_index:
        return None
    if not chosen and not (sensai.enabled and sensai.features.docs):
        return None
    model = sensai.search_model if chosen else SearchModel.GRANITE

    try:
        from mujoco_mojo.utils.sensai.tools import semantic_search
        from mujoco_mojo.utils.sensai.tools.api_catalog import api_indexed
        from mujoco_mojo.utils.sensai.tools.docs_catalog import docs_indexed
    except ModuleNotFoundError:
        return None
    if not semantic_search.can_use(model) or semantic_search.is_building():
        return None

    if not chosen:
        return IndexOffer(
            model=model,
            chosen=False,
            title="Search the docs by meaning?",
            message="SensAI can find docs and API by what you mean, using IBM's Granite embedding model: a download of about 200 MB that runs on your machine. Indexing takes a minute or two in the background. If your organization has a policy on AI models, check that it allows this one.",
        )
    if docs_indexed(model) and api_indexed(model):
        return None
    if model is SearchModel.PROVIDER:
        served = sensai.search_provider
        message = f"{served.model_name} from {served.provider.value} has not indexed this version's docs and API yet. Their text is sent to it. This runs in the background."
    else:
        name = "Your search model" if model is SearchModel.FOLDER else str(model)
        message = f"{name} has not indexed this version's docs and API yet. It takes a minute or two in the background."
        if not semantic_search.is_downloaded(model):
            message += " The model is downloaded first."
    return IndexOffer(
        model=model, chosen=True, title="Index the docs for search?", message=message
    )


def accept_offer(offer: IndexOffer) -> subprocess.Popen[bytes]:
    """
    Names the offered model in the global settings if none was chosen, and starts indexing.

    Raises:
        ValueError: If a project settings file or an environment variable still names another model, so indexing would not use the one offered.
        OSError: If the settings cannot be written or the process cannot be started.

    """
    if not offer.chosen:
        MujocoMojoSettings.set_global_value("sensai.search_model", offer.model)
        if MujocoMojoSettings().sensai.search_model is not offer.model:
            msg = f"A project settings file or environment variable sets sensai.search_model, which outranks your global settings. Set it to {offer.model} there to use it."
            raise ValueError(msg)
    return start_indexing()


def stop_offering() -> None:
    """Turns the offer off for good, in the global settings."""
    MujocoMojoSettings.set_global_value("sensai.prompt_to_index", False)


def start_indexing() -> subprocess.Popen[bytes]:
    """Runs `mujoco-mojo docs index` in a process of its own, which goes on if this one exits. What it prints goes to `SEARCH_INDEX_LOG_FILE`."""
    command = [sys.executable, "-m", "mujoco_mojo.utils.layers.cli", "docs", "index"]
    SEARCH_INDEX_LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    with SEARCH_INDEX_LOG_FILE.open("wb") as log:
        # its own group, so that Ctrl+C in this terminal does not stop it
        if sys.platform == "win32":
            process = subprocess.Popen(
                command,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                creationflags=subprocess.CREATE_NEW_PROCESS_GROUP,
            )
        else:
            process = subprocess.Popen(
                command,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
    # collects it when it ends, however long this process lives on
    threading.Thread(target=process.wait, daemon=True).start()
    return process
