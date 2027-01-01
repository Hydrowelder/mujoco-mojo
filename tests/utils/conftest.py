# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

import logging
import re
import ssl
import urllib.error
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest
from typer.testing import CliRunner

from mujoco_mojo.typing import SearchModel
from mujoco_mojo.utils import changelog
from mujoco_mojo.utils.layers.cli import cli_app
from mujoco_mojo.utils import chat_store
from mujoco_mojo.utils.layers.reloaded.backends import studio_available
from mujoco_mojo.utils.sensai.tools import semantic_search

# these import `mujoco.studio`, which released builds of MuJoCo do not have yet
collect_ignore = [] if studio_available() else ["reloaded_studio_test.py"]

_ANSI_ESCAPE = re.compile(r"\x1b\[[0-9;]*m")


@pytest.fixture
def isolated_logging(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Runs a CLI command in a temporary directory and puts the logging state back afterwards.

    Every command calls `setup_logger`, which replaces the root logger's handlers and opens `mojo.log` in the current directory. Left alone, that writes a log into the repository and leaves the file handle open for pytest to complain about.
    """
    monkeypatch.chdir(tmp_path)
    root = logging.getLogger()
    handlers, level, propagate = list(root.handlers), root.level, root.propagate
    yield
    for handler in root.handlers:
        if handler not in handlers:
            handler.close()
    root.handlers[:] = handlers
    root.setLevel(level)
    root.propagate = propagate


@pytest.fixture(autouse=True)
def own_chats_folder(
    tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch
) -> Path:
    """Keeps SensAI's saved chats out of the user's data folder, which a test of the chat routes would otherwise write to. It is not in `tmp_path`, which some tests list."""
    folder = tmp_path_factory.mktemp("chats") / "sensai"
    monkeypatch.setattr(chat_store, "SENSAI_DIR", folder)
    return folder


@pytest.fixture(autouse=True)
def search_by_words(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keeps every search off the embedding model, which a test must not download. A test of searching by meaning chooses a model itself."""
    monkeypatch.setattr(semantic_search, "chosen_model", lambda: SearchModel.NONE)


@pytest.fixture(autouse=True)
def no_release_lookups(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keeps every test off PyPI and the CDN, which the changelog asks about new releases. A test of the changelog answers for them itself."""

    def offline(url: str, context: ssl.SSLContext | None) -> str:
        raise urllib.error.URLError("tests do not reach the network")

    monkeypatch.setattr(changelog, "_read_url", offline)
    monkeypatch.setattr(changelog, "_latest", None)
    monkeypatch.setattr(changelog, "_failures", {})


@pytest.fixture
def default_statistics(monkeypatch: pytest.MonkeyPatch) -> None:
    """Puts the `[statistics]` settings at their defaults, whatever the settings files of the machine say.

    A requirement's verdict and a metric's bounds read the pass probability, the confidence and the allowed failures from the settings, so a test that counts trials or expects a verdict fails for anyone who has changed them. An environment variable outranks the files, and a test that needs other values sets its own after this.
    """
    monkeypatch.setenv("MUJOCO_MOJO_STATISTICS__PASS_PROBABILITY", "0")
    monkeypatch.setenv("MUJOCO_MOJO_STATISTICS__CONFIDENCE", "0.95")
    monkeypatch.setenv("MUJOCO_MOJO_STATISTICS__ALLOWED_FAILURES", "0")


@pytest.fixture
def canvas_buttons() -> set[str]:
    """The names of the buttons the Signal Lab draws on its nodes, which no template holds, read from the editor's source."""
    editor = Path(__file__).parents[2] / "frontend" / "src" / "lib" / "lab" / "editor"
    source = (editor / "view.ts").read_text(encoding="utf-8")
    actions, picks = (
        re.search(rf"const {name}: [^=]+= \{{(.*?)\n\}};", source, re.DOTALL)
        for name in ("BUTTONS", "PICKS")
    )
    assert actions and picks
    names: list[str] = re.findall(r': "([^"]+)"', actions[1])
    widgets: list[str] = re.findall(r"^\s*(\w+):", picks[1], re.MULTILINE)
    return {*names, *(f"Browse {widget}" for widget in widgets)}


@pytest.fixture
def help_text() -> Callable[..., str]:
    """Returns a function that runs `mujoco-mojo <args> --help` and gives back its text without styling.

    Typer styles its help whenever `GITHUB_ACTIONS`, `FORCE_COLOR`, or `PY_COLORS` is set, and Rich highlights an option name in pieces (`-` and `-arg` separately), so a plain `"--arg" in output` check passes on a laptop and fails in CI.
    """

    def run(*args: str) -> str:
        result = CliRunner().invoke(cli_app, [*args, "--help"])
        assert result.exit_code == 0
        return _ANSI_ESCAPE.sub("", result.output)

    return run
