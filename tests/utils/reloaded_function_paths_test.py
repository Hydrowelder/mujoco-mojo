# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

import sys
from pathlib import Path

import pytest

from mujoco_mojo.utils.layers.reloaded.function_paths import (
    check_function,
    function_candidates,
    path_candidates,
)

SOURCE = """\
import json
from os import path as ospath

LIMIT = 3
RATE = compute()


def generate():
    pass


async def runtime():
    pass


class Sim:
    def step(self):
        pass

    SCALE = 2


if LIMIT:
    def late():
        pass
"""


@pytest.fixture
def root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A folder with `sim.py`, a package and a namespace folder, which is also on `sys.path`."""
    (tmp_path / "sim.py").write_text(SOURCE)
    package = tmp_path / "pkg"
    package.mkdir()
    (package / "__init__.py").write_text("def top():\n    pass\n")
    (package / "inner.py").write_text("def deep():\n    pass\n")
    (tmp_path / "loose").mkdir()
    (tmp_path / "loose" / "mod.py").write_text("def thing():\n    pass\n")
    (tmp_path / "broken.py").write_text("def oops(:\n")
    monkeypatch.setattr(sys, "path", [str(tmp_path), *sys.path])
    return tmp_path


class TestCheck:
    @pytest.mark.parametrize(
        "text",
        [
            "sim.py:generate",
            "sim.py:runtime",
            "sim.py:late",
            "sim.py:Sim",
            "sim.py:Sim.step",
            "sim.py:json",
            "sim:generate",
            "sim.generate",
            "pkg.top",
            "pkg.inner.deep",
            "pkg.inner:deep",
            "loose.mod.thing",
        ],
    )
    def test_a_function_that_is_there_is_found(self, root: Path, text: str) -> None:
        assert check_function(text, root).ok

    @pytest.mark.parametrize(
        ("text", "message"),
        [
            ("", "type a path"),
            ("sim.py:nope", "no `nope` in sim.py"),
            ("sim.py:Sim.nope", "no `nope` in class Sim"),
            ("sim.py:LIMIT", "`LIMIT` is a value, not a function"),
            ("sim.py:generate.x", "`generate` has no `x`"),
            ("sim.py:", "name the function after the colon"),
            ("sim.py", "add a colon and the function"),
            ("gone.py:generate", "file not found"),
            ("gone.generate", "module not found"),
            ("sim", "add a dot and the function"),
            ("sim.nope", "no `nope` in sim"),
            ("loose", "add a dot and the function"),
            ("broken.py:oops", "syntax error on line 1"),
            ("pkg/", "file not found"),
        ],
    )
    def test_a_function_that_is_not_there_says_why(
        self, root: Path, text: str, message: str
    ) -> None:
        result = check_function(text, root)
        assert not result.ok
        assert result.message == message

    def test_a_folder_is_not_a_file(self, root: Path) -> None:
        result = check_function("pkg:generate", root)
        assert not result.ok
        result = check_function("loose:generate", root)
        assert result.message == "a folder of modules, not a module"
        assert check_function("pkg.py:x", root).message == "file not found"

    def test_a_relative_file_is_read_from_the_root_and_not_the_working_folder(
        self,
        root: Path,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path_factory: pytest.TempPathFactory,
    ) -> None:
        monkeypatch.chdir(tmp_path_factory.mktemp("elsewhere"))
        assert check_function("sim.py:generate", root).ok

    def test_nothing_is_imported_to_check_a_file(self, root: Path) -> None:
        (root / "loud.py").write_text(
            "raise SystemExit('imported')\n\ndef f():\n    pass\n"
        )
        assert check_function("loud.py:f", root).ok
        assert "loud" not in sys.modules

    def test_an_edit_to_the_file_is_seen(self, root: Path) -> None:
        assert not check_function("sim.py:added", root).ok
        (root / "sim.py").write_text(
            SOURCE + "\n\ndef added_later_and_longer():\n    pass\n"
        )
        assert check_function("sim.py:added_later_and_longer", root).ok


class TestCandidates:
    def test_a_file_path_completes_folders_and_python_files(self, root: Path) -> None:
        assert function_candidates("s", root) == ["sim."]
        assert function_candidates("./s", root) == ["./sim.py:"]
        assert function_candidates("./", root)[:2] == ["./loose/", "./pkg/"]

    def test_a_python_file_completes_its_colon(self, root: Path) -> None:
        assert function_candidates("sim.py", root) == ["sim.py:"]

    def test_after_a_colon_the_functions_and_classes_of_the_file_are_offered(
        self, root: Path
    ) -> None:
        assert function_candidates("sim.py:g", root) == ["sim.py:generate"]
        assert function_candidates("sim.py:", root) == [
            "sim.py:generate",
            "sim.py:runtime",
            "sim.py:Sim",
            "sim.py:late",
        ]
        assert function_candidates("sim.py:Sim.s", root) == ["sim.py:Sim.step"]
        assert function_candidates("sim:ru", root) == ["sim:runtime"]

    def test_a_dotted_path_completes_modules_and_then_names(self, root: Path) -> None:
        assert function_candidates("pk", root) == ["pkg."]
        assert function_candidates("pkg.i", root) == ["pkg.inner."]
        assert function_candidates("pkg.inner.d", root) == ["pkg.inner.deep"]
        assert function_candidates("pkg.t", root) == ["pkg.top"]
        assert function_candidates("sim.g", root) == ["sim.generate"]
        assert function_candidates("sim.Sim.st", root) == ["sim.Sim.step"]

    def test_what_is_complete_is_not_offered_again(self, root: Path) -> None:
        assert function_candidates("sim.py:generate", root) == []
        assert function_candidates("sim.generate", root) == []

    def test_a_private_or_hidden_name_is_offered_only_when_asked_for(
        self, root: Path
    ) -> None:
        (root / "_hidden.py").write_text("def f():\n    pass\n")
        (root / ".dot").mkdir()
        assert "_hidden." not in function_candidates("", root)
        assert "_hidden." in function_candidates("_", root)
        assert ".dot/" not in function_candidates("./", root)

    def test_a_file_that_cannot_be_read_gives_nothing(self, root: Path) -> None:
        assert function_candidates("broken.py:o", root) == []
        assert function_candidates("gone.py:o", root) == []

    def test_the_list_is_cut(self, root: Path) -> None:
        for number in range(20):
            (root / f"many{number:02d}.py").write_text("")
        assert len(function_candidates("./many", root)) == 8


class TestPathCandidates:
    def test_any_file_is_offered_with_folders_first(self, root: Path) -> None:
        (root / "values.json").write_text("{}")
        found = path_candidates("", root)
        assert found[0] == "loose/"
        assert "values.json" in found
        assert path_candidates("val", root) == ["values.json"]

    def test_a_folder_in_the_text_is_listed(self, root: Path) -> None:
        assert path_candidates("pkg/", root) == ["pkg/__init__.py", "pkg/inner.py"]
        assert path_candidates(str(root / "pk"), root) == [str(root / "pkg") + "/"]

    def test_the_home_is_kept_as_typed(
        self, root: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("HOME", str(root))
        assert path_candidates("~/sim", root) == ["~/sim.py"]
