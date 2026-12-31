# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

import sys
from collections.abc import Iterator
from pathlib import Path

import pytest
import typer

from mujoco_mojo.utils.layers.cli import _load_func


@pytest.fixture
def add_to_sys_path(tmp_path: Path) -> Iterator[Path]:
    sys.path.insert(0, str(tmp_path))
    yield tmp_path
    sys.path.remove(str(tmp_path))


def _write_module(tmp_path: Path, name: str, source: str) -> None:
    (tmp_path / f"{name}.py").write_text(source)
    sys.modules.pop(name, None)


def test_load_func_resolves_module_function(add_to_sys_path: Path) -> None:
    _write_module(
        add_to_sys_path,
        "load_func_plain_mod",
        "def my_func():\n    return 'ok'\n",
    )

    func = _load_func("load_func_plain_mod.my_func")

    assert func() == "ok"


def test_load_func_resolves_class_method(add_to_sys_path: Path) -> None:
    _write_module(
        add_to_sys_path,
        "load_func_class_mod",
        "class MyClass:\n    def my_method(self):\n        return 'method'\n",
    )

    func = _load_func("load_func_class_mod.MyClass.my_method")

    # the unbound method, so it is called with an instance (this one does not use it)
    assert func(None) == "method"


def test_load_func_return_module(add_to_sys_path: Path) -> None:
    _write_module(
        add_to_sys_path,
        "load_func_return_mod",
        "def my_func():\n    return 'ok'\n",
    )

    func, mod = _load_func("load_func_return_mod.my_func", True)

    assert func() == "ok"
    assert mod.__name__ == "load_func_return_mod"


def test_load_func_unknown_module_reports_not_found(
    add_to_sys_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(typer.Exit):
        _load_func("totally.nonexistent.module.func")

    captured = capsys.readouterr()
    assert "Could not find module" in captured.out


def test_load_func_unknown_attribute_reports_attribute_error(
    add_to_sys_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _write_module(add_to_sys_path, "load_func_attr_mod", "x = 1\n")

    with pytest.raises(typer.Exit):
        _load_func("load_func_attr_mod.does_not_exist")

    captured = capsys.readouterr()
    assert "not found" in captured.out


def test_load_func_non_callable_reports_error(
    add_to_sys_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _write_module(add_to_sys_path, "load_func_noncallable_mod", "NOT_CALLABLE = 42\n")

    with pytest.raises(typer.Exit):
        _load_func("load_func_noncallable_mod.NOT_CALLABLE")

    captured = capsys.readouterr()
    assert "resolved to a" in captured.out
    assert "int" in captured.out


def test_load_func_syntax_error_surfaces_real_error(
    add_to_sys_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _write_module(add_to_sys_path, "load_func_syntax_error_mod", "def f(:\n    pass\n")

    with pytest.raises(typer.Exit):
        _load_func("load_func_syntax_error_mod.f")

    captured = capsys.readouterr()
    out = " ".join(captured.out.split())
    assert "Failed to import module" in out
    assert "invalid syntax" in out


def test_load_func_internal_import_error_surfaces_real_error(
    add_to_sys_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _write_module(
        add_to_sys_path,
        "load_func_bad_import_mod",
        "import totally_fake_dependency_xyz\n\n\ndef f():\n    return totally_fake_dependency_xyz\n",
    )

    with pytest.raises(typer.Exit):
        _load_func("load_func_bad_import_mod.f")

    captured = capsys.readouterr()
    assert "Failed to import module" in captured.out
    assert "totally_fake_dependency_xyz" in captured.out


@pytest.fixture
def forget_modules() -> Iterator[None]:
    """Takes the modules a test imported back out of `sys.modules` and the folders it put on `sys.path`."""
    modules, paths = set(sys.modules), list(sys.path)
    yield
    for name in set(sys.modules) - modules:
        del sys.modules[name]
    sys.path[:] = paths


def test_load_func_resolves_module_colon_attribute(add_to_sys_path: Path) -> None:
    """The entry-point form, a module and then a colon and the attribute path."""
    _write_module(
        add_to_sys_path,
        "load_func_colon_mod",
        "class MyClass:\n    def my_method(self):\n        return 'method'\n",
    )

    func, mod = _load_func("load_func_colon_mod:MyClass.my_method", True)

    assert func(None) == "method"
    assert mod.__name__ == "load_func_colon_mod"


def test_load_func_resolves_a_python_file(tmp_path: Path, forget_modules: None) -> None:
    (tmp_path / "load_func_file_mod.py").write_text("def my_func():\n    return 'ok'\n")

    func, mod = _load_func(f"{tmp_path / 'load_func_file_mod.py'}:my_func", True)

    assert func() == "ok"
    assert mod.__name__ == "load_func_file_mod"


def test_load_func_resolves_a_relative_file_with_hyphens_in_its_folders(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, forget_modules: None
) -> None:
    folder = tmp_path / "user-guides" / "my-feature"
    folder.mkdir(parents=True)
    (folder / "load_func_hyphen_mod.py").write_text(
        "class Sim:\n    def generate(self):\n        return 'generated'\n"
    )
    monkeypatch.chdir(tmp_path)

    func = _load_func("user-guides/my-feature/load_func_hyphen_mod.py:Sim.generate")

    assert func(None) == "generated"


def test_load_func_file_can_import_the_files_beside_it(
    tmp_path: Path, forget_modules: None
) -> None:
    (tmp_path / "load_func_sibling_helper.py").write_text("VALUE = 7\n")
    (tmp_path / "load_func_sibling_main.py").write_text(
        "from load_func_sibling_helper import VALUE\n\n\ndef f():\n    return VALUE\n"
    )

    func = _load_func(f"{tmp_path / 'load_func_sibling_main.py'}:f")

    assert func() == 7


def test_load_func_file_can_be_reloaded_after_an_edit(
    tmp_path: Path, forget_modules: None
) -> None:
    """Reloaded reloads the module it got, which has to find the file again by name."""
    import importlib

    file = tmp_path / "load_func_reload_mod.py"
    file.write_text("def f():\n    return 1\n")
    _, mod = _load_func(f"{file}:f", True)

    # a different length, since the bytecode of the first version is taken for the new source when the size and the second match
    file.write_text("def f():\n    return 22\n")
    importlib.reload(mod)

    assert _load_func(f"{file}:f")() == 22


def test_load_func_missing_file_reports_not_found(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(typer.Exit):
        _load_func(f"{tmp_path / 'nothing_here.py'}:f")

    assert "Could not find module" in capsys.readouterr().out


def test_load_func_file_unknown_attribute_reports_not_found(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], forget_modules: None
) -> None:
    (tmp_path / "load_func_file_attr_mod.py").write_text("def f():\n    return 1\n")

    with pytest.raises(typer.Exit):
        _load_func(f"{tmp_path / 'load_func_file_attr_mod.py'}:missing")

    assert "not found" in capsys.readouterr().out


def test_load_func_file_named_like_an_imported_module_says_so(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], forget_modules: None
) -> None:
    (tmp_path / "json.py").write_text("def f():\n    return 1\n")

    with pytest.raises(typer.Exit):
        _load_func(f"{tmp_path / 'json.py'}:f")

    assert "already imported from somewhere else" in capsys.readouterr().out


def test_load_func_colon_without_an_attribute_reports_not_found(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(typer.Exit):
        _load_func("some_module:")

    assert "Could not find module" in capsys.readouterr().out


def test_load_func_file_error_inside_surfaces_real_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], forget_modules: None
) -> None:
    (tmp_path / "load_func_file_bad_mod.py").write_text(
        "import totally_fake_dependency_xyz\n"
    )

    with pytest.raises(typer.Exit):
        _load_func(f"{tmp_path / 'load_func_file_bad_mod.py'}:f")

    captured = capsys.readouterr().out
    assert "Failed to import module" in captured
    assert "totally_fake_dependency_xyz" in captured
