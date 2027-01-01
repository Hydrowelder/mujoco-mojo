# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for what a trial records about the engine plugins its model names."""

import hashlib
import json
from pathlib import Path
from typing import Any

import mujoco
import pytest

import mujoco_mojo as mojo
import mujoco_mojo.utils.plugins as plugins
from mujoco_mojo.mjcf import Asset, Mujoco
from mujoco_mojo.mjcf.extension import Extension, ExtensionPlugin
from mujoco_mojo.mjcf.mujoco_attr.asset_attr.mesh import Mesh
from mujoco_mojo.mjcf.plugin import Plugin
from mujoco_mojo.typing import InstanceName, MeshName, PluginName
from mujoco_mojo.utils.defaults import PLUGINS_FNAME
from mujoco_mojo.utils.plugins import describe_plugins, plugins_named
from mujoco_mojo.utils.runner import MojoRunner, MonteCarloConfig

TORUS = PluginName("mujoco.sdf.torus")


def _model_with_plugins() -> Mujoco:
    return Mujoco(
        extensions=[Extension(plugins=[ExtensionPlugin(plugin=TORUS)])],
        assets=[
            Asset(
                meshes=[
                    Mesh(
                        name=MeshName("torus"),
                        plugin=Plugin(instance=InstanceName("torus")),
                    ),
                    Mesh(name=MeshName("again"), plugin=Plugin(plugin=TORUS)),
                ]
            )
        ],
    )


def test_a_model_names_each_plugin_once() -> None:
    assert plugins_named(_model_with_plugins()) == [TORUS]


def test_a_model_with_no_plugin_has_no_report() -> None:
    assert plugins_named(Mujoco()) == []
    assert describe_plugins(Mujoco()) is None


def test_the_report_says_what_was_there_to_provide_the_plugin() -> None:
    import mujoco

    report = describe_plugins(_model_with_plugins())

    assert report is not None
    assert report.mujoco == mujoco.__version__
    assert report.plugins == [TORUS]
    names = {Path(library.path).name for library in report.libraries}
    assert any("sdf" in name for name in names)
    assert all(
        library.sha256 is not None and len(library.sha256) == 64
        for library in report.libraries
    )


def test_a_package_that_registers_a_plugin_is_listed_with_its_libraries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A third party plugin is found through its package, which is also where its library is."""
    package = tmp_path / "fake_plugin"
    package.mkdir()
    (package / "__init__.py").write_text("def load(): pass\n")
    (package / "libfake.so.1").write_bytes(b"library")
    info = tmp_path / "fake_plugin-2.5.dist-info"
    info.mkdir()
    (info / "METADATA").write_text(
        "Metadata-Version: 2.1\nName: fake-plugin\nVersion: 2.5\n"
    )
    (info / "entry_points.txt").write_text(
        "[mujoco.plugins]\nfake = fake_plugin:load\n"
    )
    (info / "RECORD").write_text(
        "fake_plugin/__init__.py,,\nfake_plugin/libfake.so.1,,\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))

    report = describe_plugins(_model_with_plugins())

    assert report is not None
    (entry_point,) = [e for e in report.entry_points if e.name == "fake"]
    assert (entry_point.distribution, entry_point.version) == ("fake-plugin", "2.5")
    (library,) = entry_point.libraries
    assert Path(library.path) == package / "libfake.so.1"
    assert library.sha256 == hashlib.sha256(b"library").hexdigest()


def _plugin_generator(
    mojo_model: mojo.MojoModel, *args: Any, **kwargs: Any
) -> mojo.MojoModel:
    model = _model_with_plugins()
    mojo_model.mjcf.extensions = model.extensions
    mojo_model.mjcf.assets = model.assets
    return mojo_model


def _plain_generator(
    mojo_model: mojo.MojoModel, *args: Any, **kwargs: Any
) -> mojo.MojoModel:
    return mojo_model


def _written(workdir: Path) -> list[Path]:
    return sorted(workdir.glob(f"**/{PLUGINS_FNAME}"))


def test_a_trial_keeps_the_plugins_its_model_names(tmp_path: Path) -> None:
    MojoRunner(
        generator=_plugin_generator,
        workdir=tmp_path,
        config=MonteCarloConfig(n_trial=1, n_proc=1),
    ).run()

    (path,) = _written(tmp_path)
    saved = json.loads(path.read_text())
    assert saved["plugins"] == [TORUS]
    assert saved["libraries"]


def test_a_trial_with_no_plugin_writes_no_file(tmp_path: Path) -> None:
    MojoRunner(
        generator=_plain_generator,
        workdir=tmp_path,
        config=MonteCarloConfig(n_trial=1, n_proc=1),
    ).run()

    assert not _written(tmp_path)


class TestPluginLibraries:
    """Libraries a model lists itself, which are recorded and can be loaded."""

    @pytest.fixture
    def loaded(self, monkeypatch: pytest.MonkeyPatch) -> list[str]:
        """Stands in for MuJoCo's loader, so no library has to run, and starts with none loaded."""
        calls: list[str] = []
        monkeypatch.setattr(plugins, "_LOADED", set())
        monkeypatch.setattr(mujoco, "mj_loadPluginLibrary", calls.append)
        return calls

    @pytest.fixture
    def library(self, tmp_path: Path) -> Path:
        path = tmp_path / "libmine.so"
        path.write_bytes(b"mine")
        return path

    def test_a_real_plugin_library_loads(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """MuJoCo's own loader accepts the path, with a library that ships with it."""
        monkeypatch.setattr(plugins, "_LOADED", set())
        shipped = Path(mujoco.PLUGIN_HANDLES[0]._name)

        assert plugins.load_plugin_libraries([shipped]) == [shipped.resolve()]
        assert shipped.resolve() in plugins._LOADED

    def test_a_library_is_loaded_once_however_often_it_is_asked_for(
        self, loaded: list[str], library: Path
    ) -> None:
        plugins.load_plugin_libraries([library])
        resolved = plugins.load_plugin_libraries([str(library), library])

        assert loaded == [str(library.resolve())]
        assert resolved == [library.resolve()] * 2

    def test_a_missing_library_is_refused_before_any_is_loaded(
        self, loaded: list[str], library: Path, tmp_path: Path
    ) -> None:
        with pytest.raises(FileNotFoundError, match="nothere"):
            plugins.load_plugin_libraries([library, tmp_path / "nothere.so"])

        assert loaded == []

    def test_the_model_loads_its_own_libraries(
        self, loaded: list[str], library: Path
    ) -> None:
        Mujoco(plugin_libraries=[library]).load_plugin_libraries()

        assert loaded == [str(library.resolve())]

    def test_the_libraries_are_not_written_to_the_xml(
        self, library: Path, tmp_path: Path
    ) -> None:
        xml = Mujoco(plugin_libraries=[library]).write_xml(tmp_path / "model.xml")

        assert "plugin_libraries" not in xml
        assert "libmine" not in xml

    def test_the_libraries_survive_a_round_trip_through_json(
        self, library: Path
    ) -> None:
        model = Mujoco(plugin_libraries=[library])

        again = Mujoco.model_validate_json(model.model_dump_json())

        assert again.plugin_libraries == [library]
        assert "plugin_libraries" not in Mujoco().model_dump()

    def test_compiling_loads_them_when_the_setting_is_on(
        self, loaded: list[str], library: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("MUJOCO_MOJO_GENERAL__LOAD_PLUGIN_LIBRARIES", "true")

        Mujoco(plugin_libraries=[library]).to_mj_model()

        assert loaded == [str(library.resolve())]

    def test_compiling_leaves_them_alone_when_the_setting_is_off(
        self,
        loaded: list[str],
        library: Path,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        monkeypatch.setenv("MUJOCO_MOJO_GENERAL__LOAD_PLUGIN_LIBRARIES", "false")

        with caplog.at_level("WARNING"):
            Mujoco(plugin_libraries=[library]).to_mj_model()

        assert loaded == []
        assert "not loaded" in caplog.text

    def test_a_library_that_is_already_loaded_raises_no_warning(
        self,
        loaded: list[str],
        library: Path,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        monkeypatch.setenv("MUJOCO_MOJO_GENERAL__LOAD_PLUGIN_LIBRARIES", "false")
        model = Mujoco(plugin_libraries=[library])
        model.load_plugin_libraries()

        with caplog.at_level("WARNING"):
            model.to_mj_model()

        assert "not loaded" not in caplog.text

    def test_the_report_records_each_listed_library_with_its_checksum(
        self, library: Path, tmp_path: Path
    ) -> None:
        gone = tmp_path / "gone.so"

        report = describe_plugins(Mujoco(plugin_libraries=[library, gone]))

        assert report is not None
        assert report.plugins == []
        assert [(Path(item.path), item.sha256) for item in report.declared] == [
            (library.resolve(), hashlib.sha256(b"mine").hexdigest()),
            (gone.resolve(), None),
        ]

    def test_a_trial_keeps_the_listed_libraries(
        self, tmp_path: Path, library: Path
    ) -> None:
        def generator(
            mojo_model: mojo.MojoModel, *args: Any, **kwargs: Any
        ) -> mojo.MojoModel:
            mojo_model.mjcf.plugin_libraries = [library]
            return mojo_model

        MojoRunner(
            generator=generator,
            workdir=tmp_path / "run",
            config=MonteCarloConfig(n_trial=1, n_proc=1),
        ).run()

        (path,) = _written(tmp_path / "run")
        (declared,) = json.loads(path.read_text())["declared"]
        assert declared["sha256"] == hashlib.sha256(b"mine").hexdigest()
