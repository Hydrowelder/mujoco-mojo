# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""What a model asks of MuJoCo's engine plugins, so a trial that is run again can be matched to the plugin it used.

The XML names a plugin by its identifier (`mujoco.sdf.torus`), not by the library that provides it, and MuJoCo has no call that says which library registered an identifier. What can be told is which libraries and packages were there to provide it, and their versions, so that is what a trial keeps: the libraries MuJoCo ships, each package that registers plugins through the `mujoco.plugins` entry point with the libraries it installed, and the libraries the model lists in `Mujoco.plugin_libraries`. A library that user code loads itself with `mujoco.mj_loadPluginLibrary` and does not list leaves nothing that MuJoCo can report, so it is not recorded.

Loading a library runs its code, so `load_plugin_libraries` is a call the user makes, or the `general.load_plugin_libraries` setting makes for them.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable
from importlib import metadata
from pathlib import Path

import mujoco

from mujoco_mojo.base import MojoBaseModel
from mujoco_mojo.mjcf import Mujoco
from mujoco_mojo.mjcf.extension import ExtensionPlugin
from mujoco_mojo.mjcf.plugin import Plugin
from mujoco_mojo.utils.log import get_logger

__all__ = [
    "PluginEntryPoint",
    "PluginLibrary",
    "PluginReport",
    "describe_plugins",
    "load_plugin_libraries",
    "load_plugin_libraries_if_allowed",
    "plugins_named",
]

logger = get_logger(__name__)

_LOADED: set[Path] = set()
"""The resolved paths of the libraries this process has loaded, so one is loaded once."""

ENTRY_POINT_GROUP = "mujoco.plugins"
"""The group a package registers a plugin under, which MuJoCo's Python package loads when it is imported."""

LIBRARY_SUFFIXES = (".so", ".dll", ".dylib")
"""What a shared library's file name has in it, including a versioned one such as `libplugin.so.1`."""


class PluginLibrary(MojoBaseModel):
    """A plugin library that was available to a model."""

    path: str
    """Where the library is."""

    sha256: str | None
    """Checksum of the library file, which tells a rebuilt library from the one that was used. `None` when the file is not there."""


class PluginEntryPoint(MojoBaseModel):
    """A package that registers plugins with MuJoCo."""

    name: str
    """Name the package gave its entry point."""

    distribution: str | None
    """Name of the package, when it is known."""

    version: str | None
    """Version of the package, when it is known."""

    libraries: list[PluginLibrary]
    """Shared libraries the package ships, one of which is the plugin."""


class PluginReport(MojoBaseModel):
    """The plugins a model names and what was there to provide them."""

    mujoco: str
    """Version of MuJoCo that compiled the model."""

    plugins: list[str]
    """Identifiers of the plugins the model names."""

    libraries: list[PluginLibrary]
    """Plugin libraries that MuJoCo loaded when it was imported."""

    entry_points: list[PluginEntryPoint]
    """Packages that register plugins."""

    declared: list[PluginLibrary]
    """Libraries the model lists in `plugin_libraries`."""


def plugins_named(model: Mujoco) -> list[str]:
    """The identifiers of the plugins `model` names, once each and sorted."""
    found: dict[str, None] = {}
    for element in model._iter_tree():
        if isinstance(element, ExtensionPlugin | Plugin) and element.plugin:
            found[str(element.plugin)] = None
    return sorted(found)


def _library(path: Path) -> PluginLibrary:
    return PluginLibrary(
        path=str(path),
        sha256=hashlib.sha256(path.read_bytes()).hexdigest()
        if path.is_file()
        else None,
    )


def _resolved(path: str | Path) -> Path:
    return Path(path).expanduser().resolve()


def load_plugin_libraries(paths: Iterable[str | Path]) -> list[Path]:
    """Loads plugin libraries into MuJoCo so that a model can name the plugins they provide.

    Loading a library runs its code. Each path is loaded once per process, and a relative path is taken from the working directory.

    Args:
        paths: The shared libraries (`.so`, `.dll`, or `.dylib`) to load.

    Returns:
        The resolved path of each library, in order.

    Raises:
        FileNotFoundError: A path is not a file.

    """
    resolved = [_resolved(path) for path in paths]
    for path in resolved:
        if not path.is_file():
            raise FileNotFoundError(f"Plugin library not found: {path}")
    for path in resolved:
        if path in _LOADED:
            continue
        mujoco.mj_loadPluginLibrary(str(path))
        _LOADED.add(path)
        logger.info(f"Loaded plugin library {path}")
    return resolved


def load_plugin_libraries_if_allowed(model: Mujoco) -> None:
    """Loads the libraries `model` lists in `plugin_libraries` when the `general.load_plugin_libraries` setting is on.

    With the setting off the libraries are left alone, and a warning says so if any of them is not loaded yet, since the model then fails to compile on the plugin it names.
    """
    pending = [
        path for path in model.plugin_libraries if _resolved(path) not in _LOADED
    ]
    if not pending:
        return

    from mujoco_mojo.settings import MujocoMojoSettings

    if MujocoMojoSettings().general.load_plugin_libraries:
        load_plugin_libraries(pending)
    else:
        logger.warning(
            f"The model lists plugin libraries that are not loaded ({', '.join(str(path) for path in pending)}). Call load_plugin_libraries() on the model, or turn on the general.load_plugin_libraries setting to load them when a model is compiled."
        )


def _shipped_libraries(
    distribution: metadata.Distribution | None,
) -> list[PluginLibrary]:
    """The shared libraries a package installed, since an entry point only names the function that loads the plugin."""
    if distribution is None:
        return []
    libraries = [
        _library(path)
        for file in distribution.files or []
        if any(suffix in LIBRARY_SUFFIXES for suffix in file.suffixes)
        if (path := Path(str(distribution.locate_file(file)))).is_file()
    ]
    return sorted(libraries, key=lambda library: library.path)


def describe_plugins(model: Mujoco) -> PluginReport | None:
    """What `model` asks of engine plugins and what was there to provide them.

    Args:
        model: The model to look at.

    Returns:
        `None` when the model names no plugin.

    """
    named = plugins_named(model)
    if not named and not model.plugin_libraries:
        return None

    libraries = [
        _library(Path(handle._name))
        for handle in mujoco.PLUGIN_HANDLES
        if Path(handle._name).is_file()
    ]
    entry_points = [
        PluginEntryPoint(
            name=entry_point.name,
            distribution=entry_point.dist.name if entry_point.dist else None,
            version=entry_point.dist.version if entry_point.dist else None,
            libraries=_shipped_libraries(entry_point.dist),
        )
        for entry_point in metadata.entry_points(group=ENTRY_POINT_GROUP)
    ]
    return PluginReport(
        mujoco=mujoco.__version__,
        plugins=named,
        libraries=sorted(libraries, key=lambda library: library.path),
        entry_points=entry_points,
        declared=[_library(_resolved(path)) for path in model.plugin_libraries],
    )
