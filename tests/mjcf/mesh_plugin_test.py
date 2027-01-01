# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""A mesh made by an engine plugin, with the signed distance field plugin that ships with MuJoCo."""

from pathlib import Path

import pytest

from mujoco_mojo.mjcf import (
    Asset,
    Body,
    GeomSDF,
    Mujoco,
    WorldBody,
)
from mujoco_mojo.mjcf.extension import (
    Extension,
    ExtensionPlugin,
    ExtensionPluginInstance,
    ExtensionPluginInstanceConfig,
)
from mujoco_mojo.mjcf.mujoco_attr.asset_attr.mesh import Mesh
from mujoco_mojo.mjcf.plugin import Plugin
from mujoco_mojo.typing import BodyName, InstanceName, MeshName, PluginName

TORUS = PluginName("mujoco.sdf.torus")
INSTANCE = InstanceName("torus")
MESH = MeshName("torus")


def _model(mesh: Mesh) -> Mujoco:
    return Mujoco(
        extensions=[
            Extension(
                plugins=[
                    ExtensionPlugin(
                        plugin=TORUS,
                        instances=[
                            ExtensionPluginInstance(
                                name=INSTANCE,
                                configs=[
                                    ExtensionPluginInstanceConfig(
                                        key="radius1", value="0.5"
                                    ),
                                    ExtensionPluginInstanceConfig(
                                        key="radius2", value="0.1"
                                    ),
                                ],
                            )
                        ],
                    )
                ],
            )
        ],
        assets=[Asset(meshes=[mesh])],
        worldbody=WorldBody(
            bodies=[
                Body(
                    name=BodyName("b"),
                    geoms=[
                        GeomSDF(mesh=MESH, plugin=Plugin(instance=INSTANCE)),
                    ],
                )
            ]
        ),
    )


def test_a_mesh_made_by_a_plugin_compiles() -> None:
    mesh = Mesh(name=MESH, plugin=Plugin(instance=InstanceName("torus")))

    model = _model(mesh).to_mj_model()

    assert model.nmesh == 1


def test_a_mesh_names_its_plugin_without_an_instance() -> None:
    mesh = Mesh(name=MESH, plugin=Plugin(plugin=TORUS))

    model = _model(mesh).to_mj_model()

    assert model.nmesh == 1


def _implicit_model(radius: str) -> Mujoco:
    """The same torus, with the plugin declared once and configured by each element that uses it."""

    def plugin() -> Plugin:
        return Plugin(
            plugin=TORUS,
            configs=[
                ExtensionPluginInstanceConfig(key="radius1", value=radius),
                ExtensionPluginInstanceConfig(key="radius2", value="0.1"),
            ],
        )

    return Mujoco(
        extensions=[Extension(plugins=[ExtensionPlugin(plugin=TORUS)])],
        assets=[Asset(meshes=[Mesh(name=MESH, plugin=plugin())])],
        worldbody=WorldBody(
            bodies=[
                Body(
                    name=BodyName("b"),
                    geoms=[GeomSDF(mesh=MESH, plugin=plugin())],
                )
            ]
        ),
    )


def test_the_config_of_a_plugin_reaches_the_plugin() -> None:
    small = _implicit_model("0.5").to_mj_model()
    large = _implicit_model("1.0").to_mj_model()

    assert large.mesh_vert.max() > small.mesh_vert.max()


def test_the_config_of_a_plugin_is_read_back(tmp_path: Path) -> None:
    xml = _implicit_model("0.5").write_xml(tmp_path / "model.xml")

    read = Mujoco.from_xml(xml)

    (mesh,) = read.assets[0].meshes
    assert isinstance(mesh, Mesh)
    assert mesh.plugin is not None
    assert [(c.key, c.value) for c in mesh.plugin.configs] == [
        ("radius1", "0.5"),
        ("radius2", "0.1"),
    ]


def test_a_mesh_without_a_plugin_still_needs_a_file_or_vertex() -> None:
    with pytest.raises(ValueError, match="One of file or vertex"):
        Mesh(name=MESH)


def test_the_plugin_of_a_mesh_is_read_back(tmp_path: Path) -> None:
    mesh = Mesh(name=MESH, plugin=Plugin(instance=InstanceName("torus")))
    xml = _model(mesh).write_xml(tmp_path / "model.xml")

    read = Mujoco.from_xml(xml)

    (read_mesh,) = read.assets[0].meshes
    assert isinstance(read_mesh, Mesh)
    assert read_mesh.plugin == Plugin(instance=InstanceName("torus"))


def test_a_plugin_needs_only_one_of_plugin_or_instance() -> None:
    Plugin(instance=InstanceName("torus"))
    Plugin(plugin=TORUS)


def test_a_plugin_needs_one_of_plugin_or_instance() -> None:
    with pytest.raises(ValueError, match="at least one of"):
        Plugin()
