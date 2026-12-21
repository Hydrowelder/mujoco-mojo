"""
A mesh made by an engine plugin, with the signed distance field plugin that ships with MuJoCo.
"""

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
INSTANCE = PluginName("torus")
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


@pytest.mark.parametrize(
    "arguments",
    [{"instance": "torus"}, {"plugin": "mujoco.sdf.torus"}],
    ids=["instance", "plugin"],
)
def test_a_plugin_needs_only_one_of_plugin_or_instance(
    arguments: dict[str, str],
) -> None:
    Plugin(**arguments)


def test_a_plugin_needs_one_of_plugin_or_instance() -> None:
    with pytest.raises(ValueError, match="at least one of"):
        Plugin()
