# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

import pytest

from mujoco_mojo.mjcf.mujoco import Mujoco
from mujoco_mojo.mjcf.mujoco_attr.body import Body
from mujoco_mojo.mjcf.mujoco_attr.compiler import Compiler
from mujoco_mojo.mjcf.mujoco_attr.option import Option
from mujoco_mojo.mjcf.xml_model import XMLModel
from mujoco_mojo.typing import Angle, BodyName, EulerSeq


@pytest.fixture
def simple_mujoco() -> Mujoco:
    return Mujoco()


_TWO_BODIES = """<mujoco><worldbody>
<body name="a" pos="0 0 1"><joint name="ja" type="hinge"/><geom name="ga" size="0.1"/></body>
<body name="b" pos="1 0 1"><joint name="jb" type="hinge"/><geom name="gb" size="0.1"/></body>
</worldbody></mujoco>"""


def _kept_id(node: XMLModel) -> int:
    """The ID the object holds without asking a model."""
    return node._id_cache


def test_compiling_keeps_the_id_of_every_named_object() -> None:
    """The IDs are found when the model is compiled, so the first runtime read needs no lookup."""
    mojo = Mujoco.from_xml(_TWO_BODIES)
    bodies = mojo.worldbody.bodies
    assert [_kept_id(b) for b in bodies] == [-1, -1]

    state = mojo.prep_for_sim()

    for body in bodies:
        assert _kept_id(body) == body.get_id(state.model) != -1
    assert _kept_id(mojo.worldbody) == 0
    assert _kept_id(bodies[0].joints[0]) == 0
    assert _kept_id(bodies[1].geoms[0]) == 1


def test_compiling_again_replaces_the_id_kept_for_another_model() -> None:
    """The same objects compiled into a model that numbers them differently hold the new IDs."""
    mojo = Mujoco.from_xml(_TWO_BODIES)
    first, second = mojo.worldbody.bodies
    mojo.to_mj_model()
    assert (_kept_id(first), _kept_id(second)) == (1, 2)

    mojo.worldbody.bodies = [second, first]
    mojo.to_mj_model()

    assert (_kept_id(second), _kept_id(first)) == (1, 2)


def test_an_object_the_model_does_not_have_is_left_unresolved() -> None:
    """A name that is not in the model keeps no ID, and `get_id` still refuses it."""
    mojo = Mujoco.from_xml(_TWO_BODIES)
    stranger = Body(name=BodyName("stranger"))

    model = mojo.to_mj_model()
    stranger.cache_ids(model)

    assert _kept_id(stranger) == -1
    with pytest.raises(ValueError, match="stranger"):
        stranger.get_id(model)


@pytest.mark.parametrize("xml", ["<mujoco/>", "<mujoco><worldbody/></mujoco>"])
def test_an_empty_world_body_is_there_but_not_written(xml: str, tmp_path: Path) -> None:
    """A model always has a world body, which is left out of the XML while it holds nothing."""
    model = Mujoco.from_xml(xml)

    assert model.worldbody.bodies == []
    assert "worldbody" not in model.write_xml(tmp_path / "model.xml")
    assert model.to_mj_model().nbody == 1


def test_the_default_world_body_can_be_filled_in_place(tmp_path: Path) -> None:
    """A body added to the world body a model starts with is written, saved, and not shared with other models."""
    # two option sections make the model layered, which saves only what was set
    model = Mujoco(options=[Option(), Option()])
    model.worldbody.bodies.append(Body(name=BodyName("added")))

    assert "added" in model.write_xml(tmp_path / "model.xml")
    assert Mujoco.model_validate_json(model.model_dump_json()).worldbody.bodies
    assert Mujoco().worldbody.bodies == []


def test_compiler_degree_settings_returns_default(simple_mujoco: Mujoco) -> None:
    """compiler_degree_settings is False (radians) when no Compiler is set."""
    assert simple_mujoco.compiler_degree_settings is Angle.DEGREE


def test_compiler_degree_settings_with_degree_compiler() -> None:
    """compiler_degree_settings is True when a Compiler with angle=degree is set."""
    m = Mujoco(compilers=[Compiler(angle=Angle.RADIAN)])
    assert m.compiler_degree_settings is Angle.RADIAN


def test_compiler_degree_settings_raises_on_conflict() -> None:
    """compiler_degree_settings raises ValueError when compilers disagree on angle."""
    m = Mujoco(compilers=[Compiler(angle=Angle.DEGREE), Compiler(angle=Angle.RADIAN)])
    with pytest.raises(ValueError, match="Inconsistent compiler angle"):
        _ = m.compiler_degree_settings


def test_compiler_eulerseq_settings_with_custom_seq() -> None:
    """compiler_eulerseq_settings reflects the Compiler's eulerseq."""
    m = Mujoco(compilers=[Compiler(eulerseq=EulerSeq.xyz)])
    assert m.compiler_eulerseq_settings == EulerSeq.xyz


def test_compiler_eulerseq_settings_raises_on_conflict() -> None:
    """compiler_eulerseq_settings raises ValueError when compilers disagree on eulerseq."""
    m = Mujoco(
        compilers=[Compiler(eulerseq=EulerSeq.xyz), Compiler(eulerseq=EulerSeq.zyx)]
    )
    with pytest.raises(ValueError, match="Inconsistent compiler eulerseq"):
        _ = m.compiler_eulerseq_settings


def test_write_xml_creates_file(simple_mujoco: Mujoco, tmp_path: Path) -> None:
    """write_xml() creates a file at the given path containing valid XML."""
    out: Path = tmp_path / "model.xml"
    xml: str = simple_mujoco.write_xml(out)

    assert out.exists()
    assert "<mujoco" in xml
    content: str = out.read_text(encoding="utf-8")
    assert "<mujoco" in content


def test_write_xml_returns_pretty_xml(simple_mujoco: Mujoco, tmp_path: Path) -> None:
    """write_xml() returns the same string that was written to disk."""
    out: Path = tmp_path / "model.xml"
    returned: str = simple_mujoco.write_xml(out)
    on_disk: str = out.read_text(encoding="utf-8")
    assert returned == on_disk
