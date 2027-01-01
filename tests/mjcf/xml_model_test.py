# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

import importlib
from pathlib import Path
from xml.etree.ElementTree import Element

import mujoco
import numpy as np
import pytest
from pydantic import Field

from mujoco_mojo.mjcf import Visual, VisualRGBA
from mujoco_mojo.mjcf.dependency_path import DepPath
from mujoco_mojo.mjcf.mujoco_attr.actuator_attr.base import ActuatorBase
from mujoco_mojo.mjcf.mujoco_attr.asset_attr.mesh import MeshBase
from mujoco_mojo.mjcf.mujoco_attr.asset_attr.texture import TextureBase
from mujoco_mojo.mjcf.mujoco_attr.body_attr.geom import GeomBase, GeomSphere
from mujoco_mojo.mjcf.mujoco_attr.body_attr.site import SiteBase
from mujoco_mojo.mjcf.mujoco_attr.equality_attr.equality_base import EqualityBase
from mujoco_mojo.mjcf.mujoco_attr.sensor_attr.base import SensorBase
from mujoco_mojo.mjcf.mujoco_attr.sensor_attr.base_collision import (
    SensorCollisionBase,
)
from mujoco_mojo.mjcf.mujoco_attr.tendon_attr.tendon_base import TendonBase
from mujoco_mojo.mjcf.xml_model import (
    XMLModel,
    _children_in_reference_order,
    _format_value,
)
from mujoco_mojo.typing import Angle, EulerSeq, Vec4

# --- Dummy Subclasses for Testing ---


class SubModel(XMLModel):
    tag = "sub"
    attributes = ("name", "value", "rgba")
    _mjt_obj = mujoco.mjtObj.mjOBJ_SITE  # dummy site since this is a named class

    name: str | None = None
    value: float = 0.0
    rgba: Vec4 | None = None  # Added for warn_rgba test


class ParentModel(XMLModel):
    tag = "parent"
    attributes = ("name", "sub")
    children = ("items",)
    _mjt_obj = mujoco.mjtObj.mjOBJ_BODY  # dummy site since this is a named class

    name: str = "test"
    sub: SubModel | None = None
    items: list[SubModel] = Field(default_factory=list)


class ExclusiveModel(XMLModel):
    tag = "excl"
    attributes = ("a", "b")
    __exclusive_groups__ = (("a", "b"),)
    a: int | None = None
    b: int | None = None


class MeshModel(XMLModel):
    tag = "mesh"
    attributes = ("file",)
    file: DepPath


class MeshContainer(XMLModel):
    tag = "container"
    children = ("meshes",)
    meshes: list[MeshModel] = Field(default_factory=list)


# --- Tests ---


@pytest.mark.parametrize(
    "base",
    [
        ActuatorBase,
        EqualityBase,
        GeomBase,
        MeshBase,
        SensorBase,
        SensorCollisionBase,
        SiteBase,
        TendonBase,
        TextureBase,
    ],
)
def test_a_base_class_cannot_be_created(base: type[XMLModel]) -> None:
    with pytest.raises(TypeError, match=f"{base.__name__} is a base class"):
        base()
    with pytest.raises(TypeError, match="is a base class"):
        base.model_construct()


def test_the_refusal_names_what_to_use_instead() -> None:
    with pytest.raises(TypeError, match=r"subclasses: .*GeomBox, .*GeomSphere"):
        GeomBase()

    assert GeomSphere(size=0.1).model_copy().tag == "geom"


def test_format_value() -> None:
    """Verify standard MJCF string formatting."""
    assert _format_value(True) == "true"
    assert _format_value(False) == "false"
    assert _format_value(np.asarray([1, 2, 3])) == "1 2 3"
    assert _format_value(1.23) == "1.23"


def test_basic_serialization() -> None:
    """Verify a simple model generates correct XML."""
    model = SubModel(value=1.5)
    el = model.to_xml(compiler_degrees=Angle.DEGREE, compiler_eulerseq=EulerSeq.XYZ)

    assert el.tag == "sub"
    assert el.get("value") == "1.5"


def test_exclude_default() -> None:
    """Verify that default values are omitted from XML when requested."""
    model = ParentModel(name="test")  # 'test' is default

    # With exclusion
    el_excl = model.to_xml(
        compiler_degrees=Angle.DEGREE,
        compiler_eulerseq=EulerSeq.XYZ,
        exclude_default=True,
    )
    assert "name" not in el_excl.attrib

    # Without exclusion
    el_incl = model.to_xml(
        compiler_degrees=Angle.DEGREE,
        compiler_eulerseq=EulerSeq.XYZ,
        exclude_default=False,
    )
    assert el_incl.get("name") == "test"


def test_recursive_flattening() -> None:
    """Verify that nested XMLModels in 'attributes' are flattened into the parent tag."""
    child = SubModel(value=5.0)
    parent = ParentModel(name="root", sub=child)

    el = parent.to_xml(compiler_degrees=Angle.DEGREE, compiler_eulerseq=EulerSeq.XYZ)

    # The 'value' from SubModel should now be an attribute of 'parent'
    assert el.tag == "parent"
    assert el.get("value") == "5.0"
    assert len(el) == 0  # Should not be a child element


class UnorderedGeom(XMLModel):
    """A `geom` whose attributes are listed in an order of its own, with one the reference does not have."""

    tag = "geom"
    attributes = ("rgba", "mojo_only", "size", "name")
    _mjt_obj = mujoco.mjtObj.mjOBJ_GEOM

    name: str | None = None
    size: str | None = None
    rgba: str | None = None
    mojo_only: str | None = None


def test_attributes_are_written_in_the_order_of_the_reference() -> None:
    geom = UnorderedGeom(name="g", size="1", rgba="1 1 1 1")

    element = geom.to_xml(compiler_degrees=Angle.DEGREE, compiler_eulerseq=EulerSeq.XYZ)

    assert list(element.attrib) == ["name", "size", "rgba"]


def test_an_attribute_the_reference_does_not_list_keeps_its_place() -> None:
    geom = UnorderedGeom(name="g", size="1", rgba="1 1 1 1", mojo_only="x")

    element = geom.to_xml(compiler_degrees=Angle.DEGREE, compiler_eulerseq=EulerSeq.XYZ)

    assert list(element.attrib) == ["name", "mojo_only", "size", "rgba"]


def test_the_committed_attribute_order_is_current(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The order comes from the reference that ships with MuJoCo, so an upgrade makes it stale. `scripts/gen_mjcf_attribute_order.py` rewrites it."""
    monkeypatch.syspath_prepend(str(Path(__file__).parents[2] / "scripts"))
    generator = importlib.import_module("gen_mjcf_reference_order")

    assert generator.render(generator.REFERENCE) == generator.OUTPUT.read_text(
        encoding="utf-8"
    ), (
        "mjcf/reference_order.py is out of date. Run: python scripts/gen_mjcf_reference_order.py"
    )


class _Geom(XMLModel):
    tag = "geom"


class _Site(XMLModel):
    tag = "site"


class _General(XMLModel):
    tag = "general"


class _Pid(XMLModel):
    tag = "pid"


class _Motor(XMLModel):
    tag = "motor"


class SitesBeforeGeoms(XMLModel):
    """A `body` that lists its sites ahead of its geoms, the reverse of the reference."""

    tag = "body"
    children = ("sites", "geoms")

    sites: list[_Site] = Field(default_factory=list)
    geoms: list[_Geom] = Field(default_factory=list)


class MotorsBeforeGenerals(XMLModel):
    """An `actuator` whose order of tags differs from the reference, where the order sets the ids."""

    tag = "actuator"
    children = ("pids", "motors", "generals")

    pids: list[_Pid] = Field(default_factory=list)
    motors: list[_Motor] = Field(default_factory=list)
    generals: list[_General] = Field(default_factory=list)


def _tags(model: XMLModel) -> list[str]:
    element = model.to_xml(
        compiler_degrees=Angle.DEGREE, compiler_eulerseq=EulerSeq.XYZ
    )
    return [child.tag for child in element]


def test_children_are_written_in_the_order_of_the_reference() -> None:
    body = SitesBeforeGeoms(sites=[_Site(), _Site()], geoms=[_Geom(), _Geom()])

    assert _tags(body) == ["geom", "geom", "site", "site"]


def test_children_of_one_tag_keep_the_order_they_were_given() -> None:
    children = [Element("site", n="1"), Element("geom", n="2"), Element("site", n="3")]

    ordered = _children_in_reference_order("body", children)

    assert [(c.tag, c.get("n")) for c in ordered] == [
        ("geom", "2"),
        ("site", "1"),
        ("site", "3"),
    ]


@pytest.mark.parametrize("tag", ["actuator", "sensor", "equality", "tendon"])
def test_a_parent_whose_order_sets_ids_is_not_reordered(tag: str) -> None:
    """The ids of actuators, sensors, constraints and tendons follow the order of the file across tags, so these keep the order the class writes. A model written by an older release could otherwise compile with different ids."""
    children = [Element("pid"), Element("motor"), Element("general")]

    assert _children_in_reference_order(tag, children) == children


def test_the_actuator_class_keeps_its_own_order_of_tags() -> None:
    model = MotorsBeforeGenerals(
        pids=[_Pid()], motors=[_Motor()], generals=[_General()]
    )

    assert _tags(model) == ["pid", "motor", "general"]


def test_children_serialization() -> None:
    """Verify that fields in 'children' are appended as sub-elements."""
    child1 = SubModel(value=1.0)
    child2 = SubModel(value=2.0)
    parent = ParentModel(items=[child1, child2])

    el = parent.to_xml(compiler_degrees=Angle.DEGREE, compiler_eulerseq=EulerSeq.XYZ)

    assert len(el) == 2
    assert el[0].tag == "sub"
    assert el[1].get("value") == "2.0"


def test_exclusive_groups() -> None:
    """Verify that __exclusive_groups__ raises error on collision."""
    # Valid: only one set
    ExclusiveModel(a=1)
    ExclusiveModel(b=2)

    # FIX: Use a raw string (r"...") for the regex match pattern
    with pytest.raises(ValueError, match=r"Only one of .* may be specified"):
        ExclusiveModel(a=1, b=2)


def test_invalid_names() -> None:
    """Verify MuJoCo reserved character validation."""
    # FIX: SubModel now has a 'name' field defined
    with pytest.raises(ValueError, match="Invalid name"):
        SubModel(name="bad:name")

    with pytest.raises(ValueError, match="Invalid name"):
        SubModel(name="bad/name")


def test_rgba_warning(caplog: pytest.LogCaptureFixture) -> None:
    """Verify that warn_rgba triggers a logger warning for values > 1."""
    # MuJoCo uses 0-1 range. 255 should trigger the warning validator.
    rgba_255 = np.asarray([255, 0, 0, 255])

    # This shouldn't raise an error, just log a warning
    SubModel(name="test_geom", rgba=rgba_255)

    assert "MuJoCo rgba values range from 0 to 1" in caplog.text
    assert "You entered rgba=array([255,   0,   0, 255])" in caplog.text


def test_rgba_warning_skips_a_model_of_colors(caplog: pytest.LogCaptureFixture) -> None:
    """`Visual.rgba` holds a `VisualRGBA` of several colors rather than one array, which `warn_rgba` once failed on with a `TypeError`."""
    visual = Visual(rgba=VisualRGBA(haze=np.array([0, 0, 0, 0])))

    assert visual.rgba is not None
    assert "MuJoCo rgba values range from 0 to 1" not in caplog.text


def test_exclusive_groups_none_check() -> None:
    """Verify that exclusive groups pass if neither is set."""
    # This should be valid
    model = ExclusiveModel(a=None, b=None)
    assert model.a is None and model.b is None


def test_asset_bundling(tmp_path: Path) -> None:
    """Test the asset crawler and file copying logic."""
    # Setup dummy asset
    asset_file = tmp_path / "mesh.stl"
    asset_file.write_text("dummy mesh data")

    target_dir = tmp_path / "bundle"
    rel_path = Path("assets")

    model = MeshModel(file=DepPath(asset_file))

    # Bundle it
    model.bundle_assets(target_dir, rel_path)

    # Check if file moved
    assert (target_dir / "mesh.stl").exists()
    # Check if path in model updated to the relative path
    assert model.file == rel_path / "mesh.stl"


def test_bundle_assets_threads_symlink_setting_to_copy_asset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """bundle_assets reads MujocoMojoSettings.general.symlink and passes it through to copy_asset, regardless of platform."""
    import mujoco_mojo.mjcf.xml_model as xml_model_module

    class _FakeGeneralSettings:
        symlink = True

    class _FakeSettings:
        general = _FakeGeneralSettings()

    monkeypatch.setattr(xml_model_module, "MujocoMojoSettings", _FakeSettings)

    calls: list[bool] = []

    def _fake_copy_asset(
        source: Path,
        dest_file: Path,
        known_checksum: str | None = None,
        prefer_symlinks: bool = False,
    ) -> Path:
        calls.append(prefer_symlinks)
        return dest_file

    monkeypatch.setattr(xml_model_module, "copy_asset", _fake_copy_asset)

    asset_file = tmp_path / "mesh.stl"
    asset_file.write_text("dummy mesh data")
    model = MeshModel(file=DepPath(asset_file))

    model.bundle_assets(tmp_path / "bundle", Path("assets"))

    assert calls == [True]


def test_asset_bundling_disambiguates_same_basename_conflicts(tmp_path: Path) -> None:
    """Two different-content files sharing a basename get distinct, nested destinations instead of one silently overwriting the other."""
    wood_dir = tmp_path / "textures" / "wood"
    steel_dir = tmp_path / "textures" / "steel"
    wood_dir.mkdir(parents=True)
    steel_dir.mkdir(parents=True)
    (wood_dir / "texture.png").write_text("wood content")
    (steel_dir / "texture.png").write_text("steel content")

    container = MeshContainer(
        meshes=[
            MeshModel(file=DepPath(wood_dir / "texture.png")),
            MeshModel(file=DepPath(steel_dir / "texture.png")),
        ]
    )

    target_dir = tmp_path / "bundle"
    rel_path = Path("assets")
    container.bundle_assets(target_dir, rel_path)

    wood_file, steel_file = container.meshes[0].file, container.meshes[1].file
    assert wood_file == rel_path / "wood" / "texture.png"
    assert steel_file == rel_path / "steel" / "texture.png"
    assert (target_dir / "wood" / "texture.png").read_text() == "wood content"
    assert (target_dir / "steel" / "texture.png").read_text() == "steel content"


def test_asset_bundling_dedupes_identical_content_same_basename(tmp_path: Path) -> None:
    """Two byte-identical files sharing a basename collapse to one destination and one copy, rather than being treated as a conflict."""
    dir_a, dir_b = tmp_path / "a", tmp_path / "b"
    dir_a.mkdir()
    dir_b.mkdir()
    (dir_a / "texture.png").write_text("same content")
    (dir_b / "texture.png").write_text("same content")

    container = MeshContainer(
        meshes=[
            MeshModel(file=DepPath(dir_a / "texture.png")),
            MeshModel(file=DepPath(dir_b / "texture.png")),
        ]
    )

    target_dir = tmp_path / "bundle"
    rel_path = Path("assets")
    container.bundle_assets(target_dir, rel_path)

    assert (
        container.meshes[0].file == container.meshes[1].file == rel_path / "texture.png"
    )
    assert list(target_dir.rglob("*.png")) == [target_dir / "texture.png"]


def test_subclass_validation() -> None:
    """Verify that missing fields in attributes/children are caught at class definition."""
    with pytest.raises(TypeError, match="not defined as a field"):

        class BrokenModel(XMLModel):
            tag = "broken"
            attributes = ("ghost_field",)


def test_subclass_validation_accepts_names_defined_on_a_base_class() -> None:
    """A property defined once on a base class is defined on every subclass, so subclasses can list it without repeating it."""

    class Base(XMLModel):
        tag = "base"

        @property
        def computed(self) -> str:
            return "value"

    class Derived(Base):
        attributes = ("computed",)

    assert Derived().to_xml(Angle.DEGREE, EulerSeq.XYZ).attrib["computed"] == "value"


def test_subclass_validation_still_rejects_a_name_no_class_defines() -> None:
    class Base(XMLModel):
        tag = "base"

        @property
        def computed(self) -> str:
            return "value"

    with pytest.raises(TypeError, match="'ghost' is not defined as a field"):

        class Derived(Base):
            attributes = ("computed", "ghost")


def test_flattening_collision() -> None:
    """Verify collision detection when two sub-models define the same attribute name."""

    class CollisionChild(XMLModel):
        tag = "child"
        attributes = ("name",)
        name: str = "collision"
        _mjt_obj = mujoco.mjtObj.mjOBJ_BODY

    class CollisionParent(XMLModel):
        tag = "parent"
        attributes = ("name", "child")
        name: str = "parent_name"
        child: CollisionChild
        _mjt_obj = mujoco.mjtObj.mjOBJ_BODY

    # Provide a non-default name to the parent so it's actually written to el.attrib
    p = CollisionParent(name="explicit_parent", child=CollisionChild())

    with pytest.raises(ValueError, match=r"Attribute collision while flattening"):
        # You MUST call the method that triggers the logic!
        p.to_xml(
            compiler_degrees=Angle.DEGREE,
            compiler_eulerseq=EulerSeq.XYZ,
            exclude_default=True,  # Now 'explicit_parent' will collide with child's 'collision'
        )
