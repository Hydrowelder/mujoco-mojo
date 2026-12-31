# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

import logging
from pathlib import Path
from typing import Any, get_args

import mujoco
import numpy as np
import pytest

from mujoco_mojo.mjcf import (
    Asset,
    Body,
    Default,
    DefaultGeom,
    Frame,
    Mujoco,
    Replicate,
    WorldBody,
)
from mujoco_mojo.mjcf.mujoco_attr.asset_attr.mesh import (
    AnyMesh,
    Mesh,
    MeshBox,
    MeshCone,
    MeshCylinder,
    MeshDisc,
    MeshEllipsoid,
    MeshGrid,
    MeshHemisphere,
    MeshPlate,
    MeshSphere,
    MeshSupersphere,
    MeshTorus,
    MeshWedge,
    MeshSquare,
)
from mujoco_mojo.mjcf.mujoco_attr.asset_attr.texture import Texture, TextureBuiltIn
from mujoco_mojo.mjcf.mujoco_attr.body_attr.geom import (
    GeomBox,
    GeomCapsule,
    GeomCylinder,
    GeomEllipsoid,
    GeomHField,
    GeomMesh,
    GeomPlane,
    GeomSphere,
)
from mujoco_mojo.mjcf.mujoco_attr.body_attr.site import (
    SiteBox,
    SiteCapsule,
    SiteCylinder,
    SiteEllipsoid,
    SiteMesh,
    SiteSphere,
)
from mujoco_mojo.mjcf.mujoco_attr.equality_attr.connect import (
    EqualityConnectBody,
    EqualityConnectSite,
)
from mujoco_mojo.mjcf.mujoco_attr.equality_attr.weld import (
    EqualityWeldBody,
    EqualityWeldSite,
)
from mujoco_mojo.mjcf.pose import (
    PoseAxisAngle,
    PoseEuler,
    PoseQuat,
    PoseXYAxes,
    PoseZAxis,
)
from mujoco_mojo.typing import Angle, BodyName, EulerSeq, GeomName
from mujoco_mojo.utils.utils import to_pretty_xml

DOCS_MODELS = sorted(
    (Path(__file__).parents[2] / "docs" / "assets" / "models").glob("*/model.xml")
)

# written the way another tool would: no `type` on a sphere, short forms, no defaults spelled out
HAND_WRITTEN = """
<mujoco model="hand">
  <compiler angle="radian" eulerseq="XYZ"/>
  <option timestep="0.002"/>
  <asset>
    <texture name="grid" type="2d" builtin="checker" width="64" height="64" rgb1=".1 .2 .3" rgb2=".2 .3 .4"/>
    <material name="floor" texture="grid" texrepeat="4 4"/>
    <mesh name="tetra" vertex="0 0 0 1 0 0 0 1 0 0 0 1"/>
  </asset>
  <worldbody>
    <light pos="0 0 3" dir="0 0 -1"/>
    <geom name="floor" type="plane" size="2 2 .1" material="floor"/>
    <body name="arm" pos="0 0 1" euler="0 0 1.5707963">
      <joint name="hinge" axis="0 1 0"/>
      <geom type="capsule" fromto="0 0 0 0 0 .5" size=".05"/>
      <site name="tip" pos="0 0 .5" size=".02"/>
      <body name="forearm" pos="0 0 .5" axisangle="0 1 0 .5">
        <joint name="elbow" axis="0 1 0"/>
        <geom type="box" size=".03 .03 .2" pos="0 0 .2"/>
        <geom size=".01"/>
        <geom type="mesh" mesh="tetra"/>
      </body>
    </body>
  </worldbody>
  <actuator>
    <motor name="drive" joint="hinge" gear="2"/>
  </actuator>
  <sensor>
    <jointpos name="angle" joint="hinge"/>
  </sensor>
</mujoco>
"""


def compiled(model: mujoco.MjModel) -> bytes:
    """The compiled model as MuJoCo saves it, which two models share only if every number and name in them agrees."""
    buffer = np.empty(mujoco.mj_sizeModel(model), dtype=np.uint8)
    mujoco.mj_saveModel(model, None, buffer)
    return bytes(buffer)


def written(model: Mujoco) -> str:
    return to_pretty_xml(
        model.to_xml(
            compiler_degrees=model.compiler_degree_settings,
            compiler_eulerseq=model.compiler_eulerseq_settings,
        )
    )


def body_with(attrs: str) -> Any:
    """The one body of a model that has only that."""
    model = Mujoco.from_xml(
        f"<mujoco><worldbody><body {attrs}/></worldbody></mujoco>", strict=True
    )
    assert model.worldbody is not None
    return model.worldbody.bodies[0]


def test_the_docs_models_are_found() -> None:
    assert DOCS_MODELS


@pytest.mark.parametrize("path", DOCS_MODELS, ids=lambda path: path.parent.name)
def test_a_model_mojo_wrote_compiles_to_the_same_model_when_read_back(
    path: Path,
) -> None:
    """The two docs models cover meshes, textures, sensors, frames, joints and a compiler setting."""
    original = mujoco.MjModel.from_xml_path(str(path))

    assert compiled(Mujoco.from_xml(path).to_mj_model()) == compiled(original)


@pytest.mark.parametrize("path", DOCS_MODELS, ids=lambda path: path.parent.name)
def test_writing_what_was_read_and_reading_it_again_changes_nothing(
    path: Path,
) -> None:
    once = written(Mujoco.from_xml(path))

    assert written(Mujoco.from_xml(once)) == once


def test_xml_written_by_hand_compiles_to_the_same_model() -> None:
    model = Mujoco.from_xml(HAND_WRITTEN)

    assert model.model == "hand"
    assert compiled(model.to_mj_model()) == compiled(
        mujoco.MjModel.from_xml_string(HAND_WRITTEN)
    )


def test_a_geom_with_no_type_is_a_sphere() -> None:
    model = Mujoco.from_xml(HAND_WRITTEN)

    assert model.worldbody is not None
    forearm = model.worldbody.bodies[0].bodies[0]
    assert [type(geom) for geom in forearm.geoms] == [GeomBox, GeomSphere, GeomMesh]


@pytest.mark.parametrize(
    ("attrs", "expected"),
    [
        pytest.param('type="plane" size="1 1 .1"', GeomPlane, id="plane"),
        pytest.param('type="hfield" hfield="h"', GeomHField, id="hfield"),
        pytest.param('type="sphere" size=".1"', GeomSphere, id="sphere"),
        pytest.param('type="capsule" size=".1 .2"', GeomCapsule, id="capsule"),
        pytest.param('type="ellipsoid" size=".1 .2 .3"', GeomEllipsoid, id="ellipsoid"),
        pytest.param('type="cylinder" size=".1 .2"', GeomCylinder, id="cylinder"),
        pytest.param('type="box" size=".1 .2 .3"', GeomBox, id="box"),
        pytest.param('type="mesh" mesh="m"', GeomMesh, id="mesh"),
    ],
)
def test_each_kind_of_geom_is_read_as_its_class(attrs: str, expected: type) -> None:
    model = Mujoco.from_xml(f"<mujoco><worldbody><geom {attrs}/></worldbody></mujoco>")

    assert model.worldbody is not None
    assert type(model.worldbody.geoms[0]) is expected


@pytest.mark.parametrize(
    ("attrs", "expected"),
    [
        pytest.param('size=".1"', SiteSphere, id="sphere-by-default"),
        pytest.param('type="capsule" size=".1 .2"', SiteCapsule, id="capsule"),
        pytest.param('type="ellipsoid" size=".1 .2 .3"', SiteEllipsoid, id="ellipsoid"),
        pytest.param('type="cylinder" size=".1 .2"', SiteCylinder, id="cylinder"),
        pytest.param('type="box" size=".1 .2 .3"', SiteBox, id="box"),
        pytest.param('type="mesh" mesh="m"', SiteMesh, id="mesh"),
    ],
)
def test_each_kind_of_site_is_read_as_its_class(attrs: str, expected: type) -> None:
    model = Mujoco.from_xml(f"<mujoco><worldbody><site {attrs}/></worldbody></mujoco>")

    assert model.worldbody is not None
    assert type(model.worldbody.sites[0]) is expected


@pytest.mark.parametrize(
    ("attrs", "expected"),
    [
        pytest.param("", PoseQuat, id="none"),
        pytest.param('quat="1 0 0 0"', PoseQuat, id="quat"),
        pytest.param('axisangle="0 0 1 90"', PoseAxisAngle, id="axisangle"),
        pytest.param('xyaxes="1 0 0 0 1 0"', PoseXYAxes, id="xyaxes"),
        pytest.param('zaxis="0 0 1"', PoseZAxis, id="zaxis"),
        pytest.param('euler="0 0 90"', PoseEuler, id="euler"),
    ],
)
def test_the_orientation_attribute_picks_the_pose(attrs: str, expected: type) -> None:
    body = body_with(f'pos="1 2 3" {attrs}')

    assert type(body.pose) is expected
    np.testing.assert_array_equal(body.pose.pos, (1, 2, 3))


def test_a_body_with_no_pose_attributes_keeps_the_default_pose() -> None:
    assert body_with('name="b"').pose == PoseQuat()


def test_the_compilers_angle_and_euler_sequence_go_to_the_orientations() -> None:
    model = Mujoco.from_xml(
        '<mujoco><compiler angle="radian" eulerseq="ZYX"/>'
        '<worldbody><body euler="0 0 1"/></worldbody></mujoco>'
    )

    assert model.worldbody is not None
    pose = model.worldbody.bodies[0].pose
    assert isinstance(pose, PoseEuler)
    assert pose.angle is Angle.RADIAN
    assert pose.eulerseq == EulerSeq("ZYX")


def test_angles_are_degrees_when_there_is_no_compiler() -> None:
    pose = body_with('euler="0 0 90"').pose

    assert isinstance(pose, PoseEuler)
    assert pose.angle is Angle.DEGREE


def test_the_compilers_must_agree_on_the_angle() -> None:
    with pytest.raises(ValueError, match="Inconsistent compiler angle"):
        Mujoco.from_xml(
            '<mujoco><compiler angle="radian"/><compiler angle="degree"/></mujoco>'
        )


def test_connects_and_welds_are_read_by_what_they_join() -> None:
    model = Mujoco.from_xml(
        """
        <mujoco><equality>
          <connect body1="a" body2="b" anchor="0 0 0"/>
          <connect site1="s" site2="t"/>
          <weld body1="a"/>
          <weld site1="s" site2="t"/>
        </equality></mujoco>
        """
    )

    equality = model.equalities[0]
    assert [type(c) for c in equality.connects] == [
        EqualityConnectBody,
        EqualityConnectSite,
    ]
    assert [type(w) for w in equality.welds] == [EqualityWeldBody, EqualityWeldSite]


def test_a_texture_is_built_in_when_its_builtin_is_not_none() -> None:
    model = Mujoco.from_xml(
        """
        <mujoco><asset>
          <texture name="a" type="2d" builtin="checker" width="8" height="8"/>
          <texture name="b" type="2d" builtin="none" file="b.png"/>
          <texture name="c" type="2d" file="c.png"/>
        </asset></mujoco>
        """
    )

    assert [type(t) for t in model.assets[0].textures] == [
        TextureBuiltIn,
        Texture,
        Texture,
    ]


def test_a_mesh_may_say_builtin_none() -> None:
    model = Mujoco.from_xml(
        '<mujoco><asset><mesh name="m" builtin="none" file="m.stl"/></asset></mujoco>'
    )

    assert type(model.assets[0].meshes[0]) is Mesh


SPACING = np.array((0.1, 0.2, 0.3))
BUILTIN_MESHES: list[AnyMesh] = [
    MeshSphere(name="m", subdivision=2),
    MeshHemisphere(name="m", resolution=3),
    MeshCone(name="m", nvert=5, radius=0.5),
    MeshSupersphere(name="m", resolution=4, e=1.5, n=2.5),
    MeshTorus(name="m", resolution=4, radius=0.5, s=1.5, t=2.5),
    MeshWedge(
        name="m", res_phi=3, res_theta=4, fov_phi=60.0, fov_theta=40.0, gamma=0.5
    ),
    MeshPlate(name="m", res_x=3, res_y=4),
    MeshGrid(name="m", count=(3, 4, 5), spacing=SPACING),
    MeshBox(name="m", count=(3, 4, 5), spacing=SPACING, dim=3),
    MeshCylinder(name="m", count=(3, 4, 5), spacing=SPACING, dim=3),
    MeshEllipsoid(name="m", count=(3, 4, 5), spacing=SPACING, dim=3),
    MeshSquare(name="m", count=(3, 4, 1), spacing=SPACING),
    MeshDisc(name="m", count=(3, 4, 1), spacing=SPACING),
]


@pytest.mark.parametrize(
    "mesh", BUILTIN_MESHES, ids=lambda mesh: type(mesh).__name__.removeprefix("Mesh")
)
def test_a_builtin_mesh_is_read_back_from_its_params(mesh: AnyMesh) -> None:
    """`params` packs the shape's own fields into one attribute, and reading it unpacks them."""
    xml = written(Mujoco(assets=[Asset(meshes=[mesh])]))

    read = Mujoco.from_xml(xml).assets[0].meshes[0]

    assert type(read) is type(mesh)
    for name in type(mesh).non_xml_fields:
        np.testing.assert_array_equal(getattr(read, name), getattr(mesh, name))


def test_every_builtin_mesh_is_covered_above() -> None:
    """The meshes above are every member of the mesh union but the one that is not built in, so a new one fails here until it is added."""
    builtin = set(get_args(get_args(AnyMesh)[0])) - {Mesh}

    assert len(builtin) == 13
    assert {type(mesh) for mesh in BUILTIN_MESHES} == builtin


def test_a_str_is_xml_and_not_a_file_name() -> None:
    with pytest.raises(ValueError, match="pass a Path to read a file"):
        Mujoco.from_xml("model.xml")


def test_xml_that_is_not_well_formed_is_refused() -> None:
    with pytest.raises(ValueError, match="not well formed"):
        Mujoco.from_xml("<mujoco><worldbody></mujoco>")


def test_xml_that_defines_entities_is_refused() -> None:
    # entities that expand into each other are how a small file exhausts memory
    with pytest.raises(ValueError, match="EntitiesForbidden"):
        Mujoco.from_xml(
            '<!DOCTYPE mujoco [<!ENTITY a "aaaa">]><mujoco model="&a;"></mujoco>'
        )


def test_the_root_has_to_be_a_mujoco_element() -> None:
    with pytest.raises(
        ValueError, match="Expected a <mujoco> element but found <body>"
    ):
        Mujoco.from_xml("<body/>")


def test_everything_that_cannot_be_read_is_listed_at_once() -> None:
    with pytest.raises(ValueError) as error:
        Mujoco.from_xml(
            """
            <mujoco>
              <gadget/>
              <worldbody>
                <body name="arm"><geom size="1" nonsense="2"/></body>
                <geom type="blob"/>
              </worldbody>
            </mujoco>
            """
        )

    message = str(error.value)
    assert "mujoco/gadget[0]: unsupported element" in message
    assert (
        "mujoco/worldbody[0]/body 'arm'/geom[0]: unsupported attribute 'nonsense'"
        in message
    )
    assert "mujoco/worldbody[0]/geom[0]: type 'blob' is not one of" in message
    assert "strict=False" in message


def test_what_cannot_be_read_is_dropped_when_not_strict(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    # a logger from `get_logger` does not propagate, which is where caplog listens
    monkeypatch.setattr(
        logging.getLogger("mujoco_mojo.mjcf.xml_reader"), "propagate", True
    )
    xml = (
        '<mujoco><gadget/><worldbody><geom size="2" nonsense="3"/></worldbody></mujoco>'
    )

    with caplog.at_level(logging.WARNING, logger="mujoco_mojo.mjcf.xml_reader"):
        model = Mujoco.from_xml(xml, strict=False)

    assert model.worldbody is not None
    geom = model.worldbody.geoms[0]
    assert isinstance(geom, GeomSphere)
    assert geom.size == 2
    assert "mujoco/gadget[0]: unsupported element" in caplog.text
    assert "unsupported attribute 'nonsense'" in caplog.text


def test_an_element_that_may_appear_once_cannot_appear_twice() -> None:
    inertial = '<inertial pos="0 0 0" mass="1"/>'

    with pytest.raises(ValueError, match="only one is allowed"):
        Mujoco.from_xml(
            f"<mujoco><worldbody><body>{inertial}{inertial}</body></worldbody></mujoco>"
        )


def test_repeated_worldbodies_are_merged() -> None:
    model = Mujoco.from_xml(
        '<mujoco><worldbody><geom size="1"/></worldbody><worldbody><geom size="2"/></worldbody></mujoco>',
        strict=True,
    )

    assert model.worldbody is not None
    assert [geom.size for geom in model.worldbody.geoms] == [1, 2]


def test_an_array_mujoco_lets_be_short_is_kept_as_written() -> None:
    model = Mujoco.from_xml(
        '<mujoco><worldbody><geom size="1" friction="0.5"/></worldbody></mujoco>',
        strict=True,
    )

    assert 'friction="0.5"' in written(model)
    # MuJoCo fills the rest with its own defaults
    assert model.to_mj_model().geom_friction[0].tolist() == [0.5, 0.005, 0.0001]


def test_a_single_number_for_a_field_with_an_array_default_is_written() -> None:
    xml = '<mujoco><deformable><flex name="f" dim="1" body="world" vertex="0 0 0 1 0 0" element="0 1"><elasticity yield="0.01"/></flex></deformable></mujoco>'

    model = Mujoco.from_xml(xml, strict=True)

    assert 'yield="0.01"' in written(model)


def test_an_array_longer_than_mujoco_takes_is_refused() -> None:
    with pytest.raises(ValueError, match="friction"):
        Mujoco.from_xml(
            '<mujoco><worldbody><geom size="1" friction="1 2 3 4"/></worldbody></mujoco>',
            strict=True,
        )


def test_a_list_of_whole_numbers_is_read() -> None:
    model = Mujoco.from_xml(
        '<mujoco><deformable><skin name="s" vertex="0 0 0 1 0 0 0 1 0" face="0 1 2"/></deformable></mujoco>',
        strict=True,
    )

    face = model.deformables[0].skins[0].face
    assert face is not None
    assert face.tolist() == [0, 1, 2]


SPATIAL_TENDON = """
<mujoco model="spatial">
  <worldbody>
    <site name="a" pos="0 0 1"/>
    <site name="b" pos="0 0 2"/>
    <site name="c" pos="1 0 1"/>
    <site name="d" pos="1 0 2"/>
  </worldbody>
  <tendon>
    <spatial name="t">
      <site site="a"/>
      <site site="b"/>
      <pulley divisor="2"/>
      <site site="c"/>
      <site site="d"/>
    </spatial>
  </tendon>
</mujoco>
"""


MIXED_SECTIONS = """
<mujoco model="mixed">
  <worldbody>
    <body><joint name="j" type="slide"/><geom size="0.1"/><site name="a"/></body>
    <site name="b" pos="1 0 0"/>
  </worldbody>
  <tendon>
    <fixed name="f1"><joint joint="j" coef="1"/></fixed>
    <spatial name="s"><site site="a"/><site site="b"/></spatial>
    <fixed name="f2"><joint joint="j" coef="2"/></fixed>
  </tendon>
  <equality>
    <joint name="e1" joint1="j"/>
    <tendon name="e2" tendon1="f1"/>
    <joint name="e3" joint1="j"/>
  </equality>
  <actuator>
    <motor name="m" joint="j"/>
    <general name="g" joint="j"/>
    <motor name="n" joint="j"/>
  </actuator>
  <sensor>
    <jointvel joint="j"/>
    <jointpos joint="j"/>
    <jointvel joint="j"/>
  </sensor>
  <keyframe><key ctrl="1 2 3"/></keyframe>
</mujoco>
"""


def test_a_section_that_mixes_kinds_keeps_its_order() -> None:
    model = Mujoco.from_xml(MIXED_SECTIONS, strict=True)

    assert compiled(model.to_mj_model()) == compiled(
        mujoco.MjModel.from_xml_string(MIXED_SECTIONS)
    )


def test_a_problem_is_numbered_from_the_start_of_its_section() -> None:
    xml = '<mujoco><actuator><motor joint="j"/><general joint="j"/><motor joint="j" nonsense="1"/></actuator></mujoco>'

    with pytest.raises(ValueError, match=r"actuator\[0\]/motor\[1\]: unsupported"):
        Mujoco.from_xml(xml)


def test_a_spatial_tendons_path_keeps_its_order() -> None:
    model = Mujoco.from_xml(SPATIAL_TENDON, strict=True)

    assert compiled(model.to_mj_model()) == compiled(
        mujoco.MjModel.from_xml_string(SPATIAL_TENDON)
    )


def test_a_value_that_is_not_a_number_names_its_attribute() -> None:
    with pytest.raises(ValueError, match="attribute 'pos'"):
        body_with('pos="1 two 3"')


MESH_XML = '<mujoco>{compiler}<asset><mesh name="m" file="{file}"/></asset></mujoco>'


@pytest.mark.parametrize(
    ("compiler", "file", "expected"),
    [
        pytest.param("", "m.stl", "m.stl", id="beside-the-xml"),
        pytest.param(
            '<compiler meshdir="assets"/>', "m.stl", "assets/m.stl", id="meshdir"
        ),
        pytest.param(
            '<compiler assetdir="assets" meshdir="meshes"/>',
            "m.stl",
            "meshes/m.stl",
            id="meshdir-beats-assetdir",
        ),
        pytest.param(
            '<compiler meshdir="assets" strippath="true"/>',
            "deep/m.stl",
            "assets/m.stl",
            id="strippath",
        ),
        pytest.param("", "/elsewhere/m.stl", None, id="absolute-is-kept"),
    ],
)
def test_a_files_relative_paths_are_completed_from_its_own_folder(
    tmp_path: Path, compiler: str, file: str, expected: str | None
) -> None:
    xml = tmp_path / "model.xml"
    xml.write_text(MESH_XML.format(compiler=compiler, file=file), encoding="utf-8")

    mesh = Mujoco.from_xml(xml).assets[0].meshes[0]

    assert isinstance(mesh, Mesh)
    assert mesh.file == (Path(file) if expected is None else tmp_path / expected)


CLASSES = """
<mujoco model="classes">
  <asset>
    <mesh name="tetra" vertex="0 0 0 1 0 0 0 1 0 0 0 1"/>
  </asset>
  <default>
    <joint type="slide" damping="2"/>
    <default class="arm">
      <geom type="capsule" size=".05 .2" rgba="1 0 0 1"/>
      <motor ctrllimited="true" ctrlrange="-1 1"/>
      <default class="ball">
        <geom type="sphere" size=".1"/>
      </default>
    </default>
    <default class="shell">
      <geom type="mesh" mesh="tetra"/>
      <site type="box" size=".1 .1 .1"/>
    </default>
  </default>
  <worldbody>
    <body childclass="arm">
      <joint name="j"/>
      <geom/>
      <geom class="ball" pos="1 0 0"/>
      <geom class="shell" pos="2 0 0"/>
      <site name="s" class="shell"/>
      <body pos="0 0 1">
        <geom size=".02 .1"/>
      </body>
    </body>
  </worldbody>
  <actuator>
    <motor name="m" joint="j" class="arm"/>
  </actuator>
</mujoco>
"""


def test_default_classes_compile_to_the_same_model() -> None:
    model = Mujoco.from_xml(CLASSES, strict=True)

    assert compiled(model.to_mj_model()) == compiled(
        mujoco.MjModel.from_xml_string(CLASSES)
    )
    once = written(model)
    assert written(Mujoco.from_xml(once, strict=True)) == once


def test_an_element_of_a_class_holds_only_what_the_file_sets_on_it() -> None:
    model = Mujoco.from_xml(CLASSES, strict=True)

    assert model.worldbody is not None
    geoms = model.worldbody.bodies[0].geoms
    assert [type(geom) for geom in geoms] == [GeomCapsule, GeomSphere, GeomMesh]
    # its size comes from the childclass, so it has to name that class
    assert geoms[0].class_ == "arm"
    xml = written(model)
    assert xml.count("rgba=") == 1
    assert "condim=" not in xml


def test_default_classes_survive_being_saved_as_json() -> None:
    model = Mujoco.from_xml(CLASSES, strict=True)

    loaded = Mujoco.model_validate_json(model.model_dump_json())

    assert written(loaded) == written(model)


def test_a_class_supplies_what_an_element_leaves_out() -> None:
    model = Mujoco(
        defaults=[Default(geom=DefaultGeom(size=0.2))],
        worldbody=WorldBody(geoms=[GeomSphere(class_="main")]),
    )

    assert model.to_mj_model().geom_size[0][0] == 0.2


def test_a_default_class_cannot_name_an_element() -> None:
    with pytest.raises(ValueError, match="cannot set the name of a geom"):
        DefaultGeom(name=GeomName("floor"))


def test_a_nested_default_class_needs_a_name() -> None:
    with pytest.raises(ValueError, match="needs a class"):
        Default(defaults=[Default()])


def test_an_actuators_actdim_is_written_as_a_whole_number() -> None:
    xml = '<mujoco><actuator><general joint="j" dyntype="integrator" actdim="1"/></actuator></mujoco>'

    assert 'actdim="1"' in written(Mujoco.from_xml(xml, strict=True))


def test_disabled_actuator_groups_are_written_as_a_list() -> None:
    xml = '<mujoco><option actuatorgroupdisable="2 0"/></mujoco>'

    assert 'actuatorgroupdisable="0 2"' in written(Mujoco.from_xml(xml, strict=True))


def write_files(folder: Path, files: dict[str, str]) -> Path:
    """Writes each XML file under `folder`, and gives the path of `model.xml`."""
    for name, text in files.items():
        path = folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return folder / "model.xml"


# `arm.xml` is found beside the model, and `hand.xml` only beside `arm.xml`
INCLUDING = {
    "model.xml": """
        <mujoco>
          <include file="parts/options.xml"/>
          <worldbody>
            <body><include file="parts/arm.xml"/></body>
          </worldbody>
        </mujoco>
    """,
    "parts/options.xml": '<mujocoinclude><compiler angle="radian"/><default><geom size="0.2"/></default></mujocoinclude>',
    "parts/arm.xml": '<mujoco><joint name="j"/><geom euler="0 0 1.5" type="box" size="1 2 3"/><include file="hand.xml"/></mujoco>',
    "parts/hand.xml": '<mujoco><body pos="0 0 1"><geom/></body></mujoco>',
}


def test_included_files_take_the_place_of_their_include(tmp_path: Path) -> None:
    path = write_files(tmp_path, INCLUDING)

    model = Mujoco.from_xml(path, strict=True)

    assert compiled(model.to_mj_model()) == compiled(
        mujoco.MjModel.from_xml_path(str(path))
    )
    assert "<include" not in written(model)


def test_an_asset_is_found_beside_the_included_file_that_names_it(
    tmp_path: Path,
) -> None:
    path = write_files(
        tmp_path,
        {
            "model.xml": '<mujoco><include file="parts/assets.xml"/></mujoco>',
            "parts/assets.xml": '<mujoco><asset><mesh name="near" file="near.stl"/><mesh name="far" file="far.stl"/></asset></mujoco>',
            "parts/near.stl": "",
        },
    )

    meshes = Mujoco.from_xml(path).assets[0].meshes

    assert isinstance(meshes[0], Mesh)
    assert meshes[0].file == tmp_path / "parts" / "near.stl"
    # a file that is not there is completed as any other is
    assert isinstance(meshes[1], Mesh)
    assert meshes[1].file == tmp_path / "far.stl"


def test_the_includes_of_xml_text_are_found_from_the_working_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_files(tmp_path, {"sphere.xml": '<mujoco><geom size="1"/></mujoco>'})
    monkeypatch.chdir(tmp_path)

    model = Mujoco.from_xml(
        '<mujoco><worldbody><include file="sphere.xml"/></worldbody></mujoco>'
    )

    assert model.worldbody is not None
    assert len(model.worldbody.geoms) == 1


@pytest.mark.parametrize(
    ("include", "part", "message"),
    [
        pytest.param("<include/>", "", "takes a file", id="no-file"),
        pytest.param(
            '<include file="part.xml"><geom/></include>',
            "<mujoco/>",
            "takes a file and nothing else",
            id="children",
        ),
        pytest.param(
            '<include file="gone.xml"/>', "<mujoco/>", "was not found", id="missing"
        ),
        pytest.param(
            '<include file="part.xml"/>', "<mujoco/>", "holds no elements", id="empty"
        ),
        pytest.param(
            '<include file="part.xml"/>', "<mujoco>", "not well formed", id="broken"
        ),
        pytest.param(
            '<include file="part.xml"/><include file="part.xml"/>',
            "<mujoco><option/></mujoco>",
            "included more than once",
            id="twice",
        ),
        pytest.param(
            '<include file="part.xml"/>',
            '<mujoco><include file="model.xml"/></mujoco>',
            "included more than once",
            id="itself",
        ),
    ],
)
def test_an_include_mujoco_refuses_is_refused(
    tmp_path: Path, include: str, part: str, message: str
) -> None:
    path = write_files(
        tmp_path, {"model.xml": f"<mujoco>{include}</mujoco>", "part.xml": part}
    )

    with pytest.raises(ValueError, match=message):
        Mujoco.from_xml(path, strict=False)


REPLICATED = """
<mujoco model="replicated">
  <default>
    <default class="ball">
      <geom size=".05"/>
    </default>
  </default>
  <worldbody>
    <body pos="0 0 2">
      <freejoint/>
      <geom name="bulb" size=".3"/>
      <site name="bulb"/>
    </body>
    <replicate count="3" offset="0 1 0" euler="0 0 20">
      <body pos="0 0 1">
        <freejoint/>
        <site name="a"/>
        <geom size=".1"/>
      </body>
      <replicate count="2" sep="-" offset="1 0 0" childclass="ball">
        <geom name="alice"/>
      </replicate>
    </replicate>
  </worldbody>
  <tendon>
    <spatial>
      <site site="a"/>
      <geom geom="bulb" sidesite="bulb"/>
      <site site="bulb"/>
    </spatial>
  </tendon>
  <sensor>
    <framepos objtype="site" objname="a"/>
  </sensor>
</mujoco>
"""


def test_a_replicate_is_kept_and_compiles_to_the_same_model() -> None:
    model = Mujoco.from_xml(REPLICATED, strict=True)

    once = written(model)
    assert once.count("<replicate ") == 2
    assert written(Mujoco.from_xml(once, strict=True)) == once
    assert compiled(model.to_mj_model()) == compiled(
        mujoco.MjModel.from_xml_string(REPLICATED)
    )


def test_a_replicate_is_written_after_the_bodies_beside_it() -> None:
    model = Mujoco(
        worldbody=WorldBody(
            replicates=[
                Replicate(
                    count=2,
                    offset=np.array((1, 0, 0)),
                    geoms=[GeomSphere(name=GeomName("ball"), size=0.1)],
                )
            ],
            bodies=[Body(geoms=[GeomSphere(size=0.2)])],
        )
    )

    xml = written(model)

    assert xml.index("<body") < xml.index("<replicate")
    compiled_model = model.to_mj_model()
    assert compiled_model.geom("ball0").pos.tolist() == [0, 0, 0]
    assert compiled_model.geom("ball1").pos.tolist() == [1, 0, 0]


def test_the_bodies_of_a_replicate_are_not_walked() -> None:
    model = Mujoco.from_xml(REPLICATED, strict=True)

    assert model.worldbody is not None
    assert len(model.worldbody.walk_bodies()) == 1


def test_a_flexcomps_origin_is_written_even_at_zero() -> None:
    xml = '<mujoco><worldbody><flexcomp name="f" type="mesh" file="cap.obj" dim="3" origin="0 0 0"/></worldbody></mujoco>'

    assert 'origin="0.0 0.0 0.0"' in written(Mujoco.from_xml(xml, strict=True))


def test_text_has_no_folder_so_its_relative_paths_stay_as_written() -> None:
    mesh = (
        Mujoco.from_xml(
            MESH_XML.format(compiler='<compiler meshdir="assets"/>', file="m.stl")
        )
        .assets[0]
        .meshes[0]
    )

    assert isinstance(mesh, Mesh)
    assert mesh.file == Path("m.stl")


CUSTOM = """
<mujoco>
  <custom>
    <numeric name="one" data="4"/>
    <numeric name="padded" size="5" data="1 2"/>
    <numeric name="zeros" size="3"/>
    <text name="lines" data="one&#10;two"/>
    <text name="block">
      <![CDATA[a < b]]>
    </text>
    <tuple name="pair">
      <element objtype="body" objname="arm" prm="0.5"/>
      <element objtype="geom" objname="ball"/>
    </tuple>
  </custom>
  <worldbody>
    <body name="arm"><geom name="ball" size="1"/></body>
  </worldbody>
</mujoco>
"""


def test_custom_data_compiles_to_the_same_model() -> None:
    read_back = Mujoco.from_xml(
        written(Mujoco.from_xml(CUSTOM, strict=True)), strict=True
    )

    assert compiled(read_back.to_mj_model()) == compiled(
        mujoco.MjModel.from_xml_string(CUSTOM)
    )


@pytest.mark.parametrize(
    ("element", "message"),
    [
        ('<numeric name="n"/>', "needs data or a size"),
        ('<numeric name="n" size="1" data="1 2"/>', "of size 1 was given 2 values"),
        ('<text name="t"/>', "data"),
        (
            '<tuple name="t"><element objtype="blob" objname="a"/></tuple>',
            "not a type of MuJoCo object",
        ),
    ],
)
def test_custom_data_mujoco_refuses_is_refused(element: str, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        Mujoco.from_xml(f"<mujoco><custom>{element}</custom></mujoco>")


@pytest.mark.parametrize("texture", ['file="t.png"', 'builtin="flat" width="8"'])
def test_any_texture_may_be_flipped(texture: str) -> None:
    xml = f'<mujoco><asset><texture name="t" type="2d" {texture} hflip="true" vflip="true" nchannel="4"/></asset></mujoco>'

    once = written(Mujoco.from_xml(xml, strict=True))

    assert 'hflip="true" vflip="true" nchannel="4"' in once


def test_a_wedge_may_look_straight_up_and_down() -> None:
    wedge = MeshWedge(
        name="m", res_phi=3, res_theta=4, fov_phi=60.0, fov_theta=90.0, gamma=0
    )

    assert Mujoco(assets=[Asset(meshes=[wedge])]).to_mj_model().nmesh == 1


def test_an_editors_schema_location_is_not_an_unsupported_attribute() -> None:
    xml = '<mujoco xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" xsi:noNamespaceSchemaLocation="mujoco.xsd"/>'

    assert "xsi" not in written(Mujoco.from_xml(xml, strict=True))


def jointed(name: str) -> str:
    return f'<body name="{name}"><joint name="{name}"/><geom name="{name}" size=".1"/></body>'


@pytest.mark.parametrize(
    "worldbody",
    [
        f"<worldbody>{jointed('a')}<frame>{jointed('b')}</frame></worldbody>",
        f'<worldbody><replicate count="2" offset="1 0 0">{jointed("a")}</replicate>{jointed("b")}</worldbody>',
        '<worldbody><body name="p"><frame><joint name="a" type="slide"/></frame><joint name="b"/><geom size=".1"/></body></worldbody>',
        f'<worldbody>{jointed("a")}<flexcomp name="f" type="grid" dim="1" count="3 1 1" spacing=".1 .1 .1" radius=".01"/></worldbody>',
        f"<worldbody>{jointed('a')}</worldbody><worldbody><frame>{jointed('b')}</frame></worldbody>",
    ],
    ids=["frame", "replicate", "in a frame", "flexcomp", "two worldbodies"],
)
def test_ids_follow_the_order_of_the_file(worldbody: str) -> None:
    xml = f"<mujoco>{worldbody}</mujoco>"

    read_back = Mujoco.from_xml(written(Mujoco.from_xml(xml, strict=True)), strict=True)

    assert compiled(read_back.to_mj_model()) == compiled(
        mujoco.MjModel.from_xml_string(xml)
    )


def test_an_order_that_changes_no_id_is_not_kept() -> None:
    xml = f'<mujoco><worldbody>{jointed("a")}<geom name="floor" size="1"/><frame/></worldbody></mujoco>'
    body_first = f'<mujoco><worldbody>{jointed("a")}<geom name="floor" size="1"/></worldbody></mujoco>'

    kept = Mujoco.from_xml(xml, strict=True).worldbody
    dropped = Mujoco.from_xml(body_first, strict=True).worldbody

    assert kept is not None
    assert kept.child_order == ["bodies", "geoms", "frames"]
    assert dropped is not None
    assert dropped.child_order == []


def test_the_order_of_children_survives_being_saved_as_json() -> None:
    model = Mujoco.from_xml(
        f"<mujoco><worldbody>{jointed('a')}<frame>{jointed('b')}</frame></worldbody></mujoco>"
    )

    loaded = Mujoco.model_validate_json(model.model_dump_json())

    assert written(loaded) == written(model)


def test_a_model_built_in_python_may_order_its_children() -> None:
    world = WorldBody(
        bodies=[Body(name=BodyName("a"))],
        frames=[Frame(bodies=[Body(name=BodyName("b"))])],
        child_order=["bodies", "frames"],
    )
    world.geoms.append(GeomSphere(size=1))

    xml = written(Mujoco(worldbody=world))

    assert xml.index('name="a"') < xml.index("<frame") < xml.index("<geom")


TURNED = '<worldbody><body euler="0 0 1"><geom size="1"/></body></worldbody>'


@pytest.mark.parametrize(
    "sections",
    [
        '<visual><map stiffness="700"/></visual><visual><map stiffness="100"/></visual>',
        '<visual><map stiffness="700"/></visual><visual><map zfar="40"/></visual>',
        '<option timestep="0.01"/><option timestep="0.002"/>',
        '<statistic extent="5"/><statistic meansize="2"/>',
        '<compiler angle="radian"/><compiler autolimits="true"/>',
        '<compiler eulerseq="zyx"/><compiler angle="radian"/>',
    ],
    ids=["back to default", "another setting", "option", "statistic", "angle", "both"],
)
def test_repeated_settings_override_as_they_do_in_mujoco(sections: str) -> None:
    xml = f"<mujoco>{sections}{TURNED}</mujoco>"
    model = Mujoco.from_xml(xml, strict=True)
    saved = Mujoco.model_validate_json(model.model_dump_json())
    expected = compiled(mujoco.MjModel.from_xml_string(xml))

    assert compiled(model.to_mj_model()) == expected
    assert compiled(saved.to_mj_model()) == expected
