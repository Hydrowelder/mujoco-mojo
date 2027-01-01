# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path
from xml.etree.ElementTree import Element

import mujoco
import numpy as np
import pytest
from PIL import Image

from mujoco_mojo.mjcf import (
    Actuator,
    Asset,
    Body,
    Compiler,
    Fixed,
    Flag,
    FlexComp,
    FreeJoint,
    GeomBox,
    GeomCapsule,
    GeomCylinder,
    GeomEllipsoid,
    GeomSphere,
    Joint,
    Key,
    Material,
    Mujoco,
    Option,
    PoseQuat,
    SiteSphere,
    Spatial,
    SpatialGeom,
    SpatialSite,
    Statistic,
    Tendon,
    Texture,
    WorldBody,
)
from mujoco_mojo.mjcf.dependency_path import DepPath
from mujoco_mojo.mjcf.mujoco_attr.actuator_attr.general import ActuatorGeneral
from mujoco_mojo.mjcf.mujoco_attr.actuator_attr.pid import ActuatorPid
from mujoco_mojo.mjcf.mujoco_attr.body_attr.flexcomp_attr.elasticity import (
    FlexCompElasticity,
)
from mujoco_mojo.mjcf.mujoco_attr.deformable_attr.flex import Flex
from mujoco_mojo.mjcf.mujoco_attr.deformable_attr.flex_attr.elasticity import (
    FlexElasticity,
)
from mujoco_mojo.mjcf.xml_model import XMLModel
from mujoco_mojo.typing import (
    ActuatorName,
    Align,
    Angle,
    BodyName,
    DynType,
    EnableDisable,
    EulerSeq,
    Fuse,
    GeomName,
    JointName,
    JointType,
    MaterialName,
    Passthrough,
    SiteName,
    TendonName,
    TendonRef,
    TextureEmbed,
    TextureName,
    TextureType,
)

# attributes added in MuJoCo 3.16.0 that need no model of their own to test


def _xml(element: XMLModel) -> Element:
    return element.to_xml(compiler_degrees=Angle.DEGREE, compiler_eulerseq=EulerSeq.XYZ)


def _hinge_body() -> Body:
    body = Body(name=BodyName("arm"))
    body.joints.append(Joint(name=JointName("elbow"), type=JointType.HINGE))
    body.geoms.append(GeomSphere(size=0.1))
    return body


def test_compiler_save_attributes_are_omitted_at_their_defaults() -> None:
    assert not {"savecompiled", "savecanonical"} & set(_xml(Compiler()).attrib)


def test_compiler_writes_the_save_attributes_and_mujoco_accepts_them() -> None:
    compiler = Compiler(savecompiled=False, savecanonical=False)

    attributes = _xml(compiler).attrib

    assert attributes["savecompiled"] == "false"
    assert attributes["savecanonical"] == "false"
    Mujoco(compilers=[compiler], worldbody=WorldBody()).to_mj_model()


def _static_body_model(fuse: Fuse | None) -> tuple[Mujoco, Body]:
    """A model with the compiler fusing static bodies, and the static child body it contains."""
    parent = Body(name=BodyName("parent"))
    parent.geoms.append(GeomSphere(size=0.1))
    static = Body(name=BodyName("static"), pose=PoseQuat(pos=np.array((1.0, 0, 0))))
    static.geoms.append(GeomSphere(size=0.1))
    if fuse is not None:
        static.fuse = fuse
    parent.bodies.append(static)
    worldbody = WorldBody()
    worldbody.bodies.append(parent)
    return Mujoco(compilers=[Compiler(fusestatic=True)], worldbody=worldbody), static


def test_a_static_body_is_fused_by_default() -> None:
    for fuse in (None, Fuse.AUTO):
        model, _ = _static_body_model(fuse)

        assert model.to_mj_model().nbody == 1


def test_fuse_false_keeps_a_static_body() -> None:
    model, static = _static_body_model(Fuse.FALSE)

    assert _xml(static).attrib["fuse"] == "false"
    assert model.to_mj_model().nbody == 2


def test_general_actuator_writes_inheritrange_only_when_set() -> None:
    plain = ActuatorGeneral(name=ActuatorName("a"), joint=JointName("elbow"))
    inheriting = ActuatorGeneral(
        name=ActuatorName("a"),
        joint=JointName("elbow"),
        dyntype=DynType.INTEGRATOR,
        inheritrange=1.0,
    )

    assert "inheritrange" not in _xml(plain).attrib
    assert float(_xml(inheriting).attrib["inheritrange"]) == 1.0


def test_general_actuator_with_inheritrange_compiles() -> None:
    arm = _hinge_body()
    worldbody = WorldBody()
    worldbody.bodies.append(arm)
    actuator = ActuatorGeneral(
        name=ActuatorName("a"),
        joint=JointName("elbow"),
        dyntype=DynType.INTEGRATOR,
        inheritrange=1.0,
    )

    Mujoco(worldbody=worldbody, actuators=[Actuator(generals=[actuator])]).to_mj_model()


def test_a_default_pid_actuator_has_the_gain_mujoco_documents() -> None:
    """MuJoCo 3.16.0 gives a pid without kp the documented gain of 1, which is the default mojo declares (and so leaves out of the XML)."""
    worldbody = WorldBody()
    worldbody.bodies.append(_hinge_body())
    pid = ActuatorPid(name=ActuatorName("a"), joint=JointName("elbow"))

    mj_model = Mujoco(
        worldbody=worldbody, actuators=[Actuator(pids=[pid])]
    ).to_mj_model()

    assert pid.kp == 1
    # a pid keeps its proportional gain as the (negated) slope of the bias
    assert mj_model.actuator_biasprm[0][1] == -1


def test_the_worldbody_does_not_write_freejoints() -> None:
    """MuJoCo rejects a joint of any kind directly in the worldbody ("World body cannot have joints")."""
    assert "freejoints" not in WorldBody.children
    assert "freejoints" in Body.children

    worldbody = WorldBody()
    worldbody.freejoints = FreeJoint()

    assert "freejoint" not in {child.tag for child in _xml(worldbody)}
    Mujoco(worldbody=worldbody).to_mj_model()


def test_the_worldbody_rejects_freejoints_at_construction() -> None:
    with pytest.raises(ValueError, match="Put the FreeJoint on a Body"):
        WorldBody(freejoints=[FreeJoint()])

    with pytest.raises(ValueError, match="Put the FreeJoint on a Body"):
        WorldBody(freejoints=FreeJoint())


def test_a_freejoint_writes_its_align() -> None:
    """`align` changes the compiled model (the inertial offset of the body), so it has to reach the XML."""
    assert "align" not in _xml(FreeJoint()).attrib
    assert _xml(FreeJoint(align=Align.TRUE)).get("align") == "true"

    def inertial_offset(align: Align) -> float:
        worldbody = WorldBody(
            bodies=[
                Body(
                    freejoints=FreeJoint(align=align),
                    geoms=[
                        GeomSphere(
                            size=0.1, pose=PoseQuat(pos=np.array((0.1, 0.0, 0.0)))
                        )
                    ],
                )
            ]
        )
        model = Mujoco(worldbody=worldbody).to_mj_model()
        return float(model.body_ipos[1][0])

    assert inertial_offset(Align.TRUE) == 0
    assert inertial_offset(Align.FALSE) == pytest.approx(0.1)


@pytest.mark.parametrize(
    ("freejoints", "written"),
    [(FreeJoint(), 1), ([FreeJoint()], 1), ([], 0)],
    ids=["one", "list", "empty"],
)
def test_a_body_takes_one_freejoint_or_a_list(
    freejoints: FreeJoint | list[FreeJoint], written: int
) -> None:
    body = Body(freejoints=freejoints)

    assert len(_xml(body).findall("freejoint")) == written
    assert ("freejoints" in body.model_dump()) == bool(written)


# attributes added in MuJoCo 3.17.0 that need no model of their own to test


def test_compiler_passthrough_is_omitted_at_its_default() -> None:
    assert "passthrough" not in _xml(Compiler()).attrib


def test_compiler_writes_passthrough_and_mujoco_accepts_it() -> None:
    compiler = Compiler(passthrough=Passthrough.TEXTURES)

    assert _xml(compiler).attrib["passthrough"] == "textures"
    Mujoco(compilers=[compiler], worldbody=WorldBody()).to_mj_model()


def _texture(
    png: Path, embed: TextureEmbed = TextureEmbed.AUTO, class_: str | None = None
) -> Texture:
    return Texture(
        name=TextureName("tile"),
        type=TextureType.D2,
        file=DepPath(png),
        embed=embed,
        class_=class_,
    )


@pytest.fixture
def png(tmp_path: Path) -> Path:
    path = tmp_path / "tile.png"
    Image.fromarray(np.full((8, 8, 3), 200, dtype=np.uint8)).save(path)
    return path


def _compile_texture(
    texture: Texture, passthrough: Passthrough | None = None
) -> tuple[int, int, int]:
    """Compiles a model holding only `texture`, and returns its `tex_adr`, `tex_width`, and `ntexdata`."""
    compilers = [] if passthrough is None else [Compiler(passthrough=passthrough)]
    model = Mujoco(
        compilers=compilers,
        assets=[Asset(textures=[texture])],
        worldbody=WorldBody(),
    ).to_mj_model()
    return int(model.tex_adr[0]), int(model.tex_width[0]), int(model.ntexdata)


def test_texture_embed_and_class_are_omitted_at_their_defaults(png: Path) -> None:
    assert not {"embed", "class"} & set(_xml(_texture(png)).attrib)


def test_a_texture_writes_embed_and_class(png: Path) -> None:
    attributes = _xml(_texture(png, embed=TextureEmbed.FALSE, class_="tiles")).attrib

    assert attributes["embed"] == "false"
    assert attributes["class"] == "tiles"


def test_a_texture_is_decoded_into_the_model_by_default(png: Path) -> None:
    adr, width, ntexdata = _compile_texture(_texture(png))

    assert (adr, width) == (0, 8)
    assert ntexdata == 8 * 8 * 3


def test_a_texture_with_embed_false_is_left_by_reference(png: Path) -> None:
    """The model holds the texture's path instead of its pixels."""
    adr, width, ntexdata = _compile_texture(_texture(png, embed=TextureEmbed.FALSE))

    assert (adr, width, ntexdata) == (-1, 0, 0)


def test_passthrough_leaves_a_texture_by_reference(png: Path) -> None:
    adr, width, ntexdata = _compile_texture(_texture(png), Passthrough.TEXTURES)

    assert (adr, width, ntexdata) == (-1, 0, 0)


def test_embed_true_overrides_passthrough(png: Path) -> None:
    adr, width, _ = _compile_texture(
        _texture(png, embed=TextureEmbed.TRUE), Passthrough.TEXTURES
    )

    assert (adr, width) == (0, 8)


def test_the_deprecated_meaninertia_is_still_written_and_compiles() -> None:
    """MuJoCo 3.17.0 deprecates it with a compile warning, which is not an error, and Mojo warns when it is set."""
    with pytest.warns(DeprecationWarning, match="Statistic.meaninertia"):
        statistic = Statistic(meaninertia=2.0)

    assert _xml(statistic).attrib["meaninertia"] == "2.0"
    Mujoco(statistics=[statistic], worldbody=WorldBody()).to_mj_model()


# attributes checked through the XML mojo writes, and where it matters through the model MuJoCo builds from it

PLASTIC_THRESHOLDS = np.array((0.01, 0.0))
"""Stretching and bending yield strains, where only stretching is plastic."""

SKIN = MaterialName("skin")
BONE = MaterialName("bone")


@pytest.mark.parametrize(
    ("element", "attribute"),
    [
        pytest.param(Flag(), "speculative", id="speculative"),
        pytest.param(GeomSphere(size=0.1), "castshadow", id="geom-castshadow"),
        pytest.param(Joint(), "springyield", id="joint-springyield"),
        pytest.param(Spatial(), "springyield", id="spatial-springyield"),
        pytest.param(Fixed(), "springyield", id="fixed-springyield"),
        pytest.param(FlexElasticity(), "shear", id="flex-shear"),
        pytest.param(FlexElasticity(), "yield", id="flex-yield"),
        pytest.param(FlexCompElasticity(), "shear", id="flexcomp-shear"),
        pytest.param(FlexCompElasticity(), "yield", id="flexcomp-yield"),
        pytest.param(Key(), "plastic", id="key-plastic"),
        pytest.param(Flag(), "primalnoslip", id="primalnoslip"),
        pytest.param(Spatial(), "tensionref", id="spatial-tensionref"),
        pytest.param(SpatialSite(site=SiteName("s")), "capstan", id="site-capstan"),
        pytest.param(SpatialGeom(geom=GeomName("g")), "capstan", id="geom-capstan"),
    ],
)
def test_the_new_attributes_are_omitted_at_their_defaults(
    element: XMLModel, attribute: str
) -> None:
    assert attribute not in _xml(element).attrib


@pytest.mark.parametrize(
    ("element", "expected"),
    [
        pytest.param(
            Flag(speculative=EnableDisable.ENABLE),
            {"speculative": "enable"},
            id="speculative",
        ),
        pytest.param(
            GeomSphere(size=0.1, castshadow=False),
            {"castshadow": "false"},
            id="geom-castshadow",
        ),
        pytest.param(Joint(springyield=0.5), {"springyield": "0.5"}, id="joint"),
        pytest.param(Spatial(springyield=0.5), {"springyield": "0.5"}, id="spatial"),
        pytest.param(Fixed(springyield=0.5), {"springyield": "0.5"}, id="fixed"),
        pytest.param(
            FlexElasticity(shear=1e4, yield_=PLASTIC_THRESHOLDS),
            {"shear": "10000.0", "yield": "0.01 0.0"},
            id="flex-elasticity",
        ),
        pytest.param(
            FlexCompElasticity(shear=1e4, yield_=PLASTIC_THRESHOLDS),
            {"shear": "10000.0", "yield": "0.01 0.0"},
            id="flexcomp-elasticity",
        ),
        pytest.param(
            Key(plastic=np.array((0.0, 1.5))), {"plastic": "0.0 1.5"}, id="key-plastic"
        ),
        pytest.param(
            Flag(primalnoslip=EnableDisable.ENABLE),
            {"primalnoslip": "enable"},
            id="primalnoslip",
        ),
        pytest.param(
            Spatial(tensionref=TendonRef.LAST),
            {"tensionref": "last"},
            id="spatial-tensionref",
        ),
        pytest.param(
            SpatialSite(site=SiteName("s"), capstan=0.1),
            {"capstan": "0.1"},
            id="site-capstan",
        ),
        pytest.param(
            SpatialGeom(geom=GeomName("g"), capstan=0.3),
            {"capstan": "0.3"},
            id="geom-capstan",
        ),
    ],
)
def test_the_new_attributes_are_written_with_mujocos_names(
    element: XMLModel, expected: dict[str, str]
) -> None:
    attributes = _xml(element).attrib

    assert {name: attributes[name] for name in expected} == expected


@pytest.mark.parametrize(
    ("flag", "bit"),
    [
        pytest.param(
            Flag(speculative=EnableDisable.ENABLE),
            mujoco.mjtEnableBit.mjENBL_SPECULATIVE,
            id="speculative",
        ),
        pytest.param(
            Flag(primalnoslip=EnableDisable.ENABLE),
            mujoco.mjtEnableBit.mjENBL_PRIMALNOSLIP,
            id="primalnoslip",
        ),
    ],
)
def test_an_enable_flag_is_applied_to_the_model(
    flag: Flag, bit: mujoco.mjtEnableBit
) -> None:
    plain = Mujoco(worldbody=WorldBody()).to_mj_model()
    enabled = Mujoco(options=[Option(flag=flag)], worldbody=WorldBody()).to_mj_model()

    assert not plain.opt.enableflags & int(bit)
    assert enabled.opt.enableflags & int(bit)


@pytest.mark.parametrize("tensionref", list(TendonRef))
def test_a_tendon_with_capstan_friction_compiles(tensionref: TendonRef) -> None:
    """A tendon from a fixed site, bending with friction at a second one, to a site on a falling body."""
    start = SiteSphere(name=SiteName("start"), size=0.01)
    start.pose.pos = np.array((-0.2, 0, 1))
    bend = SiteSphere(name=SiteName("bend"), size=0.01)
    bend.pose.pos = np.array((0, 0, 1.2))
    weight = Body(name=BodyName("weight"))
    weight.pose.pos = np.array((0.2, 0, 0.5))
    weight.geoms.append(GeomSphere(size=0.05))
    weight.sites.append(SiteSphere(name=SiteName("end"), size=0.01))
    worldbody = WorldBody()
    worldbody.sites.extend([start, bend])
    worldbody.bodies.append(weight)
    tendon = Spatial(
        name=TendonName("rope"),
        tensionref=tensionref,
        stiffness=np.array((10, 0, 0)),
        path=[
            SpatialSite(site=SiteName("start")),
            SpatialSite(site=SiteName("bend"), capstan=0.1),
            SpatialSite(site=SiteName("end")),
        ],
    )

    model = Mujoco(
        tendons=[Tendon(spatials=[tendon])], worldbody=worldbody
    ).to_mj_model()

    assert model.tendon_tensionref.tolist() == [
        int(getattr(mujoco.mjtTendonRef, f"mjTENREF_{tensionref.name}"))
    ]
    assert model.ncap == 1


def test_a_geom_can_opt_out_of_casting_shadows() -> None:
    body = Body(name=BodyName("b"))
    body.geoms.append(GeomSphere(size=0.1))
    body.geoms.append(GeomSphere(size=0.1, castshadow=False))
    worldbody = WorldBody()
    worldbody.bodies.append(body)

    model = Mujoco(worldbody=worldbody).to_mj_model()

    assert model.geom_castshadow.tolist() == [True, False]


def test_the_flexcomp_elasticity_defaults_follow_the_flex() -> None:
    flex, flexcomp = FlexElasticity(), FlexCompElasticity()

    assert flexcomp.shear == flex.shear == 0
    assert np.array_equal(flexcomp.yield_, flex.yield_)


@pytest.mark.parametrize(
    ("material", "written"),
    [
        pytest.param(SKIN, "skin", id="one-for-all"),
        pytest.param([SKIN, BONE], "skin bone", id="one-per-element"),
    ],
)
def test_a_flex_writes_one_material_or_one_per_element(
    material: MaterialName | list[MaterialName], written: str
) -> None:
    flex = Flex(body="a b", element=np.array((0, 1)), material=material)

    assert _xml(flex).attrib["material"] == written


def test_a_flexcomp_writes_one_material_per_element() -> None:
    flexcomp = FlexComp(
        name="rod",
        dim=1,
        count=(3, 1, 1),
        spacing=np.array((0.1, 0.1, 0.1)),
        mass=1,
        material=[SKIN, BONE],
    )

    assert _xml(flexcomp).attrib["material"] == "skin bone"


def _material_rod(material: MaterialName | list[MaterialName]) -> Mujoco:
    """A rod of four elements, elastic so that MuJoCo has nothing to warn about, with `skin` and `bone` to choose from."""
    flexcomp = FlexComp(
        name="rod",
        dim=1,
        count=(5, 1, 1),
        spacing=np.array((0.1, 0.1, 0.1)),
        mass=1,
        material=material,
        elasticities=[FlexCompElasticity(young=1e5)],
    )
    worldbody = WorldBody()
    worldbody.flexcomps.append(flexcomp)
    materials = [Material(name=SKIN), Material(name=BONE)]
    return Mujoco(assets=[Asset(materials=materials)], worldbody=worldbody)


def test_one_flex_material_is_used_for_every_element() -> None:
    model = _material_rod(SKIN).to_mj_model()

    assert model.nflexelem == 4
    assert model.flex_matid.tolist() == [0, 0, 0, 0]


def test_a_flex_can_have_a_material_per_element() -> None:
    model = _material_rod([SKIN, BONE, SKIN, BONE]).to_mj_model()

    assert model.flex_matid.tolist() == [0, 1, 0, 1]


def test_the_wrong_number_of_flex_materials_is_left_for_mujoco_to_report() -> None:
    with pytest.raises(ValueError, match="material size"):
        _material_rod([SKIN, BONE]).to_mj_model()


@pytest.mark.parametrize(
    ("geom", "size"),
    [
        pytest.param(GeomCapsule, 0.1, id="capsule-radius-only"),
        pytest.param(GeomCylinder, [0.1], id="cylinder-one"),
        pytest.param(GeomEllipsoid, [0.1, 0.2], id="ellipsoid-two"),
        pytest.param(GeomBox, [0.1], id="box-one"),
    ],
)
def test_a_geom_short_of_size_numbers_needs_a_fromto(
    geom: type[GeomBox | GeomCapsule | GeomCylinder | GeomEllipsoid],
    size: float | list[float],
) -> None:
    with pytest.raises(ValueError, match="without a fromto"):
        geom.model_validate({"size": size})

    worldbody = WorldBody()
    worldbody.geoms.append(
        geom.model_validate({"size": size, "fromto": np.array((0, 0, 0, 0, 0, 1))})
    )

    assert Mujoco(worldbody=worldbody).to_mj_model().ngeom == 1
