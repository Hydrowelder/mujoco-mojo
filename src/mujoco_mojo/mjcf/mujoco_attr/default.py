# SPDX-FileCopyrightText: 2021 DeepMind Technologies Limited
# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0
# SPDX-License-Identifier: CC-BY-4.0

"""The `<default>` element and the settings it holds for each kind of element."""

from __future__ import annotations

from abc import ABC
from typing import ClassVar, Literal, Self, get_origin
from xml.etree.ElementTree import Element

import numpy as np
from pydantic import Field, model_validator

from mujoco_mojo.mjcf.mujoco_attr.actuator_attr.adhesion import ActuatorAdhesion
from mujoco_mojo.mjcf.mujoco_attr.actuator_attr.cylinder import ActuatorCylinder
from mujoco_mojo.mjcf.mujoco_attr.actuator_attr.damper import ActuatorDamper
from mujoco_mojo.mjcf.mujoco_attr.actuator_attr.dcmotor import ActuatorDCMotor
from mujoco_mojo.mjcf.mujoco_attr.actuator_attr.general import ActuatorGeneral
from mujoco_mojo.mjcf.mujoco_attr.actuator_attr.intvelocity import (
    ActuatorIntegratedVelocity,
)
from mujoco_mojo.mjcf.mujoco_attr.actuator_attr.motor import ActuatorMotor
from mujoco_mojo.mjcf.mujoco_attr.actuator_attr.muscle import ActuatorMuscle
from mujoco_mojo.mjcf.mujoco_attr.actuator_attr.orientation import (
    ActuatorOrientation,
)
from mujoco_mojo.mjcf.mujoco_attr.actuator_attr.pid import ActuatorPid
from mujoco_mojo.mjcf.mujoco_attr.actuator_attr.position import ActuatorPosition
from mujoco_mojo.mjcf.mujoco_attr.actuator_attr.velocity import ActuatorVelocity
from mujoco_mojo.mjcf.mujoco_attr.asset_attr.material import Material
from mujoco_mojo.mjcf.mujoco_attr.asset_attr.mesh import Mesh
from mujoco_mojo.mjcf.mujoco_attr.asset_attr.texture import TextureBuiltIn
from mujoco_mojo.mjcf.mujoco_attr.body_attr.camera import Camera
from mujoco_mojo.mjcf.mujoco_attr.body_attr.geom import GeomBase
from mujoco_mojo.mjcf.mujoco_attr.body_attr.joint import Joint
from mujoco_mojo.mjcf.mujoco_attr.body_attr.light import Light
from mujoco_mojo.mjcf.mujoco_attr.body_attr.site import SiteBase
from mujoco_mojo.mjcf.mujoco_attr.contact_attr.pair import Pair
from mujoco_mojo.mjcf.mujoco_attr.deformable_attr.flex import Flex
from mujoco_mojo.mjcf.mujoco_attr.equality_attr.equality_base import EqualityBase
from mujoco_mojo.mjcf.mujoco_attr.tendon_attr.spatial import Spatial
from mujoco_mojo.mjcf.xml_model import XMLModel
from mujoco_mojo.typing import (
    Angle,
    BodyName,
    EulerSeq,
    GeomName,
    GeomType,
    HFieldName,
    MaterialName,
    MeshName,
    PartialVec3,
    TextureBuiltInType,
    Vec6,
    VecNInt,
)
from mujoco_mojo.utils.log import get_logger
from mujoco_mojo.utils.utils import is_empty_list

logger = get_logger(__name__)

__all__ = [
    "Default",
    "DefaultAdhesion",
    "DefaultCamera",
    "DefaultCylinder",
    "DefaultDCMotor",
    "DefaultDamper",
    "DefaultEquality",
    "DefaultFlex",
    "DefaultGeneral",
    "DefaultGeom",
    "DefaultIntVelocity",
    "DefaultJoint",
    "DefaultLight",
    "DefaultMaterial",
    "DefaultMesh",
    "DefaultMotor",
    "DefaultMuscle",
    "DefaultOrientation",
    "DefaultPair",
    "DefaultPid",
    "DefaultPosition",
    "DefaultSite",
    "DefaultTendon",
    "DefaultTexture",
    "DefaultVelocity",
]

# what names an element or ties it to others, which no class may give
_ELEMENT_ONLY = frozenset(
    {
        "name",
        "class_",
        "target",
        "lengthrange",
        "joint",
        "jointinparent",
        "tendon",
        "slidersite",
        "cranksite",
        "site",
        "refsite",
        "body",
        "tausmooth",
    }
)


def _settings(attributes: tuple[str, ...], *also: str) -> tuple[str, ...]:
    """The attributes of an element that a default class may set, leaving out `also` as well."""
    return tuple(a for a in attributes if a not in _ELEMENT_ONLY and a not in also)


class _DefaultEntry(XMLModel, ABC):
    """The settings one kind of element takes from a default class. It reuses the element's fields, and those that belong to a single element stay unset."""

    _in_default: ClassVar[bool] = True

    @model_validator(mode="after")
    def refuse_element_fields(self) -> Self:
        """Refuses a value that no default class may set, such as a name."""
        written = {*self.attributes, *self.children}
        for name, info in type(self).model_fields.items():
            # a `Literal` only tells the variants of a union apart
            if name in written or get_origin(info.annotation) is Literal:
                continue
            if not np.array_equal(
                self.__dict__[name], info.get_default(call_default_factory=True)
            ):
                msg = f"A <default> cannot set the {name.rstrip('_')} of a {self.tag}."
                logger.error(msg)
                raise ValueError(msg)
        return self


class DefaultMesh(_DefaultEntry, Mesh):
    """This element sets the attributes of the dummy mesh element of the defaults class. The available attributes are: scale and maxhullvert."""

    attributes = ("scale", "maxhullvert", "inertia")

    children = ()
    """Empty, since MuJoCo refuses a plugin in a default class."""


class DefaultTexture(_DefaultEntry, TextureBuiltIn):
    """This element sets the attributes of the dummy texture element of the defaults class. All texture attributes are available here except: name, class, content_type, file, fileright, fileleft, fileup, filedown, filefront, fileback."""

    attributes = _settings(
        TextureBuiltIn.attributes,
        "content_type",
        "file",
        "fileright",
        "fileleft",
        "fileup",
        "filedown",
        "filefront",
        "fileback",
    )

    builtin: TextureBuiltInType = TextureBuiltInType.NONE
    """The kind of procedural texture, as for a texture."""


class DefaultMaterial(_DefaultEntry, Material):
    """This element sets the attributes of the dummy material element of the defaults class. All material attributes are available here except: name, class."""

    attributes = _settings(Material.attributes)

    # a default entry has none of what an element requires, so each takes an empty value of the field's own type
    name: MaterialName = Field(default=MaterialName(""), strict=True)
    """Not set in a default class."""


class DefaultJoint(_DefaultEntry, Joint):
    """This element sets the attributes of the dummy joint element of the defaults class. All joint attributes are available here except: name, class."""

    attributes = _settings(Joint.attributes)


class DefaultGeom(_DefaultEntry, GeomBase):
    """This element sets the attributes of the dummy geom element of the defaults class. All geom attributes are available here except: name, class."""

    attributes = (
        "type",
        "contype",
        "conaffinity",
        "condim",
        "group",
        "priority",
        "size",
        "material",
        "rgba",
        "castshadow",
        "friction",
        "mass",
        "density",
        "shellinertia",
        "solmix",
        "solref",
        "solimp",
        "margin",
        "gap",
        "surfacevel",
        "adhesion",
        "fromto",
        "pose",
        "hfield",
        "mesh",
        "fitscale",
        "fluidshape",
        "fluidcoef",
        "user",
    )

    children = ()
    """Empty, since MuJoCo refuses a plugin in a default class."""

    type: GeomType = GeomType.SPHERE
    """Type of geometric shape."""

    size: PartialVec3 | float | None = None
    """Geom size parameters, whose number and meaning depend on the geom type."""

    mesh: MeshName | None = Field(default=None, strict=True)
    """The mesh asset of a mesh geom, or the one a primitive is fitted to."""

    hfield: HFieldName | None = Field(default=None, strict=True)
    """The height field asset of an hfield geom."""


class DefaultSite(_DefaultEntry, SiteBase):
    """This element sets the attributes of the dummy site element of the defaults class. All site attributes are available here except: name, class."""

    attributes = (
        "type",
        "group",
        "material",
        "rgba",
        "size",
        "fromto",
        "mesh",
        "pose",
        "user",
    )

    type: GeomType = GeomType.SPHERE
    """Type of geometric shape."""

    size: PartialVec3 | float | None = None
    """Geom size parameters, whose number and meaning depend on the site type."""

    fromto: Vec6 | None = None
    """The two end points of a capsule, cylinder, ellipsoid, or box site."""

    mesh: MeshName | None = Field(default=None, strict=True)
    """Mesh asset name."""


class DefaultCamera(_DefaultEntry, Camera):
    """This element sets the attributes of the dummy camera element of the defaults class. All camera attributes are available here except: name, class, mode, target."""

    attributes = _settings(Camera.attributes)


class DefaultLight(_DefaultEntry, Light):
    """This element sets the attributes of the dummy light element of the defaults class. All light attributes are available here except: name, class."""

    attributes = _settings(Light.attributes, "texture")


class DefaultFlex(_DefaultEntry, Flex):
    """This element sets the attributes and child elements (`<contact>`, `<edge>`, `<elasticity>`) of the dummy flex element of the defaults class (inherited by both flex and flexcomp). All flex attributes are available here except: name, class, dim, body, vertex, element, texcoord, elemtexcoord, node, nodecoord, cellcount, dof."""

    attributes = ("group", "radius", "material", "rgba", "flatskin")

    body: str = ""
    """Not set in a default class."""

    element: VecNInt = np.zeros(0, dtype=np.int64)
    """Not set in a default class."""


class DefaultPair(_DefaultEntry, Pair):
    """This element sets the attributes of the dummy pair element of the defaults class. All pair attributes are available here except: name, class, geom1, geom2."""

    attributes = _settings(Pair.attributes, "geom1", "geom2")

    geom1: GeomName = Field(default=GeomName(""), strict=True)
    """Not set in a default class."""

    geom2: GeomName = Field(default=GeomName(""), strict=True)
    """Not set in a default class."""


class DefaultEquality(_DefaultEntry, EqualityBase):
    """This element sets the attributes of the dummy equality element of the defaults class. The actual equality constraints have types depending on the sub-element used to define them. However here we are setting attributes common to all equality constraint types, which is why we do not make a distinction between types. The equality sub-element attributes available here are: `active`, `solref`, `solimp`."""

    tag = "equality"

    attributes = _settings(EqualityBase.attributes)


class DefaultTendon(_DefaultEntry, Spatial):
    """This element sets the attributes of the dummy tendon element of the defaults class. Similar to equality constraints, the actual tendons have types, but here we are setting attributes common to all types. All tendon sub-element attributes are available here except: name, class."""

    tag = "tendon"

    attributes = _settings(Spatial.attributes)

    children = ()
    """Empty, since a class has no tendon path. The entry is a spatial tendon only to have every attribute."""


class DefaultGeneral(_DefaultEntry, ActuatorGeneral):
    """This element sets the attributes of the dummy general element of the defaults class. All general attributes are available here except: name, class, joint, jointinparent, site, refsite, tendon, slidersite, cranksite."""

    attributes = _settings(ActuatorGeneral.attributes)


class DefaultMotor(_DefaultEntry, ActuatorMotor):
    """This and the following shortcut elements set the single actuator default of the class, see Actuator shortcuts. Any actuator in the class inherits its mechanical attributes; the shortcut's own parameters are inherited only by actuators written with the same shortcut or with general. Using more than one shortcut in the same defaults class is not useful, because each resets the gain, bias and dynamics parameters set by the previous one. All motor attributes are available here except: name, class, joint, jointinparent, site, refsite, tendon, slidersite, cranksite."""

    attributes = _settings(ActuatorMotor.attributes)


class DefaultPosition(_DefaultEntry, ActuatorPosition):
    """All position attributes are available here except: name, class, joint, jointinparent, site, refsite, tendon, slidersite, cranksite."""

    attributes = _settings(ActuatorPosition.attributes)


class DefaultVelocity(_DefaultEntry, ActuatorVelocity):
    """All velocity attributes are available here except: name, class, joint, jointinparent, site, refsite, tendon, slidersite, cranksite."""

    attributes = _settings(ActuatorVelocity.attributes)


class DefaultIntVelocity(_DefaultEntry, ActuatorIntegratedVelocity):
    """All intvelocity attributes are available here except: name, class, joint, jointinparent, site, refsite, tendon, slidersite, cranksite."""

    attributes = _settings(ActuatorIntegratedVelocity.attributes)


class DefaultOrientation(_DefaultEntry, ActuatorOrientation):
    """All orientation attributes are available here except: name, class, joint, site, refsite."""

    attributes = _settings(ActuatorOrientation.attributes)


class DefaultPid(_DefaultEntry, ActuatorPid):
    """All pid attributes are available here except: name, class, joint, jointinparent, site, refsite, tendon, slidersite, cranksite."""

    attributes = _settings(ActuatorPid.attributes)


class DefaultDamper(_DefaultEntry, ActuatorDamper):
    """All damper attributes are available here except: name, class, joint, jointinparent, site, refsite, tendon, slidersite, cranksite."""

    attributes = _settings(ActuatorDamper.attributes, "ctrllimited")


class DefaultCylinder(_DefaultEntry, ActuatorCylinder):
    """All cylinder attributes are available here except: name, class, joint, jointinparent, site, refsite, tendon, slidersite, cranksite."""

    attributes = _settings(ActuatorCylinder.attributes)


class DefaultMuscle(_DefaultEntry, ActuatorMuscle):
    """All muscle attributes are available here except: name, class, joint, jointinparent, site, refsite, tendon, slidersite, cranksite."""

    attributes = _settings(ActuatorMuscle.attributes)


class DefaultAdhesion(_DefaultEntry, ActuatorAdhesion):
    """All adhesion attributes are available here except: name, class, body."""

    attributes = _settings(ActuatorAdhesion.attributes)

    body: BodyName = Field(default=BodyName(""), strict=True)
    """Not set in a default class."""


class DefaultDCMotor(_DefaultEntry, ActuatorDCMotor):
    """All dcmotor attributes are available here except: name, class, joint, jointinparent, site, refsite, tendon, slidersite, cranksite."""

    attributes = _settings(ActuatorDCMotor.attributes, "forcelimited", "forcerange")


class Default(XMLModel):
    """This element is used to create a new defaults class; see Default settings above. Defaults classes can be nested, inheriting all attribute values from their parent. The top-level defaults class is always defined; it is called "main" if omitted.

    Each entry holds only the values it sets. An element of the class likewise holds only its own, so reading a value it takes from the class gives MuJoCo's built-in one.
    """

    tag = "default"

    attributes = ("class_",)
    children = (
        "mesh",
        "texture",
        "material",
        "joint",
        "geom",
        "site",
        "camera",
        "light",
        "flex",
        "pair",
        "equality",
        "tendon",
        "general",
        "motor",
        "position",
        "velocity",
        "intvelocity",
        "pid",
        "orientation",
        "damper",
        "cylinder",
        "muscle",
        "adhesion",
        "dcmotor",
        "defaults",
    )
    """The fields written as child elements."""

    class_: str | None = None
    """The name of the defaults class. It must be unique among all defaults classes. This name is used to make the class active when creating an actual model element. Required except at the top level."""

    mesh: DefaultMesh | None = None
    """Settings for meshes."""

    texture: DefaultTexture | None = None
    """Settings for textures."""

    material: DefaultMaterial | None = None
    """Settings for materials."""

    joint: DefaultJoint | None = None
    """Settings for joints."""

    geom: DefaultGeom | None = None
    """Settings for geoms."""

    site: DefaultSite | None = None
    """Settings for sites."""

    camera: DefaultCamera | None = None
    """Settings for cameras."""

    light: DefaultLight | None = None
    """Settings for lights."""

    flex: DefaultFlex | None = None
    """Settings for flexes."""

    pair: DefaultPair | None = None
    """Settings for contact pairs."""

    equality: DefaultEquality | None = None
    """Settings for equality constraints."""

    tendon: DefaultTendon | None = None
    """Settings for tendons."""

    general: DefaultGeneral | None = None
    """Settings for general actuators."""

    motor: DefaultMotor | None = None
    """Settings for motors."""

    position: DefaultPosition | None = None
    """Settings for position servos."""

    velocity: DefaultVelocity | None = None
    """Settings for velocity servos."""

    intvelocity: DefaultIntVelocity | None = None
    """Settings for integrated velocity servos."""

    pid: DefaultPid | None = None
    """Settings for PID actuators."""

    orientation: DefaultOrientation | None = None
    """Settings for orientation actuators."""

    damper: DefaultDamper | None = None
    """Settings for dampers."""

    cylinder: DefaultCylinder | None = None
    """Settings for cylinders."""

    muscle: DefaultMuscle | None = None
    """Settings for muscles."""

    adhesion: DefaultAdhesion | None = None
    """Settings for adhesion actuators."""

    dcmotor: DefaultDCMotor | None = None
    """Settings for DC motors."""

    defaults: list[Default] = Field(
        default_factory=list,
        exclude_if=is_empty_list,
    )
    """Classes nested in this one, which inherit its settings."""

    @model_validator(mode="after")
    def require_nested_names(self) -> Self:
        """Requires a name on every nested class."""
        if any(nested.class_ is None for nested in self.defaults):
            msg = "A nested <default> needs a class."
            logger.error(msg)
            raise ValueError(msg)
        return self

    def to_xml(
        self,
        compiler_degrees: Angle,
        compiler_eulerseq: EulerSeq,
        exclude_default: bool = True,
        keep_set: bool = False,
    ) -> Element:
        """The class as an XML element, holding what was set."""
        # a value left alone must not override the parent class
        return super().to_xml(
            compiler_degrees=compiler_degrees,
            compiler_eulerseq=compiler_eulerseq,
            exclude_default=exclude_default,
            keep_set=True,
        )
