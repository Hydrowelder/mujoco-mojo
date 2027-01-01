# SPDX-FileCopyrightText: 2021 DeepMind Technologies Limited
# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0
# SPDX-License-Identifier: CC-BY-4.0

"""The `<geom>` element and its shapes."""

from __future__ import annotations

from abc import ABC
from collections.abc import Iterable, Mapping
from typing import TYPE_CHECKING, Annotated, Any, ClassVar, Literal, Self, cast

import mujoco
import numpy as np
from pydantic import ConfigDict, Field, model_validator

from mujoco_mojo.mj_state import MjState
from mujoco_mojo.mjcf.defaults import SOLIMP_DEFAULT, SOLREF_DEFAULT
from mujoco_mojo.mjcf.plugin import Plugin
from mujoco_mojo.mjcf.pose import AnyPose, PoseQuat
from mujoco_mojo.mjcf.xml_model import XMLModel
from mujoco_mojo.typing import (
    FluidShape,
    GeomName,
    GeomType,
    HFieldName,
    Mat3,
    MaterialName,
    MeshName,
    PartialVec2,
    PartialVec3,
    PartialVec5,
    PartialVec6,
    SignalCategory,
    Vec3,
    Vec4,
    Vec6,
    VecN,
)
from mujoco_mojo.utils.column import MATRIX_ATTRS, Column, fan_out
from mujoco_mojo.utils.log import get_logger
from mujoco_mojo.utils.proximity_mixin import ProximityMixin
from mujoco_mojo.utils.signal_metadata import (
    ColumnMetadata,
    Dimension,
    MetadataLike,
    MetadataOverrides,
    TransformType,
    angular_rate_metadata,
    dim,
    dimensionless_metadata,
    merge_signal_metadata,
)

if TYPE_CHECKING:
    # imported by name: the `trimesh` method below would hide a `trimesh` module in its annotation
    from trimesh import Trimesh

    from mujoco_mojo.runtime.signal_manager import SignalManager

logger = get_logger(__name__)

__all__ = [
    "AnyGeom",
    "GeomBox",
    "GeomCapsule",
    "GeomCylinder",
    "GeomEllipsoid",
    "GeomHField",
    "GeomMesh",
    "GeomPlane",
    "GeomSDF",
    "GeomSphere",
]

_REQUEST_CHANNEL_METADATA: dict[str, ColumnMetadata] = {
    "xpos": dim(Dimension.LENGTH) | TransformType.POINT.metadata,
    "xmat": dimensionless_metadata(),
    "xvelp": dim(Dimension.VELOCITY) | TransformType.VECTOR.metadata,
    "xvelr": angular_rate_metadata() | TransformType.VECTOR.metadata,
    "xaccp": dim(Dimension.ACCELERATION) | TransformType.VECTOR.metadata,
    "xaccr": angular_rate_metadata(per="second ** 2") | TransformType.VECTOR.metadata,
    "quat": dimensionless_metadata() | TransformType.QUATERNION.metadata,
}


def _channel_descriptions(name: str) -> dict[str, str]:
    """The built-in `description` of each channel of the geom called `name`."""
    return {
        "xpos": f"Position of the center of geom {name} in the world frame",
        "xmat": f"Orientation of geom {name} relative to the world frame, as a rotation matrix",
        "xvelp": f"Linear velocity of geom {name} in the world frame",
        "xvelr": f"Angular velocity of geom {name} in the world frame",
        "xaccp": f"Linear acceleration of geom {name} in the world frame",
        "xaccr": f"Angular acceleration of geom {name} in the world frame",
        "quat": f"Orientation of geom {name} relative to the world frame, as a quaternion",
    }


# the reference lists the attributes of a shape (`type`, `size`, `hfield`, `mesh`) between these four
_geom_names = ("name", "class_")
_geom_collision = ("contype", "conaffinity", "condim", "group", "priority")
_geom_physics = (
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
)
_geom_end = ("fitscale", "fluidshape", "fluidcoef", "user")


class GeomBase(XMLModel, ABC):
    """This element creates a geom, and attaches it rigidly to the body within which the geom is defined. Multiple geoms can be attached to the same body. At runtime they determine the appearance and collision properties of the body. At compile time they can also determine the inertial properties of the body, depending on the presence of the inertial element and the setting of the inertiafromgeom attribute of compiler. This is done by summing the masses and inertias of all geoms attached to the body with geom group in the range specified by the inertiagrouprange attribute of compiler. The geom masses and inertias are computed using the geom shape, a specified density or a geom mass which implies a density, and the assumption of uniform density.

    Geoms are not strictly required for physics simulation. One can create and simulate a model that only has bodies and joints. Such a model can even be visualized, using equivalent inertia boxes to represent bodies. Only contact forces would be missing from such a simulation. We do not recommend using such models, but knowing that this is possible helps clarify the role of bodies and geoms in MuJoCo.

    This is also used to determine the `SensorObjectType` using the `Sensor.get_sensor_object_type` staticmethod.
    """

    model_config = ConfigDict(extra="forbid")

    tag = "geom"

    children = ("plugin",)
    """The fields written as child elements."""

    _mjt_obj: ClassVar[mujoco.mjtObj | None] = mujoco.mjtObj.mjOBJ_GEOM

    xml_variant_attribute = "type"
    """A default class may give the type, which decides the kind of geom."""

    xml_class_supplied = ("size", "fromto", "mesh", "hfield")
    """What a default class may give that a geom needs."""

    name: GeomName | None = Field(default=None, strict=True)
    """Name of the geom."""

    class_: str | None = None
    """Defaults class for setting unspecified attributes."""

    contype: int = 1
    """This attribute and the next specify 32-bit integer bitmasks used for contact filtering of dynamically generated contact pairs. See Collision detection in the Computation chapter. Two geoms can collide if the contype of one geom is compatible with the conaffinity of the other geom or vice versa. Compatible means that the two bitmasks have a common bit set to 1."""

    conaffinity: int = 1
    """Bitmask for contact filtering; see contype above."""

    condim: Literal[1, 3, 4, 6] = 3
    """The dimensionality of the contact space for a dynamically generated contact pair is set to the maximum of the condim values of the two participating geoms. See Contact in the Computation chapter. The allowed values and their meaning are:

    | condim | Description                                                                                                                                                                                                                                 |
    |:-------|:------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
    | 1      | Frictionless contact.                                                                                                                                                                                                                       |
    | 3      | Regular frictional contact, opposing slip in the tangent plane.                                                                                                                                                                             |
    | 4      | Frictional contact, opposing slip in the tangent plane and rotation around the contact normal. This is useful for modeling soft contacts (independent of contact penetration).                                                              |
    | 6      | Frictional contact, opposing slip in the tangent plane, rotation around the contact normal and rotation around the two axes of the tangent plane. The latter frictional effects are useful for |preventing objects from indefinite rolling. |"""

    group: int = 0
    """This attribute specifies an integer group to which the geom belongs. The only effect on the physics is at compile time, when body masses and inertias are inferred from geoms selected based on their group; see inertiagrouprange attribute of compiler. At runtime this attribute is used by the visualizer to enable and disable the rendering of entire geom groups. By default, groups 0, 1 and 2 are visible, while all other groups are invisible. The group attribute can also be used as a tag for custom computations."""

    priority: int = 0
    """The geom priority determines how the properties of two colliding geoms are combined to form the properties of the contact. This interacts with option/fricmix and option/solmix. See Contact parameters."""

    material: MaterialName | None = Field(default=None, strict=True)
    """If specified, this attribute applies a material to the geom. Otherwise, if unspecified and the type of the geom is a mesh the compiler will apply the mesh asset material if present.

    The material determines the visual properties of the geom. The only exception is color: if the rgba attribute below is different from its internal default, it takes precedence while the remaining material properties are still applied. Note that if the same material is referenced from multiple geoms (as well as sites and tendons) and the user changes some of its properties at runtime, these changes will take effect immediately for all model elements referencing the material. This is because the compiler saves the material and its properties as a separate element in mjModel, and the elements using this material only keep a reference to it."""

    rgba: Vec4 = np.array((0.5, 0.5, 0.5, 1))
    """Instead of creating material assets and referencing them, this attribute can be used to set color and transparency only. This is not as flexible as the material mechanism, but is more convenient and is often sufficient. If the value of this attribute is different from the internal default, it takes precedence over the material."""

    castshadow: bool = True
    """If this attribute is true, the geom casts shadows when illuminated by shadow-casting lights (those with castshadow set to true). Setting this to false disables shadow casting for this geom while still allowing it to receive shadows and be lit normally."""

    friction: PartialVec3 = np.array((1, 0.005, 0.0001))
    """Contact friction parameters for dynamically generated contact pairs. The first number is the sliding friction, acting along both axes of the tangent plane. The second number is the torsional friction, acting around the contact normal. The third number is the rolling friction, acting around both axes of the tangent plane. The friction parameters for the contact pair are combined depending on option/fricmix and priority, as explained in Contact parameters. See the general Contact section for descriptions of the semantics of this attribute."""

    mass: float | None = None
    """If this attribute is specified, the density attribute below is ignored and the geom density is computed from the given mass, using the geom shape and the assumption of uniform density. The computed density is then used to obtain the geom inertia. Recall that the geom mass and inertia are only used during compilation, to infer the body mass and inertia if necessary. At runtime only the body inertial properties affect the simulation; the geom mass and inertia are not saved in mjModel."""

    density: float = 1000
    """Material density used to compute the geom mass and inertia. The computation is based on the geom shape and the assumption of uniform density. The internal default of 1000 is the density of water in SI units. This attribute is used only when the mass attribute above is unspecified. If shellinertia is "false" (the default), density has semantics of mass/volume; if "true", it has semantics of mass/area."""

    shellinertia: bool = False
    """If true, the geom's inertia is computed assuming that all the mass is concentrated on the surface. In this case density is interpreted as surface rather than volumetric density. This attribute only applies to primitive geoms and is ignored for meshes. Surface inertia for meshes can be specified by setting the asset/mesh/inertia attribute to "shell"."""

    solmix: float | None = Field(
        None,
        deprecated="Geom solmix is deprecated and MuJoCo ignores it. Set `Option.solmix` instead.",
    )
    """Removed in MuJoCo 4.1.0. This attribute is still accepted for backwards compatibility but is ignored and is not saved. It will be removed in a future release. Equal-priority contacts now combine `solref` and `solimp` according to the global `option/solmix` attribute."""

    solref: PartialVec2 = SOLREF_DEFAULT
    """Constraint solver parameters for contact simulation. Equal-priority pairs combine these parameters according to option/solmix. See Solver parameters and Contact parameters."""

    solimp: PartialVec5 = SOLIMP_DEFAULT
    """Constraint solver parameters for contact simulation. See Solver parameters."""

    margin: float = 0
    """Geometric inflation of the geom surface for the purpose of contact force generation. When the distance between two geom surfaces is below margin, the contact is considered active and contact forces are generated. The constraint impedance can be a function of distance, as explained in Solver parameters. The quantity this function is applied to is the distance between the two geoms minus the margin. See margin and gap."""

    gap: float = 0
    """Additional contact detection buffer beyond margin. When this value is positive, contacts are detected at distance margin + gap but forces are only generated at distance margin. Contacts with distance between margin and margin + gap are included in mjData.contact as inactive contacts (with efc_address = -1). These inactive contacts can be used for custom computations, for example by adhesion actuators which use contacts in the gap zone to generate adhesive forces without producing contact forces. See margin and gap."""

    surfacevel: PartialVec6 = np.array((0, 0, 0, 0, 0, 0))
    """Velocity of the geom's surface as seen by contacts, given as a velocity field sigma(x) with two components: a constant velocity v (first three numbers) and a rotational field with angular velocity ω (last three numbers) about the geom frame origin pp, both expressed in the geom frame:

    sigma(x)=v+ω*(x-p)

    A contact with the geom observes the surface moving along this field, with the velocity projected onto the contact's tangent plane: no normal velocity is imparted. When condim is 4 or larger, the angular velocity ω also drives torsional friction. surfacevel models surfaces that move while the geom itself does not: conveyor belts, treadmills and turntables can be constructed with no degrees of freedom. Friction drives touching bodies along the motion of the surface: objects placed on a conveyor are transported at belt speed, and a turntable (angular surface velocity about the cylinder axis) imparts tangential velocity that grows with radius. Surface velocities of two touching geoms compose as relative velocity, and compose correctly with body motion (a conveyor mounted on a moving vehicle works as expected). Note that this attribute describes the geom's entire surface: a box with constant surfacevel moves all six faces. When contact points are visualized, a contact with a moving surface additionally displays an arrow along the tangential surface velocity at the contact point. This attribute can be modified at runtime."""

    adhesion: float = 0
    """Adhesive force of contacts with this geom, in units of force. Geometrically, the friction cone is translated down along the normal so that the force origin lies strictly inside it: each contact can pull with up to adhesion before breaking, and the friction budget becomes μ(f_N+adhesion). Contacts resist sliding even under zero normal force, the defining property of cohesive materials. This is useful for sticky materials (tape, gecko feet, tacky rubber) and as a physical stabilizer for grasping. The adhesion of a contact is the sum of the values of the two contacting geoms, or the value of the higher-priority geom if priorities differ; an explicit contact pair overrides both. Note that adhesion is per contact: a box face resting on a plane generates four contact points and therefore four times the pull-off force of a single-point contact. To let adhesion act across a small separation (attraction at a distance), set gap to the desired interaction range. This can be used to model magnets. Resting penetration is unaffected by adhesion (the compression behavior of the contact is unchanged; only a tensile branch is added), and mj_contactForce reports the net interface force, whose normal component can be negative under tension. The underlying model is described in the Computation chapter. Under IPC, static geoms (`body_weldid == 0`) with nonzero `adhesion` also participate in flex-geom flex adhesion (as a per-vertex force in N using gap as the detachment range). For adhesion as a controlled force — switched on and off like a vacuum gripper, dividing a total force between a body's contacts and pressing the bodies together — see the adhesion actuator."""

    fromto: Vec6 | None = None
    """This attribute can only be used with capsule, box, cylinder and ellipsoid geoms. It provides an alternative specification of the geom length as well as the frame position and orientation. The six numbers are the 3D coordinates of one point followed by the 3D coordinates of another point. The elongated part of the geom connects these two points, with the +Z axis of the geom's frame oriented from the first towards the second point, while in the perpendicular direction, the geom sizes are both equal to the first value of the size attribute. The frame orientation is obtained with the same procedure as the zaxis attribute described in Frame orientations. The frame position is in the middle between the end points. If this attribute is specified, the remaining position and orientation-related attributes are ignored. The image on the right demonstrates use of fromto with the four supported geoms, using identical Z values. The model is here. Note that the fromto semantics of capsule are unique: the two end points specify the segment around which the radius defines the capsule surface."""

    pose: AnyPose = PoseQuat()
    """Position and orientation of the geom, specified in the frame of the body where the geom is defined."""

    fitscale: float = 1
    """This attribute is used only when a primitive geometric type is being fitted to a mesh asset. The scale specified here is relative to the output of the automated fitting procedure. The default value of 1 leaves the result unchanged, a value of 2 makes all sizes of the fitted geom two times larger."""

    fluidshape: FluidShape = FluidShape.NONE
    """"ellipsoid" activates the geom-level fluid interaction model based on an ellipsoidal approximation of the geom shape. When active, the model based on body inertia sizes is disabled for the body in which the geom is defined. See section on ellipsoid-based fluid interaction model for details."""

    fluidcoef: PartialVec5 = np.array((0.5, 0.25, 1.5, 1.0, 1.0))
    """Dimensionless coefficients of fluid interaction model, as follows. See section on ellipsoid-based fluid interaction model for details.

    | Index | Description              | Symbol     | Default |
    |:------|:-------------------------|:-----------|:--------|
    | 0     | Blunt drag coefficient   | CD,blunt   | 0.5     |
    | 1     | Slender drag coefficient | CD,slender | 0.25    |
    | 2     | Angular drag coefficient | CD,angular | 1.5     |
    | 3     | Kutta lift coefficient   | CK         | 1.0     |
    | 4     | Magnus lift coefficient  | CM         | 1.0     |"""

    user: VecN | None = None
    """See User parameters."""

    plugin: Plugin | None = None
    """Associate this geom with an engine plugin. Either plugin or instance are required."""

    @classmethod
    def _xml_variant(cls, attrs: Mapping[str, str]) -> object:
        return attrs.get("type", GeomType.SPHERE)

    def geom_xpos(self, state: MjState) -> Vec3:
        """Returns the position of the center of the geom."""
        return state.data.geom_xpos[self.get_id(state.model)]

    def geom_size(self, state: MjState) -> Vec3:
        return state.model.geom_size[self.get_id(state.model)]

    def geom_aabb_radius(self, state: MjState) -> float:
        """Returns the radius of a bounding sphere of the geom wrapped to its AABB."""
        return float(np.max(self.geom_size(state)))

    def rbound(self, state: MjState) -> float:
        """Returns the radius of a bounding sphere of the geom."""
        return float(state.model.geom_rbound[self.get_id(state.model)])

    def can_collide_with(self, state: MjState, other: GeomBase) -> bool:
        """Whether `contype` and `conaffinity` let the two geoms collide. An explicit contact pair is not considered."""
        # the compiled model has what default classes set, which the fields of this object do not
        model = state.model
        first, second = self.get_id(model), other.get_id(model)
        return bool(
            model.geom_contype[first] & model.geom_conaffinity[second]
            or model.geom_contype[second] & model.geom_conaffinity[first]
        )

    def rt_pos(self, state: MjState) -> Vec3:
        """Returns the world position of the center of the geom."""
        return state.data.geom_xpos[self.get_id(state.model)]

    def rt_xmat(self, state: MjState, flatten: bool = False) -> Mat3:
        """Rotation matrix the geom during runtime."""
        return (
            state.data.geom_xmat[self.get_id(state.model)]
            if flatten
            else state.data.geom_xmat[self.get_id(state.model)].reshape(3, 3)
        )

    def rt_quat(self, state: MjState) -> Vec4:
        """Returns the (w, x, y, z) quaternion from the geom's rotation matrix.

        Uses MuJoCo's internal C utility for speed.
        """
        quat = np.empty(4)
        mujoco.mju_mat2Quat(quat, self.rt_xmat(state, flatten=True))
        return quat

    def rt_xvel(self, state: MjState) -> Vec6:
        """Returns the 6D velocity vector (ang, lin) in world coordinates."""
        if self._mjt_obj is None:
            raise TypeError(f"{type(self).__name__} has no MuJoCo object type")
        res = np.zeros(6)
        mujoco.mj_objectVelocity(
            state.model, state.data, self._mjt_obj, self.get_id(state.model), res, 0
        )
        return res

    def rt_xvelp(self, state: MjState) -> Vec3:
        """Returns 3D linear velocity in world frame."""
        return self.rt_xvel(state)[3:6]

    def rt_xvelr(self, state: MjState) -> Vec3:
        """Returns 3D angular velocity in world frame."""
        return self.rt_xvel(state)[0:3]

    def rt_xacc(self, state: MjState) -> Vec6:
        """Returns the 6D acceleration vector (ang, lin) in world coordinates.

        This reads `mjData.cacc`/`cdof_dot` under the hood (via `mj_objectAcceleration`), which require `mj_rnePostConstraint` to have run. This method calls `state.ensure_rne_post_constraint()` itself before reading, so it's always fresh.

        Raises:
            TypeError: If the class has no MuJoCo object type.

        """
        if self._mjt_obj is None:
            raise TypeError(f"{type(self).__name__} has no MuJoCo object type")
        state.ensure_rne_post_constraint()
        res = np.zeros(6)
        mujoco.mj_objectAcceleration(
            state.model, state.data, self._mjt_obj, self.get_id(state.model), res, 0
        )
        return res

    def rt_xaccp(self, state: MjState) -> Vec3:
        """Returns 3D linear acceleration in world frame."""
        return self.rt_xacc(state)[3:6]

    def rt_xaccr(self, state: MjState) -> Vec3:
        """Returns 3D angular acceleration in world frame."""
        return self.rt_xacc(state)[0:3]

    def request(
        self,
        signal_manager: SignalManager | None = None,
        channels: list[
            Literal["xpos", "xmat", "xvelp", "xvelr", "xaccp", "xaccr", "quat"]
        ]
        | dict[
            Literal["xpos", "xmat", "xvelp", "xvelr", "xaccp", "xaccr", "quat"],
            MetadataLike | None,
        ] = ["xpos", "xvelp", "xvelr", "xaccp", "xaccr", "quat"],
    ) -> None:
        """Registers specific channels for logging.

        | Channel | Description                          | Type |
        |:--------|:-------------------------------------|:-----|
        | `xpos`  | world position of the geom's center  | xyzm |
        | `xmat`  | world rotation matrix                | mat9 |
        | `xvelp` | linear velocity in world frame       | xyzm |
        | `xvelr` | angular velocity in world frame      | xyzm |
        | `xaccp` | linear acceleration in world frame   | xyzm |
        | `xaccr` | angular acceleration in world frame  | xyzm |
        | `quat`  | world orientation quaternion         | quat |

        Each channel is posted under `subgroups=(geom_name, channel)`.

        * An `xyzm` is a cartesian vector, posted as 4 values (`x`, `y`, `z`, and its magnitude `m`).
        * A `mat9` is a flattened 3x3 matrix, posted as 9 values with `attr` set to `0`-`8`.
        * A `quat` is an orientation quaternion, posted as 4 values (`w`, `x`, `y`, `z`).

        Each signal is tagged with built-in `dimension`/`unit` metadata for its channel (e.g. `xpos` is tagged as a length, `xaccr` as an angular acceleration in radians/second^2).

        If `signal_manager` is omitted, the `SignalManager` of the active `RuntimeManager` `with` block is used. If that `RuntimeManager` has no `SignalManager` configured, this is a no-op.

        Args:
            signal_manager: The signal manager to register the sampler with.
            channels: The geom data channels to log. Pass a list to select channels, or a dict mapping channel name to metadata overrides (or `None`) to select channels and attach per-channel metadata in one step.

        Raises:
            ValueError: If the geom has no name.

        """
        from mujoco_mojo.runtime.signal_manager import resolve_signal_manager

        signal_manager = resolve_signal_manager(signal_manager)
        if signal_manager is None:
            return

        if self.name is None:
            msg = f"Cannot request telemetry for an unnamed {self.tag}."
            logger.error(msg)
            raise ValueError(msg)

        if isinstance(channels, dict):
            _meta = cast("MetadataOverrides", channels)
            channels = list(channels.keys())
        else:
            _meta = {}

        name = f"{self.name}"
        descriptions = _channel_descriptions(name)
        columns: dict[str, tuple[Column, ...]] = {}

        def channel_columns(
            channel: str, state: MjState, attrs: Iterable[str]
        ) -> tuple[Column, ...]:
            # built on a channel's first sample (its metadata depends on the unit
            # system), then reused: this runs every timestep
            cols = columns.get(channel)
            if cols is None:
                meta = merge_signal_metadata(
                    _REQUEST_CHANNEL_METADATA.get(channel),
                    channel,
                    _meta,
                    unit_system=state.us,
                    description=descriptions.get(channel, ""),
                )
                cols = columns[channel] = fan_out(
                    SignalCategory.GEOMS, (name, channel), attrs, meta
                )
            return cols

        def sample(state: MjState) -> None:
            for channel in channels:
                # Manual mapping to avoid getattr
                match channel:
                    case "xpos":
                        val = self.rt_pos(state)
                    case "xmat":
                        val = self.rt_xmat(state)
                    case "xvelp":
                        val = self.rt_xvelp(state)
                    case "xvelr":
                        val = self.rt_xvelr(state)
                    case "xaccp":
                        val = self.rt_xaccp(state)
                    case "xaccr":
                        val = self.rt_xaccr(state)
                    case "quat":
                        val = self.rt_quat(state)

                        signal_manager.post_many(
                            val, channel_columns(channel, state, "wxyz")
                        )
                        continue
                    case _:
                        continue

                # Handle 3-vectors (pos, vel, acc)
                if val.ndim == 1 and len(val) <= 3:
                    # vector output (x, y, z + magnitude)
                    signal_manager.post_vector(
                        val, channel_columns(channel, state, "xyzm")
                    )
                else:
                    # Handle flattened matrices (xmat)
                    signal_manager.post_many(
                        val.ravel(), channel_columns(channel, state, MATRIX_ATTRS)
                    )

        signal_manager.register_sampler(sample)


class GeomPlane(GeomBase):
    """This element creates a plane geometry."""

    attributes = (
        *_geom_names,
        "type",
        *_geom_collision,
        "size",
        *_geom_physics,
        *_geom_end,
    )
    type: Literal[GeomType.PLANE] = GeomType.PLANE
    """Type of geometric shape.

    The `plane` type defines a plane which is infinite for collision detection purposes. It can only be attached to the world body or static children of the world. The plane passes through a point specified via the pos attribute. It is normal to the Z axis of the geom's local frame. The +Z direction corresponds to empty space. Thus the position and orientation defaults of (0,0,0) and (1,0,0,0) would create a ground plane at Z=0 elevation, with +Z being the vertical direction in the world (which is MuJoCo's convention). Since the plane is infinite, it could have been defined using any other point in the plane. The specified position however has additional meaning with regard to rendering. If either of the first two size parameters are positive, the plane is rendered as a rectangle of finite size (in the positive dimensions). This rectangle is centered at the specified position. Three size parameters are required. The first two specify the half- size of the rectangle along the X and Y axes. The third size parameter is unusual: it specifies the spacing between the grid subdivisions of the plane for rendering purposes. The subdivisions are revealed in wireframe rendering mode, but in general they should not be used to paint a grid over the ground plane (textures should be used for that purpose). Instead their role is to improve lighting and shadows, similar to the subdivisions used to render boxes. When planes are viewed from the back, the are automatically made semi-transparent. Planes and the +Z faces of boxes are the only surfaces that can show reflections, if the material applied to the geom has positive reflection. To render an infinite plane, set the first two size parameters to zero.
    """

    size: Vec3 | None = None
    """X half-size; Y half-size; spacing between square grid lines for rendering. If either the X or Y half-size is 0, the plane is rendered as infinite in the dimension(s) with 0 size.

    Geom size parameters. The number of required parameters and their meaning depends on the geom type as documented under the type attribute. Here we only provide a summary. All required size parameters must be positive; the internal defaults correspond to invalid settings. Note that when a non-mesh geom type references a mesh, a geometric primitive of that type is fitted to the mesh. In that case the sizes are obtained from the mesh, and the geom size parameters are ignored. Thus the number and description of required size parameters in the table below only apply to geoms that do not reference meshes.
    """

    @model_validator(mode="after")
    def require_size(self) -> Self:
        """Requires a size, unless a default class may give it."""
        self._require("size")
        return self


class GeomHField(GeomBase):
    """This element creates a height field geometry."""

    attributes = (
        *_geom_names,
        "type",
        *_geom_collision,
        "size",
        *_geom_physics,
        "hfield",
        *_geom_end,
    )
    type: Literal[GeomType.HFIELD] = GeomType.HFIELD
    """Type of geometric shape.

    The `hfield` type defines a height field geom. The geom must reference the desired height field asset with the hfield attribute below. The position and orientation of the geom set the position and orientation of the height field. The size of the geom is ignored, and the size parameters of the height field asset are used instead. See the description of the hfield element. Similar to planes, height field geoms can only be attached to the world body or to static children of the world.
    """

    size: PartialVec3 | None = None
    """Geom size parameters. The number of required parameters and their meaning depends on the geom type as documented under the type attribute. Here we only provide a summary. All required size parameters must be positive; the internal defaults correspond to invalid settings. Note that when a non-mesh geom type references a mesh, a geometric primitive of that type is fitted to the mesh. In that case the sizes are obtained from the mesh, and the geom size parameters are ignored. Thus the number and description of required size parameters in the table below only apply to geoms that do not reference meshes."""

    hfield: HFieldName | None = Field(default=None, strict=True)
    """This attribute must be specified if and only if the geom type is "hfield". It references the height field asset to be instantiated at the position and orientation of the geom frame."""

    @model_validator(mode="after")
    def require_hfield(self) -> Self:
        """Requires a height field, unless a default class may give it."""
        self._require("hfield")
        return self


class _FittableGeom(GeomBase, ABC):
    """A primitive geom, sized by its `size` or fitted to a mesh."""

    _size_length: ClassVar[int]
    """How many numbers `size` takes when there is no `fromto` to give the length."""

    # each shape narrows this to the numbers it takes, which only `Any` allows
    size: Any = None
    mesh: MeshName | None = Field(default=None, strict=True)

    @model_validator(mode="after")
    def require_size_or_mesh(self) -> Self:
        """Requires every number of `size`, unless `fromto` or a fitted mesh supplies them."""
        if self.mesh is not None or self._inherits:
            return self
        if self.size is None:
            msg = f"A {type(self).__name__} needs a size, a mesh to fit, or a `class_` that gives one."
            logger.error(msg)
            raise ValueError(msg)
        given = np.size(self.size)
        if self.fromto is None and given < self._size_length:
            msg = f"A {type(self).__name__} without a fromto takes {self._size_length} numbers in size, but {given} were given."
            logger.error(msg)
            raise ValueError(msg)
        return self


class GeomSphere(_FittableGeom):
    """This element creates a sphere geometry."""

    attributes = (
        *_geom_names,
        "type",
        *_geom_collision,
        "size",
        *_geom_physics,
        "mesh",
        *_geom_end,
    )
    _size_length = 1

    type: Literal[GeomType.SPHERE] = GeomType.SPHERE
    """Type of geometric shape. The keywords have the following meaning:

    The `sphere` type defines a sphere. This and the next four types correspond to built-in geometric primitives. These primitives are treated as analytic surfaces for collision detection purposes, in many cases relying on custom pair- wise collision routines. Models including only planes, spheres, capsules and boxes are the most efficient in terms of collision detection. Other geom types invoke the general-purpose convex collider. The sphere is centered at the geom's position. Only one size parameter is used, specifying the radius of the sphere. Rendering of geometric primitives is done with automatically generated meshes whose density can be adjusted via quality. The sphere mesh is triangulated along the lines of latitude and longitude, with the Z axis passing through the north and south pole. This can be useful in wireframe mode for visualizing frame orientation."""

    size: float | None = None
    """Radius of the sphere.

    Geom size parameters. The number of required parameters and their meaning depends on the geom type as documented under the type attribute. Here we only provide a summary. All required size parameters must be positive; the internal defaults correspond to invalid settings. Note that when a non-mesh geom type references a mesh, a geometric primitive of that type is fitted to the mesh. In that case the sizes are obtained from the mesh, and the geom size parameters are ignored. Thus the number and description of required size parameters in the table below only apply to geoms that do not reference meshes.
    """

    mesh: MeshName | None = Field(default=None, strict=True)
    """If the geom type is "mesh", this attribute is required. It references the mesh asset to be instantiated. This attribute can also be specified if the geom type corresponds to a geometric primitive, namely one of "sphere", "capsule", "cylinder", "ellipsoid", "box". In that case the primitive is automatically fitted to the mesh asset referenced here. The fitting procedure uses either the equivalent inertia box or the axis-aligned bounding box of the mesh, as determined by the attribute fitaabb of compiler. The resulting size of the fitted geom is usually what one would expect, but if not, it can be further adjusted with the fitscale attribute below. In the compiled mjModel the geom is represented as a regular geom of the specified primitive type, and there is no reference to the mesh used for fitting."""


class GeomCapsule(_FittableGeom):
    """This element creates a capsule geometry."""

    attributes = (
        *_geom_names,
        "type",
        *_geom_collision,
        "size",
        *_geom_physics,
        "mesh",
        *_geom_end,
    )
    _size_length = 2

    type: Literal[GeomType.CAPSULE] = GeomType.CAPSULE
    """Type of geometric shape.

    The `capsule` type defines a capsule, which is a cylinder capped with two half-spheres. It is oriented along the Z axis of the geom's frame. When the geom frame is specified in the usual way, two size parameters are required: the radius of the capsule followed by the half-height of the cylinder part. However capsules as well as cylinders can also be thought of as connectors, allowing an alternative specification with the fromto attribute below. In that case only one size parameter is required, namely the radius of the capsule.
    """

    size: PartialVec2 | float | None = None
    """Radius of the capsule; half-length of the cylinder part when not using the fromto specification.

    Geom size parameters. The number of required parameters and their meaning depends on the geom type as documented under the type attribute. Here we only provide a summary. All required size parameters must be positive; the internal defaults correspond to invalid settings. Note that when a non-mesh geom type references a mesh, a geometric primitive of that type is fitted to the mesh. In that case the sizes are obtained from the mesh, and the geom size parameters are ignored. Thus the number and description of required size parameters in the table below only apply to geoms that do not reference meshes.
    """

    mesh: MeshName | None = Field(default=None, strict=True)
    """If the geom type is "mesh", this attribute is required. It references the mesh asset to be instantiated. This attribute can also be specified if the geom type corresponds to a geometric primitive, namely one of "sphere", "capsule", "cylinder", "ellipsoid", "box". In that case the primitive is automatically fitted to the mesh asset referenced here. The fitting procedure uses either the equivalent inertia box or the axis-aligned bounding box of the mesh, as determined by the attribute fitaabb of compiler. The resulting size of the fitted geom is usually what one would expect, but if not, it can be further adjusted with the fitscale attribute below. In the compiled mjModel the geom is represented as a regular geom of the specified primitive type, and there is no reference to the mesh used for fitting."""


class GeomEllipsoid(_FittableGeom):
    """This element creates a ellipsoid geometry."""

    attributes = (
        *_geom_names,
        "type",
        *_geom_collision,
        "size",
        *_geom_physics,
        "mesh",
        *_geom_end,
    )
    _size_length = 3

    type: Literal[GeomType.ELLIPSOID] = GeomType.ELLIPSOID
    """Type of geometric shape.

    The `ellipsoid` type defines a ellipsoid. This is a sphere scaled separately along the X, Y and Z axes of the local frame. It requires three size parameters, corresponding to the three radii. Note that even though ellipsoids are smooth, their collisions are handled via the general-purpose convex collider. The only exception are plane-ellipsoid collisions which are computed analytically.
    """

    size: PartialVec3 | None = None
    """X radius; Y radius; Z radius.

    Geom size parameters. The number of required parameters and their meaning depends on the geom type as documented under the type attribute. Here we only provide a summary. All required size parameters must be positive; the internal defaults correspond to invalid settings. Note that when a non-mesh geom type references a mesh, a geometric primitive of that type is fitted to the mesh. In that case the sizes are obtained from the mesh, and the geom size parameters are ignored. Thus the number and description of required size parameters in the table below only apply to geoms that do not reference meshes.
    """

    mesh: MeshName | None = Field(default=None, strict=True)
    """If the geom type is "mesh", this attribute is required. It references the mesh asset to be instantiated. This attribute can also be specified if the geom type corresponds to a geometric primitive, namely one of "sphere", "capsule", "cylinder", "ellipsoid", "box". In that case the primitive is automatically fitted to the mesh asset referenced here. The fitting procedure uses either the equivalent inertia box or the axis-aligned bounding box of the mesh, as determined by the attribute fitaabb of compiler. The resulting size of the fitted geom is usually what one would expect, but if not, it can be further adjusted with the fitscale attribute below. In the compiled mjModel the geom is represented as a regular geom of the specified primitive type, and there is no reference to the mesh used for fitting."""


class GeomCylinder(_FittableGeom):
    """This element creates a cylinder geometry."""

    attributes = (
        *_geom_names,
        "type",
        *_geom_collision,
        "size",
        *_geom_physics,
        "mesh",
        *_geom_end,
    )
    _size_length = 2

    type: Literal[GeomType.CYLINDER] = GeomType.CYLINDER
    """Type of geometric shape.

    The `cylinder` type defines a cylinder. It requires two size parameters: the radius and half-height of the cylinder. The cylinder is oriented along the Z axis of the geom's frame. It can alternatively be specified with the fromto attribute below.
    """

    size: PartialVec2 | float | None = None
    """Radius of the cylinder; half-length of the cylinder when not using the fromto specification.

    Geom size parameters. The number of required parameters and their meaning depends on the geom type as documented under the type attribute. Here we only provide a summary. All required size parameters must be positive; the internal defaults correspond to invalid settings. Note that when a non-mesh geom type references a mesh, a geometric primitive of that type is fitted to the mesh. In that case the sizes are obtained from the mesh, and the geom size parameters are ignored. Thus the number and description of required size parameters in the table below only apply to geoms that do not reference meshes.
    """

    mesh: MeshName | None = Field(default=None, strict=True)
    """If the geom type is "mesh", this attribute is required. It references the mesh asset to be instantiated. This attribute can also be specified if the geom type corresponds to a geometric primitive, namely one of "sphere", "capsule", "cylinder", "ellipsoid", "box". In that case the primitive is automatically fitted to the mesh asset referenced here. The fitting procedure uses either the equivalent inertia box or the axis-aligned bounding box of the mesh, as determined by the attribute fitaabb of compiler. The resulting size of the fitted geom is usually what one would expect, but if not, it can be further adjusted with the fitscale attribute below. In the compiled mjModel the geom is represented as a regular geom of the specified primitive type, and there is no reference to the mesh used for fitting."""


class GeomBox(_FittableGeom):
    """This element creates a box geometry."""

    attributes = (
        *_geom_names,
        "type",
        *_geom_collision,
        "size",
        *_geom_physics,
        "mesh",
        *_geom_end,
    )
    _size_length = 3

    type: Literal[GeomType.BOX] = GeomType.BOX
    """Type of geometric shape.

    The `box` type defines a box. Three size parameters are required, corresponding to the half-sizes of the box along the X, Y and Z axes of the geom's frame. Note that box-box collisions can generate up to 8 contact points.
    """

    size: PartialVec3 | None = None
    """X half-size; Y half-size; Z half-size.

    Geom size parameters. The number of required parameters and their meaning depends on the geom type as documented under the type attribute. Here we only provide a summary. All required size parameters must be positive; the internal defaults correspond to invalid settings. Note that when a non-mesh geom type references a mesh, a geometric primitive of that type is fitted to the mesh. In that case the sizes are obtained from the mesh, and the geom size parameters are ignored. Thus the number and description of required size parameters in the table below only apply to geoms that do not reference meshes.
    """

    mesh: MeshName | None = Field(default=None, strict=True)
    """If the geom type is "mesh", this attribute is required. It references the mesh asset to be instantiated. This attribute can also be specified if the geom type corresponds to a geometric primitive, namely one of "sphere", "capsule", "cylinder", "ellipsoid", "box". In that case the primitive is automatically fitted to the mesh asset referenced here. The fitting procedure uses either the equivalent inertia box or the axis-aligned bounding box of the mesh, as determined by the attribute fitaabb of compiler. The resulting size of the fitted geom is usually what one would expect, but if not, it can be further adjusted with the fitscale attribute below. In the compiled mjModel the geom is represented as a regular geom of the specified primitive type, and there is no reference to the mesh used for fitting."""


class GeomMesh(GeomBase, ProximityMixin):
    """This element creates a mesh geometry."""

    attributes = (
        *_geom_names,
        "type",
        *_geom_collision,
        "size",
        *_geom_physics,
        "mesh",
        *_geom_end,
    )
    type: Literal[GeomType.MESH] = GeomType.MESH
    """Type of geometric shape.

    The `mesh` type defines a mesh. The geom must reference the desired mesh asset with the mesh attribute. Note that mesh assets can also be referenced from other geom types, causing primitive shapes to be fitted; see below. The size is determined by the mesh asset and the geom size parameters are ignored. Unlike all other geoms, the position and orientation of mesh geoms after compilation do not equal the settings of the corresponding attributes here. Instead they are offset by the translation and rotation that were needed to center and align the mesh asset in its own coordinate frame. Recall the discussion of centering and alignment in the mesh element.
    """

    size: PartialVec3 | None = None
    """Geom size parameters. The number of required parameters and their meaning depends on the geom type as documented under the type attribute. Here we only provide a summary. All required size parameters must be positive; the internal defaults correspond to invalid settings. Note that when a non-mesh geom type references a mesh, a geometric primitive of that type is fitted to the mesh. In that case the sizes are obtained from the mesh, and the geom size parameters are ignored. Thus the number and description of required size parameters in the table below only apply to geoms that do not reference meshes."""

    mesh: MeshName | None = Field(default=None, strict=True)
    """If the geom type is "mesh", this attribute is required. It references the mesh asset to be instantiated. This attribute can also be specified if the geom type corresponds to a geometric primitive, namely one of "sphere", "capsule", "cylinder", "ellipsoid", "box". In that case the primitive is automatically fitted to the mesh asset referenced here. The fitting procedure uses either the equivalent inertia box or the axis-aligned bounding box of the mesh, as determined by the attribute fitaabb of compiler. The resulting size of the fitted geom is usually what one would expect, but if not, it can be further adjusted with the fitscale attribute below. In the compiled mjModel the geom is represented as a regular geom of the specified primitive type, and there is no reference to the mesh used for fitting."""

    @model_validator(mode="after")
    def require_mesh(self) -> Self:
        """Requires a mesh, unless a default class may give it."""
        self._require("mesh")
        return self

    def _mesh_dataid(self, mj_model: mujoco.MjModel) -> int:
        return int(mj_model.geom_dataid[self.get_id(mj_model)])

    def _proximity_name(self) -> str | None:
        return self.name

    def trimesh(self, mj_model: mujoco.MjModel) -> Trimesh:
        """The geom's compiled mesh as a `Trimesh`."""
        import trimesh

        # get mesh id and data from mujoco
        mesh_id = self._mesh_dataid(mj_model)

        if mesh_id == -1:
            msg = "Exact proximity mesh tool is not currently supported for geoms of this type. Please use the `SPHERE_TO_SPHERE`/`CONVEX_HULL` algorithm, or convert the Geom to a GeomMesh."
            logger.error(msg)
            raise TypeError(msg)

        # extract vertices and faces
        if self._local_verts is None:
            adr = mj_model.mesh_vertadr[mesh_id]
            num = mj_model.mesh_vertnum[mesh_id]
            self._local_verts = mj_model.mesh_vert[adr : adr + num].copy()

        f_adr = mj_model.mesh_faceadr[mesh_id]
        f_num = mj_model.mesh_facenum[mesh_id]
        self._local_faces = mj_model.mesh_face[f_adr : f_adr + f_num].copy()

        # create a trimesh and its proximity query
        self._baked_mesh = trimesh.Trimesh(
            vertices=self._local_verts, faces=self._local_faces
        )
        return self._baked_mesh


class GeomSDF(GeomBase):
    """A geom shaped by a signed distance function."""

    attributes = (
        *_geom_names,
        "type",
        *_geom_collision,
        "size",
        *_geom_physics,
        "mesh",
        *_geom_end,
    )
    type: Literal[GeomType.SDF] = GeomType.SDF
    """Type of geometric shape.

    The `sdf` type defines a signed distance field (SDF, also referred to as signed distance function). In order to visualize the SDF, a custom mesh must be specified using the mesh/plugin attribute. See the model/plugin/sdf/ directory for example models with SDF geometries. For more details regarding SDF plugins, see the Extensions chapter.
    """

    size: PartialVec3 | None = None
    """Geom size parameters. The number of required parameters and their meaning depends on the geom type as documented under the type attribute. Here we only provide a summary. All required size parameters must be positive; the internal defaults correspond to invalid settings. Note that when a non-mesh geom type references a mesh, a geometric primitive of that type is fitted to the mesh. In that case the sizes are obtained from the mesh, and the geom size parameters are ignored. Thus the number and description of required size parameters in the table below only apply to geoms that do not reference meshes."""

    mesh: MeshName | None = Field(default=None, strict=True)
    """If the geom type is "mesh", this attribute is required. It references the mesh asset to be instantiated. This attribute can also be specified if the geom type corresponds to a geometric primitive, namely one of "sphere", "capsule", "cylinder", "ellipsoid", "box". In that case the primitive is automatically fitted to the mesh asset referenced here. The fitting procedure uses either the equivalent inertia box or the axis-aligned bounding box of the mesh, as determined by the attribute fitaabb of compiler. The resulting size of the fitted geom is usually what one would expect, but if not, it can be further adjusted with the fitscale attribute below. In the compiled mjModel the geom is represented as a regular geom of the specified primitive type, and there is no reference to the mesh used for fitting."""

    @model_validator(mode="after")
    def require_mesh(self) -> Self:
        """Requires a mesh, unless a default class may give it."""
        self._require("mesh")
        return self


AnyGeom = Annotated[
    GeomPlane
    | GeomHField
    | GeomSphere
    | GeomCapsule
    | GeomEllipsoid
    | GeomCylinder
    | GeomBox
    | GeomMesh
    | GeomSDF,
    Field(discriminator="type"),
]
