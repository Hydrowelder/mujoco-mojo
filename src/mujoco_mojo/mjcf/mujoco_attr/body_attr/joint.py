# SPDX-FileCopyrightText: 2021 DeepMind Technologies Limited
# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0
# SPDX-License-Identifier: CC-BY-4.0

"""The `<joint>` element."""

from __future__ import annotations

from collections.abc import Iterable
from typing import TYPE_CHECKING, ClassVar, Literal, cast

import mujoco
import numpy as np
from pydantic import Field, PrivateAttr

from mujoco_mojo.mj_state import MjState
from mujoco_mojo.mjcf.defaults import SOLIMP_DEFAULT, SOLREF_DEFAULT
from mujoco_mojo.mjcf.mujoco_attr.transmission_units import joint_type_metadata
from mujoco_mojo.mjcf.position import Pos
from mujoco_mojo.mjcf.xml_model import XMLModel
from mujoco_mojo.typing import (
    ActuatorForceLimited,
    JointLimited,
    JointName,
    JointType,
    PartialVec2,
    PartialVec3,
    PartialVec5,
    SignalCategory,
    Vec2,
    Vec3,
    Vec6,
    VecN,
)
from mujoco_mojo.utils.column import Column, fan_out
from mujoco_mojo.utils.log import get_logger
from mujoco_mojo.utils.utils import norm
from mujoco_mojo.utils.signal_metadata import (
    MetadataLike,
    MetadataOverrides,
    ColumnMetadata,
    Dimension,
    TransformType,
    angular_rate_metadata,
    dim,
    dimensionless_metadata,
    merge_signal_metadata,
    torque_metadata,
)

if TYPE_CHECKING:
    from mujoco_mojo.runtime.signal_manager import SignalManager
    from mujoco_mojo.stochas import UnitSystem

logger = get_logger(__name__)

__all__ = ["Joint"]

# built once: the sampler runs every timestep
_FREE_POSITION_META = dim(Dimension.LENGTH) | TransformType.POINT.metadata
_QUATERNION_META = dimensionless_metadata() | TransformType.QUATERNION.metadata
_LINEAR_VECTOR_META = {
    "qvel": dim(Dimension.VELOCITY) | TransformType.VECTOR.metadata,
    "frc": dim(Dimension.FORCE) | TransformType.VECTOR.metadata,
}
_ANGULAR_VECTOR_META = {
    "qvel": angular_rate_metadata() | TransformType.VECTOR.metadata,
    "frc": torque_metadata() | TransformType.VECTOR.metadata,
}

_FORCE_SOURCES = {
    "qfrc_actuator": "actuators",
    "qfrc_constraint": "constraints",
    "qfrc_passive": "passive elements",
}
"""What applies the force or torque of each `qfrc_*` channel."""


def _channel_descriptions(name: str, jnt_type: int) -> dict[str, str]:
    """The built-in `description` of each channel of the joint called `name`, which is of type `jnt_type`.

    A free joint splits into the `pos_`, `quat_`, `lin_` and `ang_` channels. MuJoCo expresses a free joint's linear parts in the world frame and every angular part of a free or ball joint in the local frame of the joint's body, so the descriptions say so. A hinge or slide joint's values are coordinates along its own axis, which have no frame to name.

    Returns:
        The descriptions, by channel.

    """
    if jnt_type == mujoco.mjtJoint.mjJNT_FREE:
        descriptions = {
            "pos_qpos": f"Position of free joint {name} in the world frame",
            "quat_qpos": f"Orientation of free joint {name} relative to the world frame, as a quaternion",
            "lin_qvel": f"Linear velocity of free joint {name} in the world frame",
            "ang_qvel": f"Angular velocity of free joint {name} in the local frame of its body",
        }
        for channel, source in _FORCE_SOURCES.items():
            descriptions[f"lin_{channel}"] = (
                f"Force applied to free joint {name} by {source}, in the world frame"
            )
            descriptions[f"ang_{channel}"] = (
                f"Torque applied to free joint {name} by {source}, in the local frame of its body"
            )
        return descriptions
    if jnt_type == mujoco.mjtJoint.mjJNT_BALL:
        descriptions = {
            "qpos": f"Rotation of ball joint {name} from its reference orientation, as a quaternion",
            "qvel": f"Angular velocity of ball joint {name} in the local frame of its body",
        }
        for channel, source in _FORCE_SOURCES.items():
            descriptions[channel] = (
                f"Torque applied to ball joint {name} by {source}, in the local frame of its body"
            )
        return descriptions
    descriptions = {
        "qpos": f"Position of joint {name}",
        "qvel": f"Velocity of joint {name}",
    }
    for channel, source in _FORCE_SOURCES.items():
        descriptions[channel] = f"Force or torque applied to joint {name} by {source}"
    return descriptions


class Joint(XMLModel):
    """This element creates a joint. As explained in Kinematic tree, a joint creates motion degrees of freedom between the body where it is defined and the body's parent. If multiple joints are defined in the same body, the corresponding spatial transformations (of the body frame relative to the parent frame) are applied in order. If no joints are defined, the body is welded to its parent. Joints cannot be defined in the world body. At runtime the positions and orientations of all joints defined in the model are stored in the vector mjData.qpos, in the order in which the appear in the kinematic tree. The linear and angular velocities are stored in the vector mjData.qvel. These two vectors have different dimensionality when free or ball joints are used, because such joints represent rotations as unit quaternions."""

    tag = "joint"

    attributes = (
        "name",
        "class_",
        "type",
        "group",
        "pos",
        "axis",
        "springdamper",
        "solreflimit",
        "solimplimit",
        "solreffriction",
        "solimpfriction",
        "stiffness",
        "range",
        "limited",
        "actuatorfrcrange",
        "actuatorfrclimited",
        "actuatorgravcomp",
        "margin",
        "ref",
        "springref",
        "springyield",
        "armature",
        "damping",
        "frictionloss",
        "user",
    )

    _mjt_obj: ClassVar[mujoco.mjtObj | None] = mujoco.mjtObj.mjOBJ_JOINT

    name: JointName | None = Field(default=None, strict=True)
    """Name of the joint."""

    class_: str | None = None
    """Defaults class for setting unspecified attributes."""

    type: JointType = JointType.HINGE
    """Type of the joint. The keywords have the following meaning: The free type creates a free "joint" with three translational degrees of freedom followed by three rotational degrees of freedom. In other words it makes the body floating. The rotation is represented as a unit quaternion. This joint type is only allowed in bodies that are children of the world body. No other joints can be defined in the body if a free joint is defined. Unlike the remaining joint types, free joints do not have a position within the body frame. Instead the joint position is assumed to coincide with the center of the body frame. Thus at runtime the position and orientation data of the free joint correspond to the global position and orientation of the body frame. Free joints cannot have limits.

    The ball type creates a ball joint with three rotational degrees of freedom. The rotation is represented as a unit quaternion. The quaternion (1,0,0,0) corresponds to the initial configuration in which the model is defined. Any other quaternion is interpreted as a 3D rotation relative to this initial configuration. The rotation is around the point defined by the pos attribute. If a body has a ball joint, it cannot have other rotational joints (ball or hinge). Combining ball joints with slide joints in the same body is allowed.

    The slide type creates a sliding or prismatic joint with one translational degree of freedom. Such joints are defined by a position and a sliding direction. For simulation purposes only the direction is needed; the joint position is used for rendering purposes.

    The hinge type creates a hinge joint with one rotational degree of freedom. The rotation takes place around a specified axis through a specified position. This is the most common type of joint and is therefore the default. Most models contain only hinge and free joints."""

    group: int = 0
    """Integer group to which the joint belongs. This attribute can be used for custom tags. It is also used by the visualizer to enable and disable the rendering of entire groups of joints."""

    pos: Pos = Pos()
    """Position of the joint, specified in the frame of the body where the joint is defined. For free joints this attribute is ignored."""

    axis: Vec3 = np.array((0, 0, 1))
    """This attribute specifies the axis of rotation for hinge joints and the direction of translation for slide joints. It is ignored for free and ball joints. The vector specified here is automatically normalized to unit length as long as its length is greater than 10E-14; otherwise a compile error is generated."""

    springdamper: Vec2 = np.array((0, 0))
    """When both numbers are positive, the compiler will override any stiffness and damping values specified with the attributes below, and will instead set them automatically so that the resulting mass-spring-damper for this joint has the desired time constant (first value) and damping ratio (second value). This is done by taking into account the joint inertia in the model reference configuration. Note that the format is the same as the solref parameter of the constraint solver."""

    solreflimit: PartialVec2 = SOLREF_DEFAULT
    """Constraint solver parameters for simulating joint limits. See Solver parameters."""

    solimplimit: PartialVec5 = SOLIMP_DEFAULT
    """Constraint solver parameters for simulating joint limits. See Solver parameters."""

    solreffriction: PartialVec2 = SOLREF_DEFAULT
    """Constraint solver parameters for simulating dry friction. See Solver parameters."""

    solimpfriction: PartialVec5 = SOLIMP_DEFAULT
    """Constraint solver parameters for simulating dry friction. See Solver parameters."""

    stiffness: PartialVec3 = np.array((0, 0, 0))
    """Joint stiffness. If this value is positive, a spring will be created with equilibrium position given by springref below. The spring force  is computed along with the other passive forces."""

    range: Vec2 = np.array((0, 0))
    """The joint limits. Limits can be imposed on all joint types except for free joints. For hinge and ball joints, the range is specified in degrees or radians depending on the angle attribute of compiler. For ball joints, the limit is imposed on the angle of rotation (relative to the reference configuration) regardless of the axis of rotation. Only the second range parameter is used for ball joints; the first range parameter should be set to 0. See the Limit section in the Computation chapter for more information.
    Setting this attribute without specifying limited is an error if autolimits is "false" in compiler."""

    limited: JointLimited = JointLimited.AUTO
    """This attribute specifies if the joint has limits. It interacts with the range attribute. If this attribute is "false", joint limits are disabled. If this attribute is "true", joint limits are enabled. If this attribute is "auto", and autolimits is set in compiler, joint limits will be enabled if range is defined."""

    actuatorfrcrange: Vec2 = np.array((0, 0))
    """Range for clamping total actuator forces acting on this joint. See Force limits for details; to limit several commands of one physical actuator, prefer a single multi-input actuator such as pid with forcerange. It is available only for scalar joints (hinge and slider) and ignored for ball and free joints.

    The compiler expects the first value to be smaller than the second value. Setting this attribute without specifying actuatorfrclimited is an error if compiler-autolimits is "false"."""

    actuatorfrclimited: ActuatorForceLimited = ActuatorForceLimited.AUTO
    """This attribute specifies whether actuator forces acting on the joint should be clamped. See Force limits for details. It is available only for scalar joints (hinge and slider) and ignored for ball and free joints.

    This attribute interacts with the actuatorfrcrange attribute. If this attribute is "false", actuator force clamping is disabled. If it is "true", actuator force clamping is enabled. If this attribute is "auto", and autolimits is set in compiler, actuator force clamping will be enabled if actuatorfrcrange is defined."""

    actuatorgravcomp: bool = False
    """If this flag is enabled, gravity compensation applied to this joint is added to actuator forces (mjData.qfrc_actuator) rather than passive forces (mjData.qfrc_passive). Notionally, this means that gravity compensation is the result of a control system rather than natural buoyancy. In practice, enabling this flag is useful when joint-level actuator force clamping is used. In this case, the total actuation force applied on a joint, including gravity compensation, is guaranteed to not exceed the specified limits. See Force limits and actuatorfrcrange for more details on this type of force limit."""

    margin: float = 0
    """The distance threshold below which limits become active. Recall that the Constraint solver normally generates forces as soon as a constraint becomes active, even if the margin parameter makes that happen at a distance. This attribute together with solreflimit and solimplimit can be used to model a soft joint limit."""

    ref: float = 0
    """The reference position or angle of the joint. This attribute is only used for slide and hinge joints. It defines the joint value corresponding to the initial model configuration. Note that the initial configuration itself is unmodified, only the value of the joint at this configuration. The amount of spatial transformation that the joint applies at runtime equals the current joint value stored in mjData.qpos minus this reference value stored in mjModel.qpos0. The meaning of these vectors is discussed in the Kinematic tree section in the Overview chapter."""

    springref: float = 0
    """The joint position or angle in which the joint spring (if any) achieves equilibrium. Similar to the vector mjModel.qpos0 which stores all joint reference values specified with the ref attribute above, all spring reference values specified with this attribute are stored in the vector mjModel.qpos_spring. The model configuration corresponding to mjModel.qpos_spring is also used to compute the spring reference lengths of all tendons, stored in mjModel.tendon_lengthspring. This is because tendons can also have springs."""

    springyield: float = 0
    """Elastic yield threshold for the joint spring. Available on slide, hinge, and ball joints (not supported on free joints). For hinge and ball joints, the threshold is specified in degrees or radians depending on the angle attribute of compiler. When positive, the joint spring reference is allocated in the mutable state vector `mjData.plastic` at offset `mjModel.jnt_plasticadr[j]` (1 entry for slide/hinge, 4 quaternion entries for ball, initialized from `mjModel.qpos_spring`) and shifts permanently whenever the spring displacement exceeds springyield (ideal elasto-plasticity). When 0 (default), plasticity is disabled (`mjModel.jnt_plasticadr[j] == -1`) and the spring is purely elastic; setting `mjModel.jnt_springyield[j] = 0` at runtime on an already-plastic joint (`jnt_plasticadr[j] >= 0`) corresponds to zero yield threshold (full plastic slip)."""

    armature: float = 0
    """Additional inertia associated with movement of the joint that is not due to body mass. This added inertia is usually due to a rotor (a.k.a armature) spinning faster than the joint itself due to a geared transmission. In the illustration, we compare (left) a 2-dof system with an armature body (purple box), coupled with a gear ratio of 33 to the pendulum using a joint equality constraint, and (right) a simple 1-dof pendulum with an equivalent armature. Because the gear ratio appears twice, multiplying both forces and lengths, the effect is known as "reflected inertia" and the equivalent value is the inertia of the spinning body multiplied by the square of the gear ratio, in this case 9=329=32. The value applies to all degrees of freedom created by this joint.

    Besides increasing the realism of joints with geared transmission, positive armature significantly improves simulation stability, even for small values, and is a recommended possible fix when encountering stability issues."""

    damping: PartialVec3 = np.array((0, 0, 0))
    """Damping applied to all degrees of freedom created by this joint. Unlike friction loss which is computed by the constraint solver, damping is simply a force linear in velocity. It is included in the passive forces. Despite this simplicity, larger damping values can make numerical integrators unstable, which is why our Euler integrator handles damping implicitly. See Integration in the Computation chapter."""

    frictionloss: float = 0
    """Friction loss due to dry friction. This value is the same for all degrees of freedom created by this joint. Semantically friction loss does not make sense for free joints, but the compiler allows it. To enable friction loss, set this attribute to a positive value."""

    user: VecN | None = None
    """See User parameters."""

    _jnt_type_cache: int = PrivateAttr(default=-1)
    """Cached mjtJoint type of this joint, resolved against the compiled MuJoCo model."""

    def _jnt_type(self, state: MjState) -> int:
        """Returns the mjtJoint type of this joint."""
        cached: int = self._private()["_jnt_type_cache"]
        if cached == -1:
            cached = self._jnt_type_cache = int(
                state.model.jnt_type[self.get_id(state.model)]
            )
        return cached

    _dims_cache: tuple[int, int, int, int] | None = PrivateAttr(default=None)
    """Cached (qpos_adr, dof_adr, nq, nv), resolved against the compiled MuJoCo model."""

    def _dims(self, state: MjState) -> tuple[int, int, int, int]:
        """Returns (qpos_adr, dof_adr, nq, nv) for this joint, accounting for its type."""
        cached: tuple[int, int, int, int] | None = self._private()["_dims_cache"]
        if cached is not None:
            return cached

        jid = self.get_id(state.model)
        qpos_adr = int(state.model.jnt_qposadr[jid])
        dof_adr = int(state.model.jnt_dofadr[jid])

        match self._jnt_type(state):
            case mujoco.mjtJoint.mjJNT_FREE:
                nq, nv = 7, 6
            case mujoco.mjtJoint.mjJNT_BALL:
                nq, nv = 4, 3
            case mujoco.mjtJoint.mjJNT_HINGE | mujoco.mjtJoint.mjJNT_SLIDE:
                nq, nv = 1, 1
            case jnt_type:
                msg = f"Joint {self.name} type {jnt_type} is invalid"
                logger.exception(msg)
                raise NotImplementedError(msg)

        dims = (qpos_adr, dof_adr, nq, nv)
        self._dims_cache = dims
        return dims

    def qpos_address(self, state: MjState) -> int:
        """Where this joint starts in `qpos`, and in any vector laid out like it, such as a configuration."""
        return self._dims(state)[0]

    def dof_address(self, state: MjState) -> int:
        """Where this joint starts in `qvel`, and where its columns start in a Jacobian."""
        return self._dims(state)[1]

    _body_id_cache: int = PrivateAttr(default=-1)
    """Cached ID of the body this joint's DOFs belong to, resolved against the compiled MuJoCo model."""

    def _body_id(self, state: MjState) -> int:
        """Returns the ID of the body this joint's DOFs belong to."""
        cached: int = self._private()["_body_id_cache"]
        if cached == -1:
            cached = self._body_id_cache = int(
                state.model.jnt_bodyid[self.get_id(state.model)]
            )
        return cached

    def rt_qpos(self, state: MjState) -> VecN:
        """Position(s) of the joint during runtime (mjData.qpos slice for this joint)."""
        qpos_adr, _, nq, _ = self._dims(state)
        return state.data.qpos[qpos_adr : qpos_adr + nq]

    def rt_qvel(self, state: MjState) -> VecN:
        """Velocity/velocities of the joint during runtime (mjData.qvel slice for this joint)."""
        _, dof_adr, _, nv = self._dims(state)
        return state.data.qvel[dof_adr : dof_adr + nv]

    def rt_qfrc_actuator(self, state: MjState) -> VecN:
        """Force/torque applied to this joint by actuators during runtime."""
        _, dof_adr, _, nv = self._dims(state)
        return state.data.qfrc_actuator[dof_adr : dof_adr + nv]

    def rt_qfrc_constraint(self, state: MjState) -> VecN:
        """Force/torque applied to this joint by constraints (e.g. limits, contacts) during runtime."""
        _, dof_adr, _, nv = self._dims(state)
        return state.data.qfrc_constraint[dof_adr : dof_adr + nv]

    def rt_qfrc_passive(self, state: MjState) -> VecN:
        """Force/torque applied to this joint by passive elements (e.g. springs, dampers, gravity compensation) during runtime."""
        _, dof_adr, _, nv = self._dims(state)
        return state.data.qfrc_passive[dof_adr : dof_adr + nv]

    def rt_qfrc_smooth(self, state: MjState) -> VecN:
        """Sum of all smooth (non-constraint) generalized forces on this joint during runtime: passive + actuator + applied + bias (mjData.qfrc_smooth)."""
        _, dof_adr, _, nv = self._dims(state)
        return state.data.qfrc_smooth[dof_adr : dof_adr + nv]

    def rt_xaxis(self, state: MjState) -> Vec3:
        """World-frame direction of the joint's axis of rotation/translation during runtime (mjData.xaxis). Undefined for ball and free joints, which have no single fixed axis."""
        return state.data.xaxis[self.get_id(state.model)]

    def rt_cfrc_int(self, state: MjState) -> Vec6:
        """Reaction force/torque this joint transmits from the parent to its child body, in all 6 spatial directions (3 torque + 3 force, world frame, about the body's center of mass; mjData.cfrc_int).

        Unlike `rt_qfrc_constraint` (which is only nonzero when this joint's own DOFs are pressed against an active limit or equality constraint), this captures the joint's *complete* reaction, including ordinary side loads in directions the joint's DOFs don't even allow (e.g. a body's weight pressing on a hinge pin), since those directions are eliminated by the reduced-coordinate formulation rather than enforced by the constraint solver.

        MuJoCo only populates this via `mj_rnePostConstraint`, which `mj_forward`/`mj_step` don't call unless the model has a `force`, `torque`, `accelerometer`, `framelinacc`, or `frameangacc` sensor. This method calls `state.ensure_rne_post_constraint()` itself before reading, so it's always fresh; repeated calls within the same step (across joints, or via `rt_bearing_load`) only pay for the underlying `mj_rnePostConstraint` once, since `RuntimeManager.step()` invalidates the freshness flag for you each step.

        Returns:
            The torque and force.

        """
        state.ensure_rne_post_constraint()
        return state.data.cfrc_int[self._body_id(state)]

    def rt_bearing_load(self, state: MjState) -> float:
        """Magnitude of the joint's reaction force that represents a genuine structural "squeeze" on the joint, as opposed to whatever is driving its own DOF. Suitable as a normal force for bearing/pin friction that responds to ordinary side loads, not just constraint engagement (see `rt_cfrc_int`).

        - hinge: full reaction force magnitude. Rotation is free, so all 3 translational directions (both along and perpendicular to the hinge axis) are rigid, and therefore squeeze.
        - ball: full reaction force magnitude. Rotation is free in every direction; translation is rigid, so the entire force vector is squeeze.
        - slide: only the reaction force component perpendicular to the slide axis. The component along the axis is what's driving translation (akin to `rt_qfrc_smooth`), not a squeeze load.

        Returns:
            The magnitude.

        """
        force = self.rt_cfrc_int(state)[3:6]

        if self._jnt_type(state) == mujoco.mjtJoint.mjJNT_SLIDE:
            axis = self.rt_xaxis(state)
            force = force - np.dot(force, axis) * axis

        return norm(force)

    def request(
        self,
        signal_manager: SignalManager | None = None,
        channels: list[
            Literal["qpos", "qvel", "qfrc_actuator", "qfrc_constraint", "qfrc_passive"]
        ]
        | dict[
            Literal["qpos", "qvel", "qfrc_actuator", "qfrc_constraint", "qfrc_passive"],
            MetadataLike | None,
        ] = ["qpos", "qvel"],
    ) -> None:
        """Registers specific channels for logging.

        | Channel           | Description                                                                                  | Hinge / Slide | Ball | Free        |
        |:------------------|:---------------------------------------------------------------------------------------------|:--------------|:-----|:------------|
        | `qpos`            | the joint's position                                                                         | scalar        | quat | xyzm + quat |
        | `qvel`            | the joint's velocity                                                                         | scalar        | xyzm | xyzm + xyzm |
        | `qfrc_actuator`   | force/torque applied by actuators                                                            | scalar        | xyzm | xyzm + xyzm |
        | `qfrc_constraint` | force/torque applied by constraints,<br> e.g. joint limits or contacts                       | scalar        | xyzm | xyzm + xyzm |
        | `qfrc_passive`    | force/torque applied by passive elements,<br> e.g. springs, dampers, or gravity compensation | scalar        | xyzm | xyzm + xyzm |

        * A `scalar` is posted as a single value with `attr=channel` under `subgroups=(joint_name,)`.
        * An `xyzm` is a cartesian vector, posted as 4 values (`x`, `y`, `z`, and its magnitude `m`) under `subgroups=(joint_name, channel)`.
        * A `quat` is an orientation quaternion, posted as 4 values (`w`, `x`, `y`, `z`) under `subgroups=(joint_name, channel)`.
        * For free joints, `qpos` is split into an `xyzm` posted under `pos_qpos` and a `quat` posted under `quat_qpos`; the remaining channels are split into an `xyzm` posted under `lin_<channel>` (linear) and another `xyzm` posted under `ang_<channel>` (angular).

        Each signal is tagged with built-in `dimension`/`unit` metadata based on the joint's type (e.g. a hinge's `qpos` is tagged as an angle in radians; a slide's as a length). `qfrc_*` is tagged as force for slide joints and torque for hinge/ball/free.

        Args:
            signal_manager: The signal manager to register the sampler with. If omitted, the `SignalManager` of the active `RuntimeManager` `with` block is used. If that `RuntimeManager` has no `SignalManager` configured, this is a no-op.
            channels: The joint data channels to log. Pass a list to select channels, or a dict mapping channel name to metadata overrides (or `None`) to select channels and attach per-channel metadata in one step.

        Raises:
            ValueError: If the joint has no name.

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
        # filled on the first sample, since the joint's type is not known until then
        descriptions: dict[str, str] = {}
        vector_columns: dict[str, tuple[Column, ...]] = {}
        scalar_columns: dict[str, Column] = {}

        def joint_columns(
            channel: str,
            builtin: ColumnMetadata | None,
            attrs: Iterable[str],
            us: UnitSystem | None,
        ) -> tuple[Column, ...]:
            # built on a channel's first sample (its metadata depends on the unit
            # system and joint type), then reused: this runs every timestep
            cols = vector_columns.get(channel)
            if cols is None:
                meta = merge_signal_metadata(
                    builtin,
                    channel,
                    _meta,
                    unit_system=us,
                    description=descriptions.get(channel, ""),
                )
                cols = vector_columns[channel] = fan_out(
                    SignalCategory.JOINTS, (name, channel), attrs, meta
                )
            return cols

        def post_vec3(
            vec3: np.ndarray,
            channel: str,
            builtin: ColumnMetadata | None,
            *,
            us: UnitSystem | None = None,
        ) -> None:
            """Posts a cartesian 3-vector under x/y/z attrs, plus its magnitude under an m attr."""
            signal_manager.post_vector(
                vec3, joint_columns(channel, builtin, "xyzm", us)
            )

        def post_quat(
            quat: np.ndarray,
            channel: str,
            builtin: ColumnMetadata | None,
            *,
            us: UnitSystem | None = None,
        ) -> None:
            """Posts an orientation quaternion under w/x/y/z attrs."""
            signal_manager.post_many(quat, joint_columns(channel, builtin, "wxyz", us))

        def sample(state: MjState) -> None:
            jnt_type = self._jnt_type(state)
            u = state.us
            if not descriptions:
                descriptions.update(_channel_descriptions(name, jnt_type))

            for channel in channels:
                match channel:
                    case "qpos":
                        val = self.rt_qpos(state)
                    case "qvel":
                        val = self.rt_qvel(state)
                    case "qfrc_actuator":
                        val = self.rt_qfrc_actuator(state)
                    case "qfrc_constraint":
                        val = self.rt_qfrc_constraint(state)
                    case "qfrc_passive":
                        val = self.rt_qfrc_passive(state)
                    case _:
                        continue

                if len(val) == 1:
                    scalar_key = (
                        "pos"
                        if channel == "qpos"
                        else ("vel" if channel == "qvel" else "frc")
                    )
                    col = scalar_columns.get(channel)
                    if col is None:
                        col = scalar_columns[channel] = Column(
                            category=SignalCategory.JOINTS,
                            subgroups=(name,),
                            # scalar values are considered an attr of the parent
                            attr=channel,
                            metadata=merge_signal_metadata(
                                joint_type_metadata(jnt_type)[scalar_key]
                                | TransformType.SCALAR.metadata,
                                channel,
                                _meta,
                                unit_system=u,
                                description=descriptions.get(channel, ""),
                            ),
                        )
                    signal_manager.post(float(val[0]), col)
                elif channel == "qpos" and jnt_type == mujoco.mjtJoint.mjJNT_FREE:
                    post_vec3(
                        val[:3],
                        channel=f"pos_{channel}",
                        builtin=_FREE_POSITION_META,
                        us=u,
                    )
                    post_quat(
                        val[3:],
                        channel=f"quat_{channel}",
                        builtin=_QUATERNION_META,
                        us=u,
                    )
                elif channel == "qpos" and jnt_type == mujoco.mjtJoint.mjJNT_BALL:
                    post_quat(
                        val,
                        channel=channel,
                        builtin=_QUATERNION_META,
                        us=u,
                    )
                elif jnt_type == mujoco.mjtJoint.mjJNT_FREE:
                    kind = "qvel" if channel == "qvel" else "frc"
                    post_vec3(
                        val[:3],
                        channel=f"lin_{channel}",
                        builtin=_LINEAR_VECTOR_META[kind],
                        us=u,
                    )
                    post_vec3(
                        val[3:],
                        channel=f"ang_{channel}",
                        builtin=_ANGULAR_VECTOR_META[kind],
                        us=u,
                    )
                else:
                    # ball joint's qvel/qfrc_*: always rotational (3 DOF, no translation)
                    post_vec3(
                        val,
                        channel=channel,
                        builtin=_ANGULAR_VECTOR_META[
                            "qvel" if channel == "qvel" else "frc"
                        ],
                        us=u,
                    )

        signal_manager.register_sampler(sample)
