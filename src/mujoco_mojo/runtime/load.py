# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""Forces and torques applied to a model while it runs."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from functools import cache
from typing import TYPE_CHECKING, Any, ClassVar, Literal, Self, cast

import mujoco
import numpy as np
from pydantic import PrivateAttr, SerializeAsAny, model_validator

from mujoco_mojo.base import MojoBaseModel
from mujoco_mojo.mj_state import MjState
from mujoco_mojo.mjcf.mujoco_attr.actuator_attr.base import ActuatorBase
from mujoco_mojo.mjcf.mujoco_attr.body import Body
from mujoco_mojo.mjcf.mujoco_attr.body_attr.joint import Joint
from mujoco_mojo.mjcf.mujoco_attr.body_attr.site import AnySite
from mujoco_mojo.mojo_model import UserData
from mujoco_mojo.runtime.signal_manager import SignalManager
from mujoco_mojo.settings import MujocoMojoSettings, VisualizationSettings
from mujoco_mojo.stochas import NamedValue
from mujoco_mojo.typing import SignalCategory, Vec3, Vec4
from mujoco_mojo.utils.color import Color
from mujoco_mojo.utils.column import Column, fan_out
from mujoco_mojo.utils.log import get_logger
from mujoco_mojo.utils.utils import norm
from mujoco_mojo.utils.signal_metadata import (
    ColumnMetadata,
    MetadataLike,
    MetadataOverrides,
    Dimension,
    TransformType,
    dim,
    force_or_torque,
    merge_signal_metadata,
    torque_metadata,
)
from mujoco_mojo.visualization import ArrowConfig

if TYPE_CHECKING:
    from mujoco_mojo.runtime.runtime_manager import RuntimeManager

logger = get_logger(__name__)

_NO_VECTOR = np.zeros(4)
"""What an inactive load posts for a vector channel (`x`, `y`, `z`, and its magnitude)."""

__all__ = [
    "ActuatorControl",
    "ActuatorGroupControl",
    "BodyReactionForce",
    "GeneralLoad",
    "JointFriction",
    "JointLoad",
    "Load",
    "PointToPointForce",
    "ScalarForce",
    "ScalarTorque",
    "SiteLoad",
    "VectorForce",
    "VectorTorque",
]


@cache
def _friction_metadata(jnt_type: int) -> ColumnMetadata:
    """A joint friction load is always posted as a 3-vector; only its units depend on the joint type. Cached since the sampler runs every timestep."""
    return force_or_torque(jnt_type) | TransformType.VECTOR.metadata


def _distance_and_speed(
    action_site: AnySite, xtion_site: AnySite, state: MjState
) -> tuple[float, float]:
    """The distance between two sites and the speed at which `action_site` moves away from `xtion_site` along the line between them, which a spring's force depends on. The speed is zero while the sites are on top of each other."""
    dr = action_site.rt_displacements(xtion_site, state)
    dist = norm(dr)
    if dist <= 1e-9:
        return dist, 0.0
    relative = action_site.rt_lin_vel(state) - xtion_site.rt_lin_vel(state)
    return dist, float(np.dot(relative, dr / dist))


def _ideal_force_logic(
    dist: float,
    vel: float,
    stiffness: float | NamedValue[float],
    damping: float | NamedValue[float],
    rest_length: float,
) -> float:
    """Core restorative force calculation (F = -k*dx - c*v)."""
    k = stiffness.value if isinstance(stiffness, NamedValue) else stiffness
    c = damping.value if isinstance(damping, NamedValue) else damping

    # Standard restorative magnitude
    return -1.0 * (k * (dist - rest_length) + c * vel)


class Load(MojoBaseModel, ABC):
    """Abstract base for all load types. Subclass and implement `resolve_ids` and `apply_load`."""

    evaluated_per_stage: ClassVar[bool] = False
    """
    Whether an RK4 step evaluates this load at each of its four stages, with the position, velocity, and time of that stage, in place of once with the state the step starts from.

    A force that depends on the state is then integrated as accurately as the model's own forces. Held at the start of the step it is integrated only to first order, however accurate the integrator is. It has no effect with any other integrator, which evaluates the model once per step.

    A load that is evaluated per stage has its functions called up to four times in a step, so they must give the same answer for the same state and time and must not keep state between calls. Controls are sampled once per step and held, as a digital controller is, so they leave this `False`. Set it to `True` in a subclass that writes only into `qfrc_applied` or `xfrc_applied`.
    """

    name: str
    """Unique label used for telemetry column naming and duplicate-registration warnings."""

    active: bool = True
    """When False the load is suppressed."""

    def _private(self) -> dict[str, Any]:
        """The values of this load's private attributes by name. Reading one as an attribute goes through pydantic's slow `__getattr__`, about 20 times slower than this dict, which matters in what runs every timestep."""
        private = self.__pydantic_private__
        if private is None:
            raise TypeError(f"{type(self).__name__} has no private attributes")
        return private

    @abstractmethod
    def resolve_ids(self, state: MjState) -> None:
        """Cache any integer IDs from the compiled MuJoCo model."""

    @abstractmethod
    def apply_load(self, state: MjState) -> None:
        """Write the load contribution into the MuJoCo force buffers."""

    def get_visuals(self, state: MjState) -> list[ArrowConfig]:
        """Returns a list of arrow configurations for the renderer."""
        return []

    def register_to_rm(self, runtime_manager: RuntimeManager | None = None) -> Self:
        """Adds the load to a runtime manager, the current one by default."""
        from mujoco_mojo.runtime.runtime_manager import RuntimeManager

        (runtime_manager or RuntimeManager.current()).add_load(self)
        return self


class SiteLoad(Load):
    """Abstract base for Cartesian-space forcing functions applied at a named site. Subclass and implement `calculate()` to return (force_world, torque_world); the base class handles `mj_applyFT`, telemetry, and visualization."""

    evaluated_per_stage: ClassVar[bool] = True
    """Whether the load is worked out at every integrator stage."""

    action_site: AnySite
    """Site where the force is applied. Its parent body receives the generalized force."""

    rel_to_site: AnySite | None = None
    """Coordinate frame for force/torque components returned by `calculate()`. When None, components are in the world frame."""

    user_data: SerializeAsAny[UserData] | None = None
    """Optional strongly-typed payload accessible inside `calculate()`. Passed through unchanged each timestep."""

    force_length_scale: float | None = None
    """Length multiplier for this load's force arrow(s), on top of MuJoCo's native scaling. `None` falls back to `VisualizationSettings.force_length_scale`."""

    force_width_scale: float | None = None
    """Width multiplier for this load's force arrow(s), on top of MuJoCo's native scaling. `None` falls back to `VisualizationSettings.force_width_scale`."""

    torque_length_scale: float | None = None
    """Length multiplier for this load's torque arrow, on top of MuJoCo's native scaling. `None` falls back to `VisualizationSettings.torque_length_scale`."""

    torque_width_scale: float | None = None
    """Width multiplier for this load's torque arrow, on top of MuJoCo's native scaling. `None` falls back to `VisualizationSettings.torque_width_scale`."""

    _last_f: Vec4 = PrivateAttr(default_factory=lambda: np.zeros(4))
    """Previous timestep's force values. Used for request management."""

    _last_t: Vec4 = PrivateAttr(default_factory=lambda: np.zeros(4))
    """Previous timestep's torque values. Used for request management."""

    _vis: VisualizationSettings = PrivateAttr(default_factory=VisualizationSettings)
    """Visualization color settings, loaded from user settings on resolve."""

    def handle_inactive(self) -> None:
        """Clears the last applied force and torque."""
        # [3] is magnitude
        if not np.isclose(0, self._last_f[3] + self._last_t[3]):
            self._last_f = np.zeros(4)
            self._last_t = np.zeros(4)

    def resolve_ids(self, state: MjState) -> None:
        """Caches the integer IDs from the compiled MuJoCo model."""
        self._vis = MujocoMojoSettings().visualization
        self.action_site.get_id(state.model)

        if self.rel_to_site:
            self.rel_to_site.get_id(state.model)

    def _get_world_vectors(self, state: MjState, local: Vec3) -> Vec3:
        """Rotates local force/torque into world coordinates based on relative_to."""
        if self.rel_to_site is None:
            return local

        return self.rel_to_site.rt_xmat(state) @ local

    @abstractmethod
    def calculate(self, state: MjState) -> tuple[np.ndarray, np.ndarray]:
        """Calculate the force for the timestep.

        Args:
            state: The paired MuJoCo model and data instance.

        Returns:
            tuple[np.ndarray, np.ndarray]: The force and toque vector output.

        """

    def apply_load(self, state: MjState) -> None:
        """Applies the load at the action site."""
        self._apply_at_action_site(state)

    def _apply_at_action_site(
        self, state: MjState
    ) -> tuple[np.ndarray, np.ndarray] | None:
        """Evaluates `calculate()`, remembers the result for telemetry and visuals, and applies it at the action site.

        Returns:
            The force and torque in the world frame, so a subclass that applies a reaction does not read them back, or `None` when the load is inactive.

        """
        if not self.active:
            self.handle_inactive()
            return None

        f_world, t_world = self.calculate(state)
        private = self._private()
        last_f = private["_last_f"]
        last_f[:3] = f_world
        last_f[3] = norm(f_world)
        last_t = private["_last_t"]
        last_t[:3] = t_world
        last_t[3] = norm(t_world)

        site = self.action_site
        data = state.data
        mujoco.mj_applyFT(
            state.model,
            data,
            f_world,
            t_world,
            site.rt_pos(state),
            site.rt_parent_body(state),
            data.qfrc_applied,
        )
        return f_world, t_world

    def request(
        self,
        signal_manager: SignalManager | None = None,
        channels: list[Literal["force", "torque"]]
        | dict[Literal["force", "torque"], MetadataLike | None] = ["force", "torque"],
    ) -> None:
        """Registers specific channels for logging.

        | Channel  | Description                        | Type |
        |:---------|:-----------------------------------|:-----|
        | `force`  | applied force in the world frame   | xyzm |
        | `torque` | applied torque in the world frame  | xyzm |

        Each channel is posted under `subgroups=(load_name, channel)`.

        * An `xyzm` is a cartesian vector, posted as 4 values (`x`, `y`, `z`, and its magnitude `m`).

        Each signal is tagged with built-in `dimension` metadata for its channel (`force` as force, `torque` as torque).

        If `signal_manager` is omitted, the `SignalManager` of the active `RuntimeManager` `with` block is used. If that `RuntimeManager` has no `SignalManager` configured, this is a no-op.

        Args:
            signal_manager: The signal manager to register the sampler with.
            channels: The load data channels to log. Pass a list to select channels, or a dict mapping channel name to metadata overrides (or `None`) to select channels and attach per-channel metadata in one step.

        """
        from mujoco_mojo.runtime.signal_manager import resolve_signal_manager

        signal_manager = resolve_signal_manager(signal_manager)
        if signal_manager is None:
            return

        if isinstance(channels, dict):
            _meta = cast("MetadataOverrides", channels)
            channels = list(channels.keys())
        else:
            _meta = {}

        channel_metadata = {
            "force": dim(Dimension.FORCE) | TransformType.VECTOR.metadata,
            "torque": torque_metadata() | TransformType.VECTOR.metadata,
        }

        name = f"{self.name}"
        descriptions = {
            "force": f"Force applied by load {name} in the world frame",
            "torque": f"Torque applied by load {name} in the world frame",
        }
        columns: dict[str, tuple[Column, ...]] = {}

        def channel_columns(channel: str, state: MjState) -> tuple[Column, ...]:
            # built on a channel's first sample (its metadata depends on the unit
            # system), then reused: this runs every timestep
            cols = columns.get(channel)
            if cols is None:
                meta = merge_signal_metadata(
                    channel_metadata.get(channel),
                    channel,
                    _meta,
                    unit_system=state.us,
                    description=descriptions.get(channel, ""),
                )
                # x, y, z, and magnitude, nested under the load's name
                cols = columns[channel] = fan_out(
                    SignalCategory.LOADS, (name, channel), "xyzm", meta
                )
            return cols

        def sample(state: MjState) -> None:
            private = self._private()
            active = self.active
            for channel in channels:
                source = (
                    private["_last_f"] if channel == "force" else private["_last_t"]
                )
                signal_manager.post_many(
                    source if active else _NO_VECTOR, channel_columns(channel, state)
                )

        signal_manager.register_sampler(sample)

    def get_visuals(self, state: MjState) -> list[ArrowConfig]:
        """Returns a list of arrow configurations for the renderer."""
        if not self.active:
            return []

        visuals: list[ArrowConfig] = []
        action_pos = self.action_site.rt_pos(state)
        private = self._private()
        last_f, last_t, vis = private["_last_f"], private["_last_t"], private["_vis"]

        if last_f[3] > 1e-4 and vis.action_force:
            visuals.append(
                ArrowConfig(
                    pos=action_pos,
                    vec=last_f[:3],
                    color=Color.rgba_of(vis.action_force),
                    is_torque=False,
                    length_scale=self.force_length_scale
                    if self.force_length_scale is not None
                    else vis.force_length_scale,
                    width_scale=self.force_width_scale
                    if self.force_width_scale is not None
                    else vis.force_width_scale,
                )
            )

        if last_t[3] > 1e-4 and vis.torque:
            visuals.append(
                ArrowConfig(
                    pos=action_pos,
                    vec=last_t[:3],
                    color=Color.rgba_of(vis.torque),
                    is_torque=True,
                    length_scale=self.torque_length_scale
                    if self.torque_length_scale is not None
                    else vis.torque_length_scale,
                    width_scale=self.torque_width_scale
                    if self.torque_width_scale is not None
                    else vis.torque_width_scale,
                )
            )

        return visuals


class PointToPointForce(SiteLoad):
    """Scalar force along the line-of-sight between two sites, with an equal and opposite reaction on `xtion_site`. Use the class-method factories for standard spring formulations, or supply a custom `magnitude_func`."""

    xtion_site: AnySite
    """Site that receives the equal-and-opposite reaction force. Named `xtion` to avoid ambiguity with `rel_to_site`."""

    magnitude_func: Callable[[UserData | None, MjState], float]
    """Callable (user_data, state) -> signed force magnitude (N). Positive pushes sites apart."""

    _r0_mag: float = PrivateAttr(default=0.0)
    """Rest distance between the two sites, captured at `resolve_ids` time."""

    def resolve_ids(self, state: MjState) -> None:
        """Caches the integer IDs from the compiled MuJoCo model."""
        super().resolve_ids(state)
        self.xtion_site.get_id(state.model)
        self._r0_mag = self.action_site.rt_dm(self.xtion_site, state)
        on_resolve = getattr(self.magnitude_func, "on_resolve", None)
        if callable(on_resolve):
            on_resolve(self._r0_mag)

    @model_validator(mode="after")
    def _validate_frame(self) -> Self:
        if self.rel_to_site is not None:
            raise ValueError(
                f"PointToPointForce '{self.name}' cannot use 'rel_to_site'. It is natively defined by the line-of-sight between sites."
            )
        return self

    def apply_load(self, state: MjState) -> None:
        """Applies the force to both ends of the line between the sites."""
        applied = self._apply_at_action_site(state)
        if applied is None:
            return
        f_world, t_world = applied

        site = self.xtion_site
        data = state.data
        mujoco.mj_applyFT(
            state.model,
            data,
            -f_world,
            -t_world,
            site.rt_pos(state),
            site.rt_parent_body(state),
            data.qfrc_applied,
        )

    def get_visuals(self, state: MjState) -> list[ArrowConfig]:
        """Returns a list of arrow configurations for the renderer."""
        if not self.active:
            return []

        visuals = super().get_visuals(state)
        private = self._private()
        last_f, vis = private["_last_f"], private["_vis"]

        if last_f[3] > 1e-4 and vis.reaction_force:
            xtion_pos = self.xtion_site.rt_pos(state)
            visuals.append(
                ArrowConfig(
                    pos=xtion_pos,
                    vec=-last_f[:3],
                    color=Color.rgba_of(vis.reaction_force),
                    is_torque=False,
                    length_scale=self.force_length_scale
                    if self.force_length_scale is not None
                    else vis.force_length_scale,
                    width_scale=self.force_width_scale
                    if self.force_width_scale is not None
                    else vis.force_width_scale,
                )
            )

        return visuals

    def calculate(self, state: MjState) -> tuple[np.ndarray, np.ndarray]:
        """The force and torque along the line between the sites."""
        dr_world = self.action_site.rt_displacements(self.xtion_site, state)
        dist = norm(dr_world)
        unit_vec = dr_world / dist if dist > 1e-9 else np.zeros(3)

        f_mag = self.magnitude_func(self.user_data, state)

        return unit_vec * f_mag, np.zeros(3)

    @classmethod
    def ideal_spring(
        cls,
        name: str,
        action_site: AnySite,
        xtion_site: AnySite,
        stiffness: float | NamedValue[float] = 0.0,
        damping: float | NamedValue[float] = 0.0,
        rest_length: float = 0.0,
    ) -> Self:
        """Bidirectional spring-damper active in both tension and compression. `F = -k*(d - d0) - c*v`."""

        def logic(ud: UserData | None, state: MjState) -> float:
            dist, vel = _distance_and_speed(action_site, xtion_site, state)
            return _ideal_force_logic(dist, vel, stiffness, damping, rest_length)

        return cls(
            name=name,
            action_site=action_site,
            xtion_site=xtion_site,
            magnitude_func=logic,
        )

    @classmethod
    def stroke_compression_spring(
        cls,
        name: str,
        action_site: AnySite,
        xtion_site: AnySite,
        stiffness: float | NamedValue[float] = 0.0,
        damping: float | NamedValue[float] = 0.0,
        preload: float | NamedValue[float] = 0.0,
        max_stroke: float | NamedValue[float] = 0.1,
    ) -> Self:
        """Compression spring with a finite stroke; only active while the sites are compressed between rest and (rest + max_stroke). Useful for preloaded gas springs and mechanical end-stops."""

        class _Logic:
            """Force law of the spring, which keeps the rest length found when the load is resolved."""

            def __init__(self) -> None:
                self._r0: float = 0.0
                """Distance between the sites when the load was resolved."""

            def on_resolve(self, r0: float) -> None:
                self._r0 = r0

            def __call__(self, ud: UserData | None, state: MjState) -> float:
                dist, vel = _distance_and_speed(action_site, xtion_site, state)

                k = stiffness.value if isinstance(stiffness, NamedValue) else stiffness
                c = damping.value if isinstance(damping, NamedValue) else damping
                f_0 = preload.value if isinstance(preload, NamedValue) else preload
                d_f = (
                    max_stroke.value
                    if isinstance(max_stroke, NamedValue)
                    else max_stroke
                )

                delta_d = dist - self._r0
                if 0 <= delta_d <= d_f:
                    f_mag = f_0 - (k * delta_d) - (c * vel)
                    return max(0.0, f_mag)
                return 0.0

        logic = _Logic()

        return cls(
            name=name,
            action_site=action_site,
            xtion_site=xtion_site,
            magnitude_func=logic,
        )

    @classmethod
    def compression_spring(
        cls,
        name: str,
        action_site: AnySite,
        xtion_site: AnySite,
        stiffness: float | NamedValue[float] = 0.0,
        damping: float | NamedValue[float] = 0.0,
        rest_length: float = 0.0,
    ) -> Self:
        """Creates a spring-damper that only acts when compressed (dist < rest_length). Useful for bumpers, feet, push-off springs, or end-stops."""

        def logic(ud: UserData | None, state: MjState) -> float:
            dist, vel = _distance_and_speed(action_site, xtion_site, state)
            if dist < rest_length:
                return _ideal_force_logic(dist, vel, stiffness, damping, rest_length)
            return 0.0

        return cls(
            name=name,
            action_site=action_site,
            xtion_site=xtion_site,
            magnitude_func=logic,
        )

    @classmethod
    def tension_spring(
        cls,
        name: str,
        action_site: AnySite,
        xtion_site: AnySite,
        stiffness: float | NamedValue[float] = 0.0,
        damping: float | NamedValue[float] = 0.0,
        rest_length: float = 0.0,
    ) -> Self:
        """Creates a spring-damper that only acts when extended (dist > rest_length). Useful for cables, bungees, or tendons."""

        def logic(ud: UserData | None, state: MjState) -> float:
            dist, vel = _distance_and_speed(action_site, xtion_site, state)
            if dist > rest_length:
                return _ideal_force_logic(dist, vel, stiffness, damping, rest_length)
            return 0.0

        return cls(
            name=name,
            action_site=action_site,
            xtion_site=xtion_site,
            magnitude_func=logic,
        )


class BodyReactionForce(SiteLoad):
    """Load that also applies an equal and opposite reaction to a second body. If `xtion_body` is None, only the action site receives the force."""

    xtion_body: Body | None = None
    """Body that receives the reaction force. When None, no reaction is applied and the force acts on the world."""

    def resolve_ids(self, state: MjState) -> None:
        """Looks up the ids of the sites and bodies."""
        super().resolve_ids(state)
        if self.xtion_body:
            self.xtion_body.get_id(state.model)

    def apply_load(self, state: MjState) -> None:
        """Applies the load and its reaction on the other body."""
        applied = self._apply_at_action_site(state)
        if applied is None or self.xtion_body is None:
            return
        f_world, t_world = applied

        # Reaction applied at the action_site position but to the reaction body
        data = state.data
        mujoco.mj_applyFT(
            state.model,
            data,
            -f_world,
            -t_world,
            self.action_site.rt_pos(state),
            self.xtion_body.get_id(state.model),
            data.qfrc_applied,
        )

    def get_visuals(self, state: MjState) -> list[ArrowConfig]:
        """Returns a list of arrow configurations for the renderer, including the reaction force/torque this class (unlike plain `SiteLoad`) applies to `xtion_body`."""
        if not self.active:
            return []

        visuals = super().get_visuals(state)

        if self.xtion_body is None:
            return visuals

        # same position as apply_load's reaction point above - the reaction
        # force/torque acts here but on xtion_body, not on the world at
        # action_site the way the action force/torque above does
        action_pos = self.action_site.rt_pos(state)
        private = self._private()
        last_f, last_t, vis = private["_last_f"], private["_last_t"], private["_vis"]

        if last_f[3] > 1e-4 and vis.reaction_force:
            visuals.append(
                ArrowConfig(
                    pos=action_pos,
                    vec=-last_f[:3],
                    color=Color.rgba_of(vis.reaction_force),
                    is_torque=False,
                    length_scale=self.force_length_scale
                    if self.force_length_scale is not None
                    else vis.force_length_scale,
                    width_scale=self.force_width_scale
                    if self.force_width_scale is not None
                    else vis.force_width_scale,
                )
            )

        if last_t[3] > 1e-4 and vis.reaction_torque:
            visuals.append(
                ArrowConfig(
                    pos=action_pos,
                    vec=-last_t[:3],
                    color=Color.rgba_of(vis.reaction_torque),
                    is_torque=True,
                    length_scale=self.torque_length_scale
                    if self.torque_length_scale is not None
                    else vis.torque_length_scale,
                    width_scale=self.torque_width_scale
                    if self.torque_width_scale is not None
                    else vis.torque_width_scale,
                )
            )

        return visuals


class ScalarForce(BodyReactionForce):
    """Force along the local X-axis of `action_site`, scaled by `scalar_func` each timestep."""

    scalar_func: Callable[[UserData | None, MjState], float] = lambda ud, s: 0.0
    """Callable (user_data, state) -> signed force magnitude (N). Positive is along the site's +X axis."""

    def calculate(self, state: MjState) -> tuple[np.ndarray, np.ndarray]:
        """A force along the action site's x axis."""
        unit_vec = self.action_site.rt_xmat(state)[:, 0]
        mag = self.scalar_func(self.user_data, state)
        return unit_vec * mag, np.zeros(3)


class ScalarTorque(BodyReactionForce):
    """Torque about the local X-axis of `action_site`, scaled by `scalar_func` each timestep."""

    scalar_func: Callable[[UserData | None, MjState], float] = lambda ud, s: 0.0
    """Callable (user_data, state) -> signed torque magnitude. Positive follows the right-hand rule about the site's +X axis."""

    def calculate(self, state: MjState) -> tuple[np.ndarray, np.ndarray]:
        """A torque about the action site's x axis."""
        unit_vec = self.action_site.rt_xmat(state)[:, 0]
        mag = self.scalar_func(self.user_data, state)
        return np.zeros(3), unit_vec * mag


class VectorForce(BodyReactionForce):
    """3-axis force with independent per-axis callables. Components are expressed in `rel_to_site` frame, or world frame if None."""

    fx: Callable[[UserData | None, MjState], float] = lambda ud, s: 0.0
    """Callable (user_data, state) -> X-axis force component (N)."""

    fy: Callable[[UserData | None, MjState], float] = lambda ud, s: 0.0
    """Callable (user_data, state) -> Y-axis force component (N)."""

    fz: Callable[[UserData | None, MjState], float] = lambda ud, s: 0.0
    """Callable (user_data, state) -> Z-axis force component (N)."""

    def calculate(self, state: MjState) -> tuple[np.ndarray, np.ndarray]:
        """The force from its three component functions."""
        ud = self.user_data
        f_raw = np.array(
            [
                self.fx(ud, state),
                self.fy(ud, state),
                self.fz(ud, state),
            ]
        )
        return self._get_world_vectors(state, f_raw), np.zeros(3)


class VectorTorque(BodyReactionForce):
    """3-axis torque with independent per-axis callables. Components are expressed in `rel_to_site` frame, or world frame if None."""

    tx: Callable[[UserData | None, MjState], float] = lambda ud, s: 0.0
    """Callable (user_data, state) -> X-axis torque component."""

    ty: Callable[[UserData | None, MjState], float] = lambda ud, s: 0.0
    """Callable (user_data, state) -> Y-axis torque component."""

    tz: Callable[[UserData | None, MjState], float] = lambda ud, s: 0.0
    """Callable (user_data, state) -> Z-axis torque component."""

    def calculate(self, state: MjState) -> tuple[np.ndarray, np.ndarray]:
        """The torque from its three component functions."""
        ud = self.user_data
        t_raw = np.array(
            [
                self.tx(ud, state),
                self.ty(ud, state),
                self.tz(ud, state),
            ]
        )
        return np.zeros(3), self._get_world_vectors(state, t_raw)


class GeneralLoad(VectorForce, VectorTorque):
    """Full 6-DOF force and torque with independent callables for each component. Combines `VectorForce` and `VectorTorque` into a single load."""

    def calculate(self, state: MjState) -> tuple[np.ndarray, np.ndarray]:
        """The force and torque from their component functions."""
        ud = self.user_data
        f_raw = np.array(
            [
                self.fx(ud, state),
                self.fy(ud, state),
                self.fz(ud, state),
            ]
        )
        t_raw = np.array(
            [
                self.tx(ud, state),
                self.ty(ud, state),
                self.tz(ud, state),
            ]
        )
        return self._get_world_vectors(state, f_raw), self._get_world_vectors(
            state, t_raw
        )


class JointLoad(Load):
    """Abstract base for loads applied directly in generalized-coordinate (joint) space via `qfrc_applied`. Subclass and implement `apply_load()`."""

    evaluated_per_stage: ClassVar[bool] = True
    """Whether the load is worked out at every integrator stage."""

    joint: Joint
    """The MJCF joint this load acts on."""

    _jid: int = PrivateAttr(default=-1)
    """Cached joint ID, resolved against the compiled MuJoCo model."""

    _dof_adr: int = PrivateAttr(default=-1)
    """Index of the joint's first DOF in `qvel` and `qfrc_applied`."""

    _nv: int = PrivateAttr(default=1)
    """Number of DOFs of the joint: 1 for a hinge or slide, 3 for a ball."""

    _body_id: int = PrivateAttr(default=-1)
    """ID of the body the joint moves."""

    _axis: np.ndarray = PrivateAttr(default_factory=lambda: np.zeros(3))
    """The joint's axis in its body's frame, which a ball joint does not have."""

    def resolve_ids(self, state: MjState) -> None:
        """Caches the joint ID, DOF address, and DOF count from the compiled MuJoCo model."""
        self._jid = self.joint.get_id(state.model)
        jnt_type = state.model.jnt_type[self._jid]
        match jnt_type:
            case mujoco.mjtJoint.mjJNT_HINGE | mujoco.mjtJoint.mjJNT_SLIDE:
                self._nv = 1
            case mujoco.mjtJoint.mjJNT_BALL:
                self._nv = 3
            case _:
                msg = f"JointLoad '{self.name}': joint '{self.joint.name}' must be hinge, slide, or ball (got type {jnt_type})"
                logger.error(msg)
                raise ValueError(msg)
        self._dof_adr = int(state.model.jnt_dofadr[self._jid])
        self._body_id = int(state.model.jnt_bodyid[self._jid])
        self._axis = np.array(state.model.jnt_axis[self._jid])
        logger.debug(
            f"resolved joint '{self.joint.name}' to dof_adr={self._dof_adr} nv={self._nv}",
        )

    @abstractmethod
    def apply_load(self, state: MjState) -> None:
        """Writes the load contribution into `state.data.qfrc_applied`."""


class JointFriction(JointLoad):
    """Joint friction with a pluggable formulation; use the class-method factories to construct.

    Works for hinge, slide, and ball joints. The `friction_func` receives the full generalized velocity vector for the joint's DOFs and returns a generalized force vector of the same length. All built-in formulations use the velocity magnitude as the scalar speed and apply the resulting force magnitude along `-vel/|vel|`, so they generalize naturally to multi-DOF joints. Use a `NamedValue` inside the closure to make parameters mutable at runtime.
    """

    friction_func: Callable[[np.ndarray, MjState], np.ndarray]
    """(vel, state) -> friction force/torque vector in generalized coordinates. Constructed by the named class-method factories."""

    _last_frc: np.ndarray = PrivateAttr(default_factory=lambda: np.zeros(3))
    """Last applied friction in generalized coordinates, in the first `nv` entries. The world-frame force that telemetry logs is worked out from it only when it is sampled."""

    def _world_force(self, state: MjState) -> np.ndarray:
        """The last applied friction as a world-frame 3-vector. For ball joints the generalized forces are already world-frame torques. For hinge/slide, the scalar is projected onto the joint axis rotated into world frame."""
        private = self._private()
        frc = private["_last_frc"]
        if private["_nv"] == 3:
            return frc.copy()
        body_xmat = state.data.xmat[private["_body_id"]].reshape(3, 3)
        return float(frc[0]) * (body_xmat @ private["_axis"])

    def apply_load(self, state: MjState) -> None:
        """Evaluates `friction_func` at the current joint velocity vector and accumulates the result into `qfrc_applied`."""
        private = self._private()
        last = private["_last_frc"]
        dof_adr = private["_dof_adr"]
        if not self.active or dof_adr < 0:
            last[:] = 0.0
            return

        end = dof_adr + private["_nv"]
        data = state.data
        vel = np.array(data.qvel[dof_adr:end])
        frc = self.friction_func(vel, state)
        data.qfrc_applied[dof_adr:end] += frc
        last[: end - dof_adr] = frc

    def request(
        self,
        signal_manager: SignalManager | None = None,
        metadata: MetadataOverrides | None = None,
    ) -> None:
        """Registers specific channels for logging.

        | Channel    | Description                                       | Type |
        |:-----------|:--------------------------------------------------|:-----|
        | `friction` | applied friction force/torque in the world frame  | xyzm |

        Each channel is posted under `subgroups=(load_name, channel)`.

        * An `xyzm` is a cartesian vector, posted as 4 values (`x`, `y`, `z`, and its magnitude `m`).

        `friction` is tagged with built-in `dimension` metadata resolved from the joint's type (force for slide, torque for hinge/ball).

        Args:
            signal_manager (SignalManager): Manager to register the sampler with. If omitted, the `SignalManager` of the active `RuntimeManager` `with` block is used. If that `RuntimeManager` has no `SignalManager` configured, this is a no-op.
            metadata: Metadata overriding or extending the built-in default for the `friction` channel.

        Raises:
            ValueError: If the joint has no name.

        """
        from mujoco_mojo.runtime.signal_manager import resolve_signal_manager

        signal_manager = resolve_signal_manager(signal_manager)
        if signal_manager is None:
            return

        if self.joint.name is None:
            msg = f"Cannot request telemetry for JointFriction '{self.name}': joint has no name."
            logger.error(msg)
            raise ValueError(msg)

        columns: list[tuple[Column, ...]] = []

        def sample(state: MjState) -> None:
            if not columns:
                # built on the first sample (the units depend on the joint type and the
                # unit system), then reused: this runs every timestep
                jnt_id = self.joint.get_id(state.model)
                jnt_type = int(state.model.jnt_type[jnt_id])
                meta = merge_signal_metadata(
                    _friction_metadata(jnt_type),
                    "friction",
                    metadata,
                    unit_system=state.us,
                    description=f"Friction applied to joint {self.joint.name} by load {self.name}, in the world frame",
                )
                columns.append(
                    fan_out(SignalCategory.LOADS, (self.name, "friction"), "xyzm", meta)
                )

            if self.active:
                frc = self._world_force(state)
                values = (*frc, norm(frc))
            else:
                values = _NO_VECTOR
            signal_manager.post_many(values, columns[0])

        signal_manager.register_sampler(sample)

    @classmethod
    def coulomb_simple(
        cls,
        name: str,
        joint: Joint,
        magnitude: float | NamedValue[float],
    ) -> Self:
        """Constant-magnitude Coulomb (dry) friction opposing motion. Zero force at standstill. Good for brake pads, dry contacts, and cable friction.

        "Simple" because the magnitude is a fixed number you choose, not derived from any actual load on the joint. See `karnopp` for friction that responds to the joint's real bearing/pin reaction load.

        Args:
            name (str): Load name used for telemetry column labeling.
            joint (Joint): The MJCF joint to act on (slide, hinge, or ball).
            magnitude (float | NamedValue[float]): Friction force or torque magnitude. Accepts `NamedValue[float]` for runtime mutation.

        Returns:
            The load.

        """

        def func(vel: np.ndarray, state: MjState) -> np.ndarray:
            speed = norm(vel)
            return (
                -float(magnitude) * vel / speed if speed > 1e-9 else np.zeros_like(vel)
            )

        return cls(name=name, joint=joint, friction_func=func)

    @classmethod
    def viscous_simple(
        cls,
        name: str,
        joint: Joint,
        damping: float | NamedValue[float],
    ) -> Self:
        """Velocity-proportional viscous damping. Force is continuous through zero with no discontinuity at standstill. Good for grease-lubricated joints and fluid drag.

        Args:
            name (str): Load name used for telemetry column labeling.
            joint (Joint): The MJCF joint to act on (slide, hinge, or ball).
            damping (float | NamedValue[float]): Damping coefficient (force per velocity, or torque per angular velocity). Accepts `NamedValue[float]` for runtime mutation.

        Returns:
            The load.

        """

        def func(vel: np.ndarray, state: MjState) -> np.ndarray:
            return -float(damping) * vel

        return cls(name=name, joint=joint, friction_func=func)

    @classmethod
    def coulomb_viscous_simple(
        cls,
        name: str,
        joint: Joint,
        coulomb: float | NamedValue[float],
        viscous: float | NamedValue[float],
    ) -> Self:
        """Coulomb and viscous friction combined, both at fixed magnitudes you choose. Constant sliding friction plus a velocity-proportional drag term.

        "Simple" because neither term is derived from any actual load on the joint. See `karnopp` for friction that responds to the joint's real bearing/pin reaction load.

        Args:
            name (str): Load name used for telemetry column labeling.
            joint (Joint): The MJCF joint to act on (slide, hinge, or ball).
            coulomb (float | NamedValue[float]): Coulomb friction force or torque magnitude. Accepts `NamedValue[float]` for runtime mutation.
            viscous (float | NamedValue[float]): Viscous damping coefficient (force per velocity, or torque per angular velocity). Accepts `NamedValue[float]` for runtime mutation.

        Returns:
            The load.

        """

        def func(vel: np.ndarray, state: MjState) -> np.ndarray:
            speed = norm(vel)
            coulomb_term = (
                -float(coulomb) * vel / speed if speed > 1e-9 else np.zeros_like(vel)
            )
            return coulomb_term - float(viscous) * vel

        return cls(name=name, joint=joint, friction_func=func)

    @classmethod
    def stribeck_simple(
        cls,
        name: str,
        joint: Joint,
        coulomb: float | NamedValue[float],
        static: float | NamedValue[float],
        stribeck_velocity: float | NamedValue[float],
        viscous: float | NamedValue[float] = 0.0,
    ) -> Self:
        """Full Stribeck friction model, at fixed magnitudes you choose. Friction peaks at standstill, drops to the kinetic level as motion begins, then rises with speed. Best for brake and clutch models where stick-slip matters.

        F = -(coulomb + (static - coulomb) * exp(-|v| / stribeck_velocity) + viscous * |v|) * v / |v|

        Args:
            name (str): Load name used for telemetry column labeling.
            joint (Joint): The MJCF joint to act on (slide, hinge, or ball).
            coulomb (float | NamedValue[float]): Kinetic friction force or torque magnitude. Accepts `NamedValue[float]`.
            static (float | NamedValue[float]): Peak static friction force or torque at zero velocity. Must be >= `coulomb`. Accepts `NamedValue[float]`.
            stribeck_velocity (float | NamedValue[float]): Characteristic velocity at which friction transitions from static to kinetic. Smaller values give a sharper transition. Accepts `NamedValue[float]`.
            viscous (float | NamedValue[float], optional): Velocity-proportional damping (force per velocity, or torque per angular velocity). Defaults to 0. Accepts `NamedValue[float]`.

        Returns:
            The load.

        """

        def func(vel: np.ndarray, state: MjState) -> np.ndarray:
            speed = norm(vel)
            if speed < 1e-9:
                return np.zeros_like(vel)
            fc, fs = float(coulomb), float(static)
            vs, fv = float(stribeck_velocity), float(viscous)
            mag = fc + (fs - fc) * np.exp(-speed / max(vs, 1e-9)) + fv * speed
            return -mag * vel / speed

        return cls(name=name, joint=joint, friction_func=func)

    @classmethod
    def karnopp(
        cls,
        name: str,
        joint: Joint,
        mu_kinetic: float | NamedValue[float],
        mu_static: float | NamedValue[float],
        velocity_threshold: float | NamedValue[float],
        viscous: float | NamedValue[float] = 0.0,
    ) -> Self:
        """Karnopp friction whose normal force is the joint's actual bearing/pin reaction load (`Joint.rt_bearing_load`), not a fixed magnitude.

        Responds to ordinary side loads (e.g. a body's weight pressing on a hinge pin, or a side load on a slider) not just a number you pick. Properly distinguishes "stuck" from "sliding" instead of picking a coefficient based on speed alone:

        - Sliding (`|v| >= velocity_threshold`): ordinary kinetic Coulomb friction, `F = -mu_kinetic * bearing_load * v/|v|`, plus an optional `viscous` term.
        - Stuck (`|v| < velocity_threshold`): rather than picking a direction from a near-zero (and possibly noisy) velocity, friction is set to exactly cancel whatever other smooth force is currently acting on the joint (`qfrc_smooth`: passive + actuator + applied + bias), clamped to the static limit `mu_static * bearing_load`. If the driving force exceeds that limit the joint breaks away and friction saturates at the limit, opposing the driving force.

        This avoids the chattering a pure velocity-direction switch can produce right at standstill, since the held force no longer depends on the sign of a near-zero, noisy velocity.

        The bearing load comes from `Joint.rt_cfrc_int`, which refreshes itself on demand via `state.ensure_rne_post_constraint()`, so no extra wiring is needed regardless of how the simulation is driven. Note that `qfrc_smooth` reflects the previous step's solve, since this step's values are not yet known when loads are applied; this mirrors the existing one-step lag already inherent in using `vel` to set this step's force.

        Args:
            name (str): Load name used for telemetry column labeling.
            joint (Joint): The MJCF joint to act on (slide, hinge, or ball).
            mu_kinetic (float | NamedValue[float]): Friction coefficient applied to the bearing load while sliding. Accepts `NamedValue[float]`.
            mu_static (float | NamedValue[float]): Friction coefficient applied to the bearing load that the joint can hold against before breaking away. Accepts `NamedValue[float]`.
            velocity_threshold (float | NamedValue[float]): Speed below which the joint is considered stuck rather than sliding. Accepts `NamedValue[float]`.
            viscous (float | NamedValue[float], optional): Velocity-proportional damping added on top of the kinetic term while sliding. Defaults to 0. Accepts `NamedValue[float]`.

        Returns:
            The load.

        """

        def func(vel: np.ndarray, state: MjState) -> np.ndarray:
            speed = norm(vel)
            normal = joint.rt_bearing_load(state)

            if speed < float(velocity_threshold):
                driving = np.array(joint.rt_qfrc_smooth(state))
                drive_mag = norm(driving)
                if drive_mag < 1e-9:
                    return np.zeros_like(vel)
                max_static = float(mu_static) * normal
                return -min(drive_mag, max_static) * driving / drive_mag

            if speed < 1e-9:
                return np.zeros_like(vel)
            coulomb_term = -float(mu_kinetic) * normal * vel / speed
            return coulomb_term - float(viscous) * vel

        return cls(name=name, joint=joint, friction_func=func)


def _control_column(
    load_name: str, actuator: ActuatorBase, metadata: MetadataOverrides | None
) -> Column:
    """The column an actuator's applied control is logged in, `Loads/<load_name>:ctrl`."""
    return Column(
        category=SignalCategory.LOADS,
        subgroups=(load_name,),
        attr="ctrl",
        metadata=merge_signal_metadata(
            TransformType.SCALAR.metadata,
            "ctrl",
            metadata,
            description=f"Control value applied to actuator {actuator.name} by load {load_name}",
        ),
    )


class ActuatorControl(Load):
    """Drives an actuator's control input each timestep, writing into `mjData.ctrl`. Use `control_func` for an arbitrary control law, or the `constant` factory for a simple, runtime-mutable set point. The control is sampled once per step and held through it, as a digital controller's is, also under RK4."""

    actuator: SerializeAsAny[ActuatorBase]
    """The MJCF actuator this load drives."""

    control_func: Callable[[UserData | None, MjState], float] = lambda ud, s: 0.0
    """Callable (user_data, state) -> control value written into `mjData.ctrl` for this actuator."""

    user_data: SerializeAsAny[UserData] | None = None
    """Optional strongly-typed payload accessible inside `control_func`. Passed through unchanged each timestep."""

    _aid: int = PrivateAttr(default=-1)
    """Cached actuator ID, resolved against the compiled MuJoCo model."""

    _last_ctrl: float = PrivateAttr(default=0.0)
    """Previous timestep's applied control value. Used for telemetry."""

    def resolve_ids(self, state: MjState) -> None:
        """Caches the actuator ID from the compiled MuJoCo model."""
        self._aid = self.actuator.get_id(state.model)

    def apply_load(self, state: MjState) -> None:
        """Evaluates `control_func` and writes the result into `mjData.ctrl[self._aid]`."""
        if not self.active:
            self._last_ctrl = 0.0
            return

        # a private attribute is slow to read, so the value is kept in a local
        ctrl = float(self.control_func(self.user_data, state))
        self._last_ctrl = ctrl
        state.data.ctrl[self._aid] = ctrl

    def request(
        self,
        signal_manager: SignalManager | None = None,
        metadata: MetadataOverrides | None = None,
    ) -> None:
        """Registers the applied control value for logging under `Loads/<name>:ctrl`.

        `ctrl`'s units depend on the driven actuator's transmission and `gear`/`dyntype` (the same ambiguity as `ActuatorBase.request()`'s `ctrl` channel), so no built-in metadata default is applied. Supply `metadata={"ctrl": {...}}` yourself if you know it.

        Args:
            signal_manager (SignalManager): Manager to register the sampler with. If omitted, the `SignalManager` of the active `RuntimeManager` `with` block is used. If that `RuntimeManager` has no `SignalManager` configured, this is a no-op.
            metadata: Metadata for the `ctrl` channel.

        """
        from mujoco_mojo.runtime.signal_manager import resolve_signal_manager

        signal_manager = resolve_signal_manager(signal_manager)
        if signal_manager is None:
            return

        column = _control_column(self.name, self.actuator, metadata)

        def sample(state: MjState) -> None:
            signal_manager.post(self._last_ctrl if self.active else 0.0, column)

        signal_manager.register_sampler(sample)

    @classmethod
    def constant(
        cls,
        name: str,
        actuator: ActuatorBase,
        value: float | NamedValue[float],
    ) -> Self:
        """Drives the actuator with a fixed set point.

        Args:
            name (str): Load name used for telemetry column labeling.
            actuator (ActuatorBase): The MJCF actuator to drive.
            value (float | NamedValue[float]): Control value written to `mjData.ctrl` every timestep. Accepts `NamedValue[float]` for runtime mutation.

        Returns:
            The load.

        """

        def func(ud: UserData | None, state: MjState) -> float:
            return value.value if isinstance(value, NamedValue) else value

        return cls(name=name, actuator=actuator, control_func=func)


class ActuatorGroupControl(Load):
    """Drives several actuators' control inputs from one call each timestep, writing into `mjData.ctrl`.

    One `control_func` returns a value for every actuator, so work they share (a plan, a decision) is done once and the runtime makes one call where several `ActuatorControl`s would make one each. Each actuator still has a signal of its own: `Loads/<key>:ctrl`, where `<key>` is its key in `actuators`, exactly as if it had its own `ActuatorControl` of that name. `active` switches the whole group. The controls are sampled once per step and held through it, also under RK4.
    """

    actuators: dict[str, SerializeAsAny[ActuatorBase]]
    """The MJCF actuators this load drives, each under the name its control is logged by, in the order `control_func` returns their values."""

    control_func: Callable[[UserData | None, MjState], Sequence[float] | np.ndarray]
    """Callable (user_data, state) -> one control value for each actuator in `actuators`, in its order."""

    user_data: SerializeAsAny[UserData] | None = None
    """Optional strongly-typed payload accessible inside `control_func`. Passed through unchanged each timestep."""

    _aids: np.ndarray = PrivateAttr(default_factory=lambda: np.empty(0, dtype=np.intp))
    """Cached actuator IDs, resolved against the compiled MuJoCo model."""

    _last_ctrl: np.ndarray = PrivateAttr(default_factory=lambda: np.empty(0))
    """Previous timestep's applied control values. Used for telemetry."""

    @model_validator(mode="after")
    def _validate_actuators(self) -> Self:
        if not self.actuators:
            raise ValueError(f"ActuatorGroupControl '{self.name}' has no actuators")
        return self

    def resolve_ids(self, state: MjState) -> None:
        """Caches the actuator IDs from the compiled MuJoCo model."""
        self._aids = np.array(
            [actuator.get_id(state.model) for actuator in self.actuators.values()],
            dtype=np.intp,
        )
        self._last_ctrl = np.zeros(len(self._aids))

    def apply_load(self, state: MjState) -> None:
        """Evaluates `control_func` and writes the values into `mjData.ctrl` at the actuators' IDs."""
        # a private attribute is slow to read, so each is read once
        last_ctrl = self._last_ctrl
        if not self.active:
            last_ctrl[:] = 0.0
            return

        aids = self._aids
        values = np.asarray(self.control_func(self.user_data, state), dtype=float)
        if values.shape != aids.shape:
            msg = f"ActuatorGroupControl '{self.name}' drives {len(aids)} actuators, but its control_func returned {values.size} values"
            logger.error(msg)
            raise ValueError(msg)
        last_ctrl[:] = values
        state.data.ctrl[aids] = values

    def request(
        self,
        signal_manager: SignalManager | None = None,
        metadata: MetadataOverrides | None = None,
    ) -> None:
        """Registers each actuator's applied control value for logging under `Loads/<key>:ctrl`, where `<key>` is its key in `actuators`.

        `ctrl`'s units depend on the driven actuator's transmission and `gear`/`dyntype`, so no built-in metadata default is applied. Supply `metadata={"ctrl": {...}}` yourself if you know it. It applies to every actuator of the group.

        Args:
            signal_manager (SignalManager): Manager to register the sampler with. If omitted, the `SignalManager` of the active `RuntimeManager` `with` block is used. If that `RuntimeManager` has no `SignalManager` configured, this is a no-op.
            metadata: Metadata for the `ctrl` channel.

        """
        from mujoco_mojo.runtime.signal_manager import resolve_signal_manager

        signal_manager = resolve_signal_manager(signal_manager)
        if signal_manager is None:
            return

        columns = tuple(
            _control_column(key, actuator, metadata)
            for key, actuator in self.actuators.items()
        )
        idle = np.zeros(len(columns))

        def sample(state: MjState) -> None:
            signal_manager.post_many(self._last_ctrl if self.active else idle, columns)

        signal_manager.register_sampler(sample)
