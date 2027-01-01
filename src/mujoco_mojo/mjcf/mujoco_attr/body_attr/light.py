# SPDX-FileCopyrightText: 2021 DeepMind Technologies Limited
# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0
# SPDX-License-Identifier: CC-BY-4.0

"""The `<light>` element."""

from __future__ import annotations

from typing import ClassVar

import mujoco
import numpy as np
from pydantic import Field

from mujoco_mojo.mj_state import MjState
from mujoco_mojo.mjcf.position import Pos
from mujoco_mojo.mjcf.xml_model import XMLModel
from mujoco_mojo.typing import (
    BodyName,
    LightName,
    LightType,
    TextureName,
    TrackingMode,
    Vec3,
)

__all__ = ["Light"]


class Light(XMLModel):
    """This element creates a light, which moves with the body where it is defined. To create a fixed light, define it in the world body. The lights created here are in addition to the headlight which is always defined and is configured via the visual element. Lights shine along the direction specified by the dir attribute. They do not have a full spatial frame with three orthogonal axes.

    By default, MuJoCo uses the standard OpenGL (fixed functional) Phong lighting model for its rendering, with augmented with shadow mapping. (See the OpenGL documentation for more information, including details about various attributes.)

    MJCF also supports alternative lighting models (e.g. physically-based rendering) by providing additional attributes. Attributes may be applied or ignored depending on the lighting model being used.
    """

    tag = "light"

    attributes = (
        "name",
        "class_",
        "mode",
        "target",
        "type",
        "directional",
        "castshadow",
        "active",
        "pos",
        "dir",
        "diffuse",
        "texture",
        "intensity",
        "ambient",
        "specular",
        "range",
        "bulbradius",
        "attenuation",
        "cutoff",
        "softness",
        "exponent",
    )

    _mjt_obj: ClassVar[mujoco.mjtObj | None] = mujoco.mjtObj.mjOBJ_LIGHT

    name: LightName | None = Field(default=None, strict=True)
    """Name of the light."""

    class_: str | None = None
    """Defaults class for setting unspecified attributes."""

    mode: TrackingMode = TrackingMode.FIXED
    """This is identical to the mode attribute of camera. It specifies the how the light position and orientation in world coordinates are computed in forward kinematics (which in turn determine what the light illuminates)."""

    target: BodyName | None = Field(default=None, strict=True)
    """This is identical to the target attribute of camera above. It specifies which body should be targeted in "targetbody" and "targetbodycom" modes."""

    type: LightType = LightType.SPOT
    """Determines the type of light. Note that some light types may not be supported by some renderers (e.g. only spot and directional lights are supported by the default native renderer)."""

    directional: bool = Field(
        False,
        deprecated="Light.directional is deprecated, set `type=LightType.DIRECTIONAL` instead.",
    )
    """This is a deprecated legacy attribute. Please use light type instead. If set to "true", and no type is specified, this will change the light type to be directional."""

    castshadow: bool = True
    """If this attribute is "true" the light will cast shadows. More precisely, geoms with castshadow enabled that are illuminated by the light will cast shadows. Since each shadow-casting light causes one extra rendering pass through all geoms, this attribute should be used with caution. Higher quality of the shadows is achieved by increasing the value of the shadowsize attribute of quality, as well as positioning spotlights closer to the surface on which shadows appear, and limiting the volume in which shadows are cast. For spotlights this volume is a cone, whose angle is the cutoff attribute below multiplied by the shadowscale attribute of map. For directional lights this volume is a box, whose half-sizes in the directions orthogonal to the light are the model extent multiplied by the shadowclip attribute of map. The model extent is computed by the compiler but can also be overridden by specifying the extent attribute of statistic. Internally the shadow-mapping mechanism renders the scene from the light viewpoint (as if it were a camera) into a depth texture, and then renders again from the camera viewpoint, using the depth texture to create shadows. The internal rendering pass uses the same near and far clipping planes as regular rendering, i.e., these clipping planes bound the cone or box shadow volume in the light direction. As a result, some shadows (especially those very close to the light) may be clipped."""

    active: bool = True
    """The light is active if this attribute is "true". This can be used at runtime to turn lights on and off."""

    pos: Pos = Pos()
    """Position of the light. This attribute only affects the rendering for spotlights, but it should also be defined for directional lights because we render the cameras as decorative elements."""

    dir: Vec3 = np.array((0, 0, -1))
    """Direction of the light."""

    diffuse: Vec3 = np.array((0.7, 0.7, 0.7))
    """The color of the light. For the Phong (default) lighting model, this defines the diffuse color of the light."""

    texture: TextureName | None = Field(default=None, strict=True)
    """The texture to use for image-based lighting. This is unused by the default Phong lighting model."""

    intensity: float = 0
    """The intensity of the light source, measured in candela, used for physically-based lighting models. This is unused by the default Phong lighting model."""

    ambient: Vec3 = np.array((0, 0, 0))
    """The ambient color of the light, used by the default Phong lighting model."""

    specular: Vec3 = np.array((0.3, 0.3, 0.3))
    """The specular color of the light, used by the default Phong lighting model."""

    range: float = 10
    """The effective range of the light. Objects further than this distance from the light position will not be illuminated by this light. This only applies to spotlights."""

    bulbradius: float = 0.02
    """The radius of the light source which can affect shadow softness depending on the renderer. This only applies to spotlights."""

    attenuation: Vec3 = np.array((1, 0, 0))
    """These are the constant, linear and quadratic attenuation coefficients for Phong lighting. The default corresponds to no attenuation."""

    cutoff: float = 45
    """Cutoff angle for spotlights, always in degrees regardless of the global angle setting."""

    softness: float = Field(default=0.2, ge=0, le=1)
    """Edge softness for spotlights, as a fraction of the cutoff angle in [0, 1], used by physically-based lighting models. The light delivers its full intensity inside the cone, falling to zero over the outer softness fraction of the cone angle; the default corresponds to a sharp-edged cone. This is unused by the default Phong lighting model, which uses exponent."""

    exponent: float = 10
    """Exponent for spotlights. This setting controls the softness of the spotlight cutoff."""

    def set_active(self, mj_state: MjState, active: bool) -> None:
        """Sets the runtime activation state of the light.

        Args:
            mj_state: The paired MuJoCo model and data instance.
            active: True to enable the light, False to disable it.

        """
        _id = self.get_id(mj_state.model)
        mj_state.model.light_active[_id] = 1 if active else 0
        self.active = active

    def enable(self, mj_state: MjState) -> None:
        """Convenience method to enable the light at runtime."""
        self.set_active(mj_state, True)

    def disable(self, mj_state: MjState) -> None:
        """Convenience method to disable the light at runtime."""
        self.set_active(mj_state, False)

    def is_active(self, mj_state: MjState) -> bool:
        """Returns the current runtime activation state."""
        _id = self.get_id(mj_state.model)
        return bool(mj_state.model.light_active[_id])
