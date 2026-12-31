# SPDX-FileCopyrightText: 2021 DeepMind Technologies Limited
# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0
# SPDX-License-Identifier: CC-BY-4.0

"""The `<headlight>` element of `<visual>`."""

import numpy as np
from pydantic import field_validator

from mujoco_mojo.mjcf.xml_model import XMLModel
from mujoco_mojo.typing import HeadlightActive, Vec3

__all__ = ["VisualHeadlight"]


class VisualHeadlight(XMLModel):
    """This element is used to adjust the properties of the headlight. There is always a built-in headlight, in addition to any lights explicitly defined in the model. The headlight is a directional light centered at the current camera and pointed in the direction in which the camera is looking. It does not cast shadows (which would be invisible anyway). Note that lights are additive, so if explicit lights are defined in the model, the intensity of the headlight would normally need to be reduced."""

    tag = "headlight"

    attributes = ("ambient", "diffuse", "specular", "active")

    ambient: Vec3 = np.array((0.1, 0.1, 0.1))
    """The ambient component of the headlight, in the sense of OpenGL. The alpha component here and in the next two attributes is set to 1 and cannot be adjusted."""

    diffuse: Vec3 = np.array((0.4, 0.4, 0.4))
    """The diffuse component of the headlight, in the sense of OpenGL."""

    specular: Vec3 = np.array((0.5, 0.5, 0.5))
    """The specular component of the headlight, in the sense of OpenGL."""

    active: HeadlightActive = HeadlightActive.AUTO
    """This attribute enables or disables the headlight. (Note that integer values 0 ("false"), 1 ("true"), and 2 ("auto") are also accepted.) The default value of "auto" allows the runtime to decide whether or not the headlight should be enabled. For example, some tools can turn on the headlight if there are no other lights in the scene. For backwards compatibility, legacy renderers assume an "auto" headlight is always on."""

    @field_validator("active", mode="before")
    @classmethod
    def _accept_integers(cls, value: object) -> object:
        """MJCF takes 0, 1 and 2 for `false`, `true` and `auto`, and so does this, which also keeps `active=1` and `active=True` from older versions working."""
        if isinstance(value, int):
            return {
                0: HeadlightActive.FALSE,
                1: HeadlightActive.TRUE,
                2: HeadlightActive.AUTO,
            }[value]
        return value
