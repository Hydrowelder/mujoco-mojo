# SPDX-FileCopyrightText: 2021 DeepMind Technologies Limited
# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0
# SPDX-License-Identifier: CC-BY-4.0

"""The `<replicate>` element."""

from __future__ import annotations

from typing import TYPE_CHECKING

from pydantic import Field, PositiveInt

from mujoco_mojo.mjcf.plugin import Plugin
from mujoco_mojo.mjcf.xml_model import KinematicContainer
from mujoco_mojo.typing import Vec3
from mujoco_mojo.utils.utils import is_empty_list

if TYPE_CHECKING:
    # for annotations only, since importing these for real would be circular (see frame.py). `Replicate.model_rebuild()` in body.py resolves them
    from mujoco_mojo.mjcf.meta.frame import Frame
    from mujoco_mojo.mjcf.mujoco_attr.body import Body
    from mujoco_mojo.mjcf.mujoco_attr.body_attr.attach import Attach
    from mujoco_mojo.mjcf.mujoco_attr.body_attr.camera import Camera
    from mujoco_mojo.mjcf.mujoco_attr.body_attr.geom import AnyGeom
    from mujoco_mojo.mjcf.mujoco_attr.body_attr.inertial import Inertial
    from mujoco_mojo.mjcf.mujoco_attr.body_attr.light import Light
    from mujoco_mojo.mjcf.mujoco_attr.body_attr.site import AnySite

__all__ = ["Replicate"]


class Replicate(KinematicContainer):
    """The replicate element duplicates the enclosed kinematic tree elements with incremental translational and rotational offsets, adding namespace suffixes to avoid name collisions. Appended suffix strings are integers in the range `[0...count-1]` with the minimum number of digits required to represent the total element count (i.e., if replicating 200 times, suffixes will be `000, 001, ...` etc). All referencing elements are automatically replicated and namespaced appropriately. Detailed examples of models using replicate can be found in the model/replicate/ directory.

    Direct children of replicate are replicated into its parent body. Joints are therefore not allowed as direct children; wrap them in a body.

    Keyframes are not replicated: a keyframe describes the model with all replicas in place, so its vectors follow the layout of the compiled model. If the enclosed tree contains attach elements, the keyframes of the attached model are added once, namespaced by the attach element only, and set the state of the first replica. See the limitations discussed in attachment.

    The elements inside are written once and stand for every replica, so their names have no suffix here. To reach one at runtime, look it up in the compiled model by its suffixed name.

    ???+ example "Example Usage of Replicate"

        Loading this model and saving it:
        ```xml hl_lines="3-4 6-7"
        <mujoco>
            <worldbody>
                <replicate count="2" offset="0 1 0" euler="90 0 0">
                    <replicate count="2" sep="-" offset="1 0 0" euler="0 90 0">
                        <geom name="Alice" size=".1"/>
                    </replicate>
                </replicate>
            </worldbody>

            <sensor>
                <accelerometer name="Bob" site="Alice"/>
            </sensor>
        </mujoco>
        ```

        Results in this model:
        ```xml
        <mujoco>
            <worldbody>
                <geom name="Alice-00" size="0.1"/>
                <geom name="Alice-10" size="0.1" pos="1 0 0" quat="1 0 1 0"/>
                <geom name="Alice-01" size="0.1" pos="0 1 0" quat="1 1 0 0"/>
                <geom name="Alice-11" size="0.1" pos="1 1 0" quat="0.5 0.5 0.5 0.5"/>
            </worldbody>

            <sensor>
                <accelerometer name="Bob-00" site="Alice-00"/>
                <accelerometer name="Bob-10" site="Alice-10"/>
                <accelerometer name="Bob-01" site="Alice-01"/>
                <accelerometer name="Bob-11" site="Alice-11"/>
            </sensor>
        </mujoco>
        ```
    """

    tag = "replicate"

    attributes = ("count", "sep", "offset", "euler", "childclass")
    children = (
        "inertial",
        "geoms",
        "sites",
        "cameras",
        "lights",
        "plugins",
        "attaches",
        "frames",
        "bodies",
        "replicates",
    )
    """The fields written as child elements."""

    count: PositiveInt
    """The number of replicas. Must be positive."""

    sep: str | None = None
    """The namespace separator. This optional string is prepended to the namespace suffix string. Note that for nested replicate elements, the innermost namespace suffixes are appended first."""

    offset: Vec3 | None = None
    """Translational offset along the three coordinate axes. In general, the frame of the offset is with respect to the previous replica, except for the first one which is with respect to the replicate element's parent. If there is no rotation, these values are always in the frame of the replicate element's parent."""

    # plain numbers and not an `Euler`, since MuJoCo multiplies them by the replica's index, which a conversion to another sequence or unit would not survive
    euler: Vec3 | None = None
    """Rotation angles around three coordinate axes between two subsequent replicas. The angular units and rotation sequence respect the global angle and eulerseq settings. Rotation is always with respect to the frame of the previous replica, so total rotation is cumulative."""

    childclass: str | None = None
    """If this attribute is present, all descendant elements that admit a defaults class will use the class specified here, unless they specify their own class or another body or frame with a childclass attribute is encountered along the chain of nested bodies and frames. Recall Default settings."""

    inertial: Inertial | None = None
    """Inertial assigned to the replicate."""

    geoms: list[AnyGeom] = Field(default_factory=list, exclude_if=is_empty_list)
    """Geometries to replicate."""

    sites: list[AnySite] = Field(default_factory=list, exclude_if=is_empty_list)
    """Sites to replicate."""

    cameras: list[Camera] = Field(default_factory=list, exclude_if=is_empty_list)
    """Cameras to replicate."""

    lights: list[Light] = Field(default_factory=list, exclude_if=is_empty_list)
    """Lights to replicate."""

    plugins: list[Plugin] = Field(default_factory=list, exclude_if=is_empty_list)
    """Plugins to replicate."""

    attaches: list[Attach] = Field(default_factory=list, exclude_if=is_empty_list)
    """Attach elements to replicate."""

    frames: list[Frame] = Field(default_factory=list, exclude_if=is_empty_list)
    """Frames to replicate."""

    replicates: list[Replicate] = Field(default_factory=list, exclude_if=is_empty_list)
    """Replicates nested in this one, which replicate within each of its replicas."""

    bodies: list[Body] = Field(default_factory=list, exclude_if=is_empty_list)
    """Bodies to replicate."""
