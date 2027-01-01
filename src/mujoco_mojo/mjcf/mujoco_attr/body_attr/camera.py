# SPDX-FileCopyrightText: 2021 DeepMind Technologies Limited
# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0
# SPDX-License-Identifier: CC-BY-4.0

"""The `<camera>` element."""

from __future__ import annotations

from typing import ClassVar

import mujoco
import numpy as np

from pydantic import Field

from mujoco_mojo.mjcf.pose import AnyPose, PoseQuat
from mujoco_mojo.mjcf.xml_model import XMLModel
from mujoco_mojo.typing import (
    BodyName,
    CameraName,
    CameraOutput,
    CameraProjection,
    TrackingMode,
    Vec2,
    VecN,
)

__all__ = ["Camera"]


class Camera(XMLModel):
    """This element creates a camera, which moves with the body where it is defined. To create a fixed camera, define it in the world body. The cameras created here are in addition to the default free camera which is always defined and is adjusted via the visual element. Internally MuJoCo uses a flexible camera model, where the viewpoint and projection surface are adjusted independently so as to obtain oblique projections needed for virtual environments. This functionality however is not accessible through MJCF. Instead, the cameras created with this element (as well as the free camera) have a viewpoint that is always centered in front of the projection surface. The viewpoint coincides with the center of the camera frame. The camera is looking along the -Z axis of its frame. The +X axis points to the right, and the +Y axis points up. Thus the frame position and orientation are the key adjustments that need to be made here."""

    tag = "camera"

    attributes = (
        "name",
        "class_",
        "mode",
        "target",
        "projection",
        "fovy",
        "resolution",
        "output",
        "sensorsize",
        "focal",
        "focalpixel",
        "principal",
        "principalpixel",
        "distortion",
        "ipd",
        "pose",
        "user",
    )

    _mjt_obj: ClassVar[mujoco.mjtObj | None] = mujoco.mjtObj.mjOBJ_CAMERA

    name: CameraName | None = Field(default=None, strict=True)
    """Name of the camera."""

    class_: str | None = None
    """Defaults class for setting unspecified attributes."""

    mode: TrackingMode = TrackingMode.FIXED
    """This attribute specifies how the camera position and orientation in world coordinates are computed in forward kinematics (which in turn determine what the camera sees).

    - `fixed` means that the position and orientation specified below are fixed relative to the body where the camera is defined.
    - `track` means that the camera position is at a constant offset from the body in world coordinates, while the camera orientation is constant in world coordinates. These constants are determined by applying forward kinematics in qpos0 and treating the camera as fixed. Tracking can be used for example to position a camera above a body, point it down so it sees the body, and have it always remain above the body no matter how the body translates and rotates.
    - `trackcom` is similar to "track" but the constant spatial offset is defined relative to the center of mass of the kinematic subtree starting at the body in which the camera is defined. This can be used to keep an entire mechanism in view. Note that the subtree center of mass for the world body is the center of mass of the entire model. So if a camera is defined in the world body in mode "trackcom", it will track the entire model.
    - `targetbody` means that the camera position is fixed in the body frame, while the camera orientation is adjusted so that it always points towards the targeted body (which is specified with the target attribute below). This can be used for example to model an eye that fixates a moving object; the object will be the target, and the camera/eye will be defined in the body corresponding to the head.
    - `targetbodycom` is the same as "targetbody" but the camera is oriented towards the center of mass of the subtree starting at the target body."""

    target: BodyName | None = Field(default=None, strict=True)
    """When the camera mode is "targetbody" or "targetbodycom", this attribute becomes required. It specifies which body should be targeted by the camera. In all other modes this attribute is ignored."""

    projection: CameraProjection = CameraProjection.PERSPECTIVE
    """Projection model of the camera:

    - `perspective`: Standard pinhole projection, optionally with lens distortion; see distortion.

    - `orthographic`: Orthographic projection. Setting this attribute to "orthographic" changes the semantics of the fovy attribute, see below. Non-zero distortion is not supported.

    - `fisheye`: Kannala-Brandt fisheye projection; see distortion."""

    fovy: float = 45
    """Vertical field-of-view of the camera. If the camera uses a perspective projection, the field-of-view is expressed in degrees, regardless of the global compiler/angle setting. If the camera uses an orthographic projection, the field-of-view is expressed in units of length; note that in this case the default of 45 is too large for most scenes and should likely be reduced. In either case, the horizontal field of view is computed automatically given the window size and the vertical field of view. When projection is fisheye or distortion is non-zero, fovy sets the pinhole focal length applied to distorted normalized coordinates rather than the actual optical field of view. Specifying sensorsize with focal or focalpixel is recommended for fisheye cameras."""

    resolution: tuple[int, int] = (1, 1)
    """Resolution of the camera in pixels [width height]. Note that these values are not used for rendering since those dimensions are determined by the size of the rendering context. This attribute serves as a convenient location to save the required resolution when creating a context."""

    output: CameraOutput = CameraOutput.RGB
    """Types of output images supported by the camera.
        - rgb: RGB image.
        - depth: Depth image (distance from camera plane).
        - distance: Distance image (distance from camera origin).
        - normal: Surface normal image.
        - segmentation: Segmentation image.

    This attribute is not used for rendering, but serves as a convenient location to save the output types supported by the camera. The output attribute can contain multiple types, e.g. "rgb normal"."""

    sensorsize: Vec2 = np.array((0, 0))
    """Size of the camera sensor in length units. It is mutually exclusive with fovy. If specified, resolution and focal are required."""

    focal: Vec2 = np.array((0, 0))
    """Focal length of the camera in length units. It is mutually exclusive with fovy. See Cameras for details."""

    focalpixel: tuple[int, int] = (0, 0)
    """Focal length of the camera in pixel units. If both focal and focalpixel are specified, the former is ignored."""

    principal: Vec2 = np.array((0, 0))
    """Offset of the principal point of the camera with respect to the camera center in length units. It is mutually exclusive with fovy."""

    principalpixel: Vec2 = np.array((0, 0))
    """Offset of the principal point of the camera with respect to the camera center in pixel units. If both principal and principalpixel are specified, the former is ignored."""

    distortion: VecN | None = None
    """Lens distortion coefficients for the camera's projection model. Up to 8 values can be given; unspecified trailing values default to 0, or inherit from the default class if one is set. Pass explicit trailing zeros to clear inherited coefficients. Coefficient ordering matches OpenCV's `distCoeffs` and `cv::fisheye` `D` vectors, so OpenCV calibration output can be used directly.

    - For `perspective`, these are the Brown-Conrady radial-tangential coefficients with OpenCV's rational extension `k1 k2 p1 p2 k3 k4 k5 k6`; all zeros gives a standard pinhole camera.
    - For `fisheye`, these are the Kannala-Brandt coefficients `k1 k2 k3 k4`; all zeros gives an ideal equidistant fisheye.
    - For `orthographic`, non-zero coefficients are not allowed.

    For distorted perspective and fisheye cameras, sensorsize, focal, principal, and fovy map distorted normalized image coordinates to pixels, as in OpenCV. OpenCV's principal point (cx, cy) is measured in pixels from the center of the top-left pixel with y pointing down, so for an image of width W and height H, principalpixel is ((W-1)/2 - cx, (H-1)/2 - cy).

    Lens distortion is currently ignored by the classic OpenGL renderer and by camera sensors, and attaching a rangefinder or camprojection sensor to a fisheye camera is rejected at compile time."""

    ipd: float = 0.068
    """Inter-pupilary distance. This attribute only has an effect during stereoscopic rendering. It specifies the distance between the left and right viewpoints. Each viewpoint is shifted by +/- half of the distance specified here, along the X axis of the camera frame."""

    pose: AnyPose = PoseQuat()
    """Position and orientation of the camera frame.

    See Frame orientations. Note that specifically for cameras, the xyaxes attribute is semantically convenient as the X and Y axes correspond to the directions "right" and "up" in pixel space, respectively."""

    user: VecN | None = None
    """See User parameters."""
