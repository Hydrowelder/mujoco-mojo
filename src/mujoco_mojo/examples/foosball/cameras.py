from typing import TYPE_CHECKING, Self

import numpy as np

import mujoco_mojo as mojo

from .meta import US, TableDimension

if TYPE_CHECKING:
    from .ball import Ball
    from .table import Table


class Cameras(mojo.UserData):
    top_down: mojo.Camera
    ball_camera: mojo.Camera

    @classmethod
    def new(cls, table: Table, ball: Ball) -> Self:
        top_down = mojo.Camera(
            name=mojo.CameraName("top_down_camera"),
            pose=mojo.PoseQuat.look_at(
                target=np.array((0, 0, 0)), eye=np.array((0, 0, 4 * US.foot))
            ),
        )
        table.body.cameras.append(top_down)

        assert ball.body.name
        ball_camera = mojo.Camera(
            name=mojo.CameraName("ball_camera"),
            mode=mojo.TrackingMode.TARGETBODY,
            target=ball.body.name,
            pose=mojo.PoseQuat(
                pos=np.array((0, -TableDimension.WIDTH / 2, 2 * US.foot))
            ),
            fovy=45,
        )
        table.body.cameras.append(ball_camera)

        return cls(top_down=top_down, ball_camera=ball_camera)
