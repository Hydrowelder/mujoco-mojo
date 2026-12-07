from typing import TYPE_CHECKING, Self

import numpy as np

import mujoco_mojo as mojo

from .meta import US

if TYPE_CHECKING:
    from .table import Table


class Cameras(mojo.UserData):
    top_down: mojo.Camera

    @classmethod
    def new(cls, table: Table) -> Self:
        top_down = mojo.Camera(
            name=mojo.CameraName("top_down_camera"),
            pose=mojo.PoseQuat.look_at(
                target=np.array((0, 0, 0)), eye=np.array((0, 0, 4 * US.foot))
            ),
        )
        table.body.cameras.append(top_down)

        return cls(top_down=top_down)
