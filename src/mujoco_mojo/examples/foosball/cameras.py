from __future__ import annotations

from typing import TYPE_CHECKING, Self

import numpy as np

import mujoco_mojo as mojo
import mujoco_mojo.runtime as rt

from .meta import US, TableDimension

if TYPE_CHECKING:
    from .ball import Ball
    from .result import Result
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

    def add_recorders(
        self,
        mojo_model: mojo.MojoModel,
        state: mojo.MjState,
        table: Table,
        ball: Ball,
        result: Result,
    ) -> rt.VideoRecorder:
        assert self.top_down.name

        # --8<-- [start:recorder]
        def label(state: mojo.MjState) -> list[rt.LabelConfig]:
            labels: list[rt.LabelConfig] = [
                {
                    "text": f"t = {state.data.time:6.1f} s\nseed = {mojo_model.seed}\ntrial = {mojo_model.trial_num}\nresult = {result.status}",
                    "background_color": mojo.utils.Color.SLATE_900.rgb,
                },
            ]
            if result.in_play:
                # pinned to the ball so it can be followed through a scramble
                labels.append(
                    {
                        "text": "ball",
                        "follow": ball.body,
                        "position": "top",
                        "background_color": mojo.utils.Color.SLATE_900.rgb,
                        "color": mojo.utils.Color.CYAN_500.rgb,
                        "bold": True,
                    }
                )
            if (scored_on := result.scored_on) is not None:
                # beside the goal that was scored on, on the side of it that faces the field
                labels.append(
                    {
                        "text": f"{scored_on.opponent}\nscored",
                        "position": "top_right",
                        "background_color": scored_on.opponent.color.rgb,
                        "color": mojo.utils.Color.WHITE.rgb,
                        "font_size": 20,
                        "bold": True,
                    }
                )
            return labels

        recorder = (
            rt.VideoRecorder(
                path=mojo_model.trial_dir / "top_down.mp4",
                camera_name=self.top_down.name,
                frame_rate=30,
                frame_label=label,
            )
            .setup(state)
            .register_to_rm()
        )
        # --8<-- [end:recorder]
        return recorder
