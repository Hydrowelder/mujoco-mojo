# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""The cameras of the game's video and the sound of the motors."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Self

import numpy as np

import mujoco_mojo as mojo
import mujoco_mojo.runtime as rt

from .meta import US, Play, TableDimension

if TYPE_CHECKING:
    from .ball import Ball
    from .bar import Bar
    from .result import Result
    from .table import Table


@dataclass
class MotorSounds:
    """The sound of the bars' motors on a video. A sound is made from how fast its servo moved, so the servos are listened to as the game goes and the audio is given to the recorder at the end."""

    recorder: rt.VideoRecorder
    """The recorder the audio is given to."""
    bars: list[Bar]
    """The bars whose servos are listened to."""

    _times: list[float] = field(default_factory=list, init=False)
    _speeds: list[np.ndarray] = field(default_factory=list, init=False)
    _addresses: np.ndarray | None = field(default=None, init=False)

    @property
    def _voices(self) -> list[tuple[mojo.ActuatorPosition, float, float]]:
        """Each servo with its top speed and pitch, so sliding sounds lower than swinging."""
        return [
            voice
            for bar in self.bars
            for voice in (
                (bar.slide_servo, Play.SLIDE_SPEED, 220.0),
                (bar.rotate_servo, Play.SWING_SPEED, 520.0),
            )
        ]

    def listen(self, state: mojo.MjState) -> None:
        """Notes how fast every servo is moving. Call it after each step."""
        addresses = self._addresses
        if addresses is None:
            # each servo has one velocity, so its place in the output arrays is fixed for the game
            model = state.model
            addresses = np.array(
                [
                    model.actuator_outadr[servo.get_id(model)]
                    for servo, _, _ in self._voices
                ],
                dtype=np.intp,
            )
            self._addresses = addresses
        self._times.append(state.data.time)
        self._speeds.append(state.data.actuator_velocity[addresses])

    def add_to_video(self) -> None:
        """Gives the recorder the audio. Call it before leaving the runtime manager's `with` block, which saves the video."""
        speeds = np.array(self._speeds)
        # quiet enough that all the motors together stay under full scale
        self.recorder.audio = [
            servo.motor_sound(
                self._times,
                speeds[:, column],
                top_speed=top_speed,
                frequency=pitch,
                volume=0.12,
            )
            for column, (servo, top_speed, pitch) in enumerate(self._voices)
        ]


class Cameras(mojo.UserData):
    """The cameras the game is filmed with."""

    top_down: mojo.Camera
    """The camera looking straight down at the table."""
    ball_camera: mojo.Camera
    """The camera that follows the ball."""

    @classmethod
    def new(cls, table: Table, ball: Ball) -> Self:
        """Adds the cameras to the model."""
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
        bars: list[Bar],
    ) -> MotorSounds:
        """Films the table from above. The video's sound is the motors of `bars`, which the returned `MotorSounds` listens for and adds."""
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
        return MotorSounds(recorder, bars)
