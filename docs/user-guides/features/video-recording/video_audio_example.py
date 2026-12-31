# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""A motor-driven arm filmed with sound, for the Audio section of the Video Recording guide. Run this file to hear it."""

from pathlib import Path

# --8<-- [start:example]
from typing import Any

import numpy as np

import mujoco_mojo as mojo
import mujoco_mojo.runtime as rt

RATE = 48_000


class Scene(mojo.UserData):
    """The motor and the camera, so the runtime can find them."""

    motor: mojo.ActuatorVelocity
    camera: mojo.Camera


def generate(mojo_model: mojo.MojoModel, *args: Any, **kwargs: Any) -> mojo.MojoModel:
    """An arm that a motor swings around, with a camera facing it."""
    assert mojo_model.mjcf.worldbody is None
    worldbody = mojo_model.mjcf.worldbody = mojo.WorldBody()

    hinge = mojo.Joint(
        name=mojo.JointName("hinge"),
        type=mojo.JointType.HINGE,
        axis=np.array((0, 1, 0)),
    )
    arm = mojo.Body(
        name=mojo.BodyName("arm"),
        joints=[hinge],
        geoms=[
            mojo.GeomCapsule(
                size=0.04,
                fromto=np.array((0, 0, 0, 0.5, 0, 0)),
                mass=1,
                rgba=mojo.utils.Color.RED_500.rgba,
            )
        ],
    )
    worldbody.bodies.append(arm)
    worldbody.lights.append(
        mojo.Light(name=mojo.LightName("lamp"), pos=mojo.Pos(np.array((0, -1, 2))))
    )

    camera = mojo.Camera(
        name=mojo.CameraName("front"),
        pose=mojo.PoseEuler(pos=np.array((0, -2, 0)), euler=np.array((90, 0, 0))),
    )
    worldbody.cameras.append(camera)

    motor = mojo.ActuatorVelocity(
        name=mojo.ActuatorName("drive"), joint=hinge.name, kv=5
    )
    mojo_model.mjcf.actuators.append(mojo.Actuator(velocities=[motor]))

    mojo_model.user_data = Scene(motor=motor, camera=camera)
    return mojo_model


def file_tracks() -> list[rt.AudioTrack]:
    """Tracks from files, to swap for your own."""
    # --8<-- [start:files]
    # music, repeated until the video ends
    music = rt.AudioTrack(source=Path("music.mp3"), loop=True, volume=0.3)

    # narration that begins 2 s into the video
    narration = rt.AudioTrack(source=Path("narration.wav"), start=2.0)
    # --8<-- [end:files]
    return [music, narration]


# --8<-- [start:memory]
def beep() -> rt.AudioTrack:
    """A short beep made in memory, heard as the motor starts."""
    # your own samples, floats from -1 to 1, shaped (samples,) or (samples, 2)
    samples = 0.3 * np.sin(2 * np.pi * 880 * np.arange(RATE // 5) / RATE)

    # "sim" timing puts it at 0.5 s of simulation time, wherever that is in the video
    return rt.AudioTrack(source=samples, sample_rate=RATE, timing="sim", start=0.5)


# --8<-- [end:memory]


def runtime(
    mojo_model: mojo.MojoModel,
    runtime_manager: rt.RuntimeManager,
    state: mojo.MjState,
    *args: Any,
    **kwargs: Any,
) -> mojo.MojoModel:
    """Steps the model while recording video with audio."""
    with runtime_manager as rm:
        scene = mojo_model.get_user_data(Scene)
        assert scene.camera.name

        # spin up at 0.5 s and stop at 3.5 s
        rt.ActuatorControl(
            name="spin",
            actuator=scene.motor,
            control_func=lambda _, state: 12.0 if 0.5 < state.data.time < 3.5 else 0.0,
        ).register_to_rm()

        recorder = (
            rt.VideoRecorder(
                path=mojo_model.trial_dir / "arm.mp4",
                camera_name=scene.camera.name,
            )
            .setup(state)
            .register_to_rm()
        )

        # --8<-- [start:motor]
        times, speeds = [], []
        while state.data.time < 5.0:
            rm.step(state)
            times.append(state.data.time)
            speeds.append(scene.motor.rt_velocity(state))

        # still inside the `with` block, since leaving it saves the video
        recorder.audio = [scene.motor.motor_sound(times, speeds), beep()]
        # --8<-- [end:motor]

    return mojo_model


# --8<-- [end:example]


if __name__ == "__main__":
    mojo.utils.MojoRunner(
        generator=generate,
        runtime=runtime,
        workdir=Path("video_audio"),
        config=mojo.utils.MonteCarloConfig(n_trial=1, n_proc=1, resume=False),
    ).run()
