# SPDX-FileCopyrightText: 2021 DeepMind Technologies Limited
# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0
# SPDX-License-Identifier: CC-BY-4.0

"""Actuators that can make the sound of a motor."""

from __future__ import annotations

from abc import ABC
from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import ArrayLike

from mujoco_mojo.mjcf.mujoco_attr.actuator_attr.base import ActuatorBase
from mujoco_mojo.utils.log import get_logger

if TYPE_CHECKING:
    from mujoco_mojo.runtime.audio_track import AudioTrack

logger = get_logger(__name__)

__all__ = ["ActuatorAudibleBase"]


class ActuatorAudibleBase(ActuatorBase, ABC):
    """A base class for actuators that stand for a motor or servo, which gives them a `motor_sound`. This is not intended for use in the SDK apart from inheritance."""

    tag = ""

    def motor_sound(
        self,
        times: ArrayLike,
        velocities: ArrayLike | Sequence[float | np.ndarray],
        *,
        top_speed: float | None = None,
        frequency: float = 400.0,
        volume: float = 0.3,
        sample_rate: int = 48_000,
    ) -> AudioTrack:
        """Makes the whine of this actuator's motor from how fast it moved, as a `"sim"` `AudioTrack` for a `VideoRecorder`.

        The tone rises in pitch and loudness with speed, and is silent while the actuator is still. It is made to be heard, not to model a real motor.

        Collect the inputs as the run goes, then set the recorder's `audio` before leaving the `with runtime_manager as rm:` block:

            times.append(state.data.time)
            velocities.append(motor.rt_velocity(state))
            ...
            recorder.audio = motor.motor_sound(times, velocities)

        Args:
            times: Simulation times of the velocities, in increasing order.
            velocities: This actuator's velocity at each of those times, as `rt_velocity` gives it.
            top_speed: The speed at which the tone is highest and loudest. Defaults to the fastest in `velocities`, so set it to compare motors or trials by ear.
            frequency: Pitch of the tone at `top_speed`, in Hz.
            volume: Gain of the track.
            sample_rate: Samples per unit of simulation time.

        Returns:
            The track.

        Raises:
            ValueError: If `times` and `velocities` do not match, hold fewer than two values or `times` does not increase, or `top_speed` is not positive.

        """
        sample_times = np.asarray(times, dtype=float)
        speeds = np.abs(np.asarray(velocities, dtype=float))

        if (
            sample_times.ndim != 1
            or sample_times.shape != speeds.shape
            or len(sample_times) < 2
            or np.any(np.diff(sample_times) <= 0)
        ):
            msg = f"motor_sound for actuator {self.name} needs two or more increasing times and one velocity for each."
            logger.error(msg)
            raise ValueError(msg)
        if top_speed is not None and top_speed <= 0:
            msg = f"top_speed must be positive (got {top_speed})."
            logger.error(msg)
            raise ValueError(msg)

        from mujoco_mojo.runtime.audio_track import AudioTrack

        fastest = top_speed if top_speed is not None else float(speeds.max())
        clock = np.arange(sample_times[0], sample_times[-1], 1 / sample_rate)
        level = np.zeros_like(clock)
        if fastest > 0:
            level = np.clip(np.interp(clock, sample_times, speeds) / fastest, 0, 1)

        # summing the pitch keeps the wave unbroken as the speed changes
        phase = 2 * np.pi * np.cumsum(frequency * (0.2 + 0.8 * level)) / sample_rate

        # the phase grows large, so it is summed in double precision, but the track is single precision, so its sines are too
        angle = (phase % (2 * np.pi)).astype(np.float32)
        sin_1, cos_1 = np.sin(angle), np.cos(angle)
        # the second and third harmonics from the first by angle formulas, which costs less than a sine for each
        sin_2 = 2 * sin_1 * cos_1
        sin_3 = sin_1 * (3 - 4 * sin_1 * sin_1)
        tone = (sin_1 + 0.5 * sin_2 + 0.25 * sin_3) / 1.75

        return AudioTrack(
            source=(np.sqrt(level).astype(np.float32) * tone).astype(np.float32),
            sample_rate=sample_rate,
            timing="sim",
            start=float(sample_times[0]),
            volume=volume,
        )
