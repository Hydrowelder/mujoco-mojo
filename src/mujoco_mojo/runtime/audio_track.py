# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""The audio tracks that a `VideoRecorder` adds to its video."""

from __future__ import annotations

import subprocess
import tempfile
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Literal, Self

import numpy as np
from pydantic import ConfigDict, Field, model_validator

from mujoco_mojo.base import MojoBaseModel
from mujoco_mojo.typing import AudioSamples
from mujoco_mojo.utils.log import get_logger
from mujoco_mojo.utils.utils import ffmpeg_file, find_program

logger = get_logger(__name__)

__all__ = ["AudioCodec", "AudioTiming", "AudioTrack", "add_audio", "resolve_codec"]

type AudioTiming = Literal["video", "sim"]
"""Which clock an `AudioTrack` follows: seconds of the saved video, or simulation time."""

type AudioCodec = Literal["mp3", "aac", "opus", "vorbis"]
"""How a video's audio is encoded. An `.mp4` takes `"mp3"` or `"aac"`, and a `.webm` takes `"opus"` or `"vorbis"`."""

_OUTPUT_RATE = 48_000
# the first of each is the default. MP3 leads for .mp4 because VS Code's video preview cannot play AAC
_CONTAINER_CODECS: dict[str, tuple[AudioCodec, ...]] = {
    ".mp4": ("mp3", "aac"),
    ".webm": ("opus", "vorbis"),
}
_ENCODERS: dict[AudioCodec, str] = {
    "mp3": "libmp3lame",
    "aac": "aac",
    "opus": "libopus",
    "vorbis": "libvorbis",
}


def resolve_codec(video: Path, codec: AudioCodec | None) -> AudioCodec:
    """The codec to encode `video`'s audio with, which is its container's default if `codec` is `None`. Raises `ValueError` if the container cannot hold audio, or cannot hold that codec."""
    allowed = _CONTAINER_CODECS.get(video.suffix.lower())
    if allowed is None:
        msg = f"Audio can only be added to .mp4 and .webm videos, not {video.name}."
    elif codec is None:
        return allowed[0]
    elif codec not in allowed:
        msg = f"The audio_codec of {video.name} must be one of {', '.join(allowed)}, not {codec}."
    else:
        return codec

    logger.error(msg)
    raise ValueError(msg)


class AudioTrack(MojoBaseModel):
    """A sound to add to a `VideoRecorder`'s video, from a file or from samples in memory.

    The video sets the length: a longer track is cut off where the video ends, and a shorter one is followed by silence unless `loop` is set.

    A `"video"` track plays as it is, whatever the recorder films, which suits music and narration. A `"sim"` track follows the simulation, which suits sounds computed from a run: it is cut and stretched to match the frames, so what `recording_trigger` skips is left out of the sound too, and a `playback_speed` of 0.5 plays it at half speed and an octave lower.
    """

    model_config = ConfigDict(extra="forbid")

    source: Path | AudioSamples
    """An audio file in any format ffmpeg reads, or an array of float samples from -1 to 1, shaped `(samples,)` for mono or `(samples, 2)` for stereo."""

    sample_rate: int | None = Field(default=None, gt=0)
    """Samples per second of an array `source`, or per unit of simulation time for a `"sim"` track. Required for an array, and left out for a file."""

    timing: AudioTiming = "video"
    """Which clock the track follows."""

    start: float = 0.0
    """When the first sample plays, on the track's own clock: seconds into the video, or the simulation time."""

    loop: bool = False
    """Whether the track repeats until the video ends."""

    volume: float = Field(default=1.0, ge=0)
    """Gain applied to the samples: 1 leaves them as they are."""

    @model_validator(mode="after")
    def validate_source(self) -> Self:
        """Checks that the sample rate and source agree."""
        problem = None
        if isinstance(self.source, Path):
            if self.sample_rate is not None:
                problem = "sample_rate is read from the file, so leave it out for a file source."
        elif self.sample_rate is None:
            problem = "sample_rate is required for an array source."
        elif not self.source.size:
            problem = "Audio samples must not be empty."
        elif not np.isfinite(self.source).all():
            problem = "Audio samples must all be finite."

        if problem:
            logger.error(problem)
            raise ValueError(problem)
        return self

    def check_source(self) -> None:
        """Raises `ValueError` if a file `source` is missing or holds no audio."""
        if isinstance(self.source, Path):
            _file_channels(self.source)

    def load(self) -> tuple[np.ndarray, int]:
        """The samples as a `(samples, channels)` array, with their sample rate."""
        if isinstance(self.source, Path):
            return _decode(self.source), _OUTPUT_RATE

        if self.sample_rate is None:
            raise ValueError("Samples need a sample_rate")
        samples = self.source.astype(np.float32)
        return samples.reshape(len(samples), -1), self.sample_rate


def _file_channels(path: Path) -> int:
    """The number of channels to decode an audio file to, at most 2."""
    if not path.is_file():
        msg = f"Audio file not found: {path}"
        logger.error(msg)
        raise ValueError(msg)

    result = subprocess.run(  # noqa: S603, ffmpeg with local files only
        [
            find_program("ffprobe"),
            "-v",
            "error",
            "-select_streams",
            "a:0",
            "-show_entries",
            "stream=channels",
            "-of",
            "csv=p=0",
            # a file from someone else could be a playlist that points elsewhere
            "-protocol_whitelist",
            "file",
            ffmpeg_file(path),
        ],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0 or not result.stdout.strip():
        msg = f"No audio could be read from {path}. {result.stderr.strip()}"
        logger.error(msg)
        raise ValueError(msg)
    return min(int(result.stdout.split()[0].strip(",")), 2)


def _decode(path: Path) -> np.ndarray:
    """Reads an audio file into a `(samples, channels)` array at the output rate."""
    channels = _file_channels(path)
    result = subprocess.run(  # noqa: S603, ffmpeg with local files only
        [
            find_program("ffmpeg"),
            "-v",
            "error",
            "-protocol_whitelist",
            "file",
            "-i",
            ffmpeg_file(path),
            "-map",
            "0:a:0",
            "-ac",
            str(channels),
            "-ar",
            str(_OUTPUT_RATE),
            "-f",
            "f32le",
            "pipe:1",
        ],
        capture_output=True,
    )
    if result.returncode != 0 or not result.stdout:
        msg = (
            f"Could not decode {path}. {result.stderr.decode(errors='replace').strip()}"
        )
        logger.error(msg)
        raise ValueError(msg)
    return np.frombuffer(result.stdout, dtype="<f4").reshape(-1, channels)


def _sample_at(samples: np.ndarray, positions: np.ndarray, loop: bool) -> np.ndarray:
    """The track at fractional sample `positions`, linearly interpolated and silent outside the track."""
    length = len(samples)
    heard = positions >= 0
    if not loop:
        heard &= positions < length

    wrapped = positions[heard] % length
    before = wrapped.astype(np.int64)
    after = (before + 1) % length if loop else np.minimum(before + 1, length - 1)
    weight = (wrapped - before)[:, None]

    out = np.zeros((len(positions), samples.shape[1]), dtype=np.float32)
    out[heard] = samples[before] * (1 - weight) + samples[after] * weight
    return out


def _mix(
    tracks: Sequence[AudioTrack],
    loaded: Sequence[tuple[np.ndarray, int]],
    frame_times: np.ndarray,
    frame_rate: float,
    output_fps: float,
) -> Iterator[np.ndarray]:
    """Yields the mixed audio of the whole video, a second at a time so that a long video does not fill the memory."""
    channels = max(samples.shape[1] for samples, _ in loaded)
    total = round(len(frame_times) / output_fps * _OUTPUT_RATE)

    # tracks of the same length that start together and play on the same clock at the same rate are read at the same positions, and reading is linear, so their sum is read once instead of each of them
    grouped: dict[tuple[str, float, int, bool, tuple[int, ...]], np.ndarray] = {}
    for track, (samples, rate) in zip(tracks, loaded, strict=True):
        key = (track.timing, track.start, rate, track.loop, samples.shape)
        weighted = track.volume * samples
        grouped[key] = grouped[key] + weighted if key in grouped else weighted

    for first in range(0, total, _OUTPUT_RATE):
        video_clock = np.arange(first, min(first + _OUTPUT_RATE, total)) / _OUTPUT_RATE

        # a frame stays on screen for 1/output_fps, which stands for 1/frame_rate of simulation time
        frames = video_clock * output_fps
        index = np.minimum(frames.astype(np.int64), len(frame_times) - 1)
        sim_clock = frame_times[index] + (frames - index) / frame_rate

        mixed = np.zeros((len(video_clock), channels), dtype=np.float32)
        for (timing, start, rate, loop, _), samples in grouped.items():
            clock = sim_clock if timing == "sim" else video_clock
            mixed += _sample_at(samples, (clock - start) * rate, loop)
        yield mixed


def add_audio(
    video: Path,
    tracks: Sequence[AudioTrack],
    frame_times: Sequence[float],
    frame_rate: float,
    output_fps: float,
    codec: AudioCodec | None = None,
) -> None:
    """Mixes `tracks` to the length of the finished `.mp4` or `.webm` at `video` and adds them to it, without encoding the picture again. The video is left as it was if this fails.

    Args:
        video: The video to add audio to.
        tracks: The tracks to mix.
        frame_times: The simulation time of each frame of the video.
        frame_rate: Frames captured per unit of simulation time.
        output_fps: Frames per second that the video plays at.
        codec: How to encode the audio. Defaults to the usual one for the container.

    Raises:
        RuntimeError: If ffmpeg cannot add the audio.

    """
    encoder = _ENCODERS[resolve_codec(video, codec)]
    loaded = [track.load() for track in tracks]
    channels = max(samples.shape[1] for samples, _ in loaded)
    suffix = video.suffix.lower()
    output = video.with_name(f".{video.stem}.audio{video.suffix}")
    clipped = False

    with tempfile.TemporaryFile() as log:
        proc = subprocess.Popen(  # noqa: S603, ffmpeg with local files only
            [
                find_program("ffmpeg"),
                "-y",
                "-v",
                "error",
                "-protocol_whitelist",
                "file",
                "-i",
                ffmpeg_file(video),
                "-f",
                "f32le",
                "-ar",
                str(_OUTPUT_RATE),
                "-ac",
                str(channels),
                "-i",
                "pipe:0",
                "-map",
                "0:v:0",
                "-map",
                "1:a:0",
                "-c:v",
                "copy",
                "-c:a",
                encoder,
                *(["-movflags", "+faststart"] if suffix == ".mp4" else []),
                ffmpeg_file(output),
            ],
            stdin=subprocess.PIPE,
            stderr=log,
        )
        if proc.stdin is None:
            raise RuntimeError("ffmpeg was started without an input pipe")
        try:
            with proc.stdin:
                for chunk in _mix(
                    tracks, loaded, np.asarray(frame_times), frame_rate, output_fps
                ):
                    clipped = clipped or bool((np.abs(chunk) > 1).any())
                    proc.stdin.write(np.clip(chunk, -1, 1).astype("<f4").tobytes())
        except BrokenPipeError:
            pass  # ffmpeg quit early, and its own message says why
        except BaseException:
            proc.kill()
            proc.wait()
            output.unlink(missing_ok=True)
            raise

        if proc.wait() != 0:
            output.unlink(missing_ok=True)
            log.seek(0)
            msg = f"ffmpeg could not add audio to {video}: {log.read().decode(errors='replace').strip()}"
            raise RuntimeError(msg)

    output.replace(video)
    if clipped:
        logger.warning(
            f"The audio of {video} was louder than full scale and has been clipped. Lower the volume of its tracks."
        )
