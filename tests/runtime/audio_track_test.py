# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

import shutil
import subprocess
import wave
from pathlib import Path
from typing import Literal

import mujoco
import numpy as np
import pytest

from mujoco_mojo.mj_state import MjState
from mujoco_mojo.mjcf.mujoco_attr.actuator_attr.motor import ActuatorMotor
from mujoco_mojo.runtime.audio_track import AudioTrack, _mix
from mujoco_mojo.runtime.video_recorder import VideoRecorder
from mujoco_mojo.typing import ActuatorName, CameraName, JointName

pytestmark = pytest.mark.skipif(
    shutil.which("ffmpeg") is None, reason="ffmpeg is not installed"
)

RATE = 48_000


@pytest.fixture
def state() -> MjState:
    model = mujoco.MjModel.from_xml_string("""
    <mujoco>
        <worldbody>
            <geom type="sphere" size="0.1"/>
            <camera name="cam" pos="0 -2 0" euler="90 0 0"/>
        </worldbody>
    </mujoco>
    """)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return MjState(model, data)


def record(
    state: MjState, path: Path, times: np.ndarray, **kwargs: object
) -> VideoRecorder:
    """Captures a frame at each of `times` and saves the video, at 10 frames per unit of simulation time."""
    recorder = VideoRecorder(
        path=path,
        camera_name=CameraName("cam"),
        width=64,
        height=48,
        frame_rate=10,
    )
    for name, value in kwargs.items():
        setattr(recorder, name, value)
    recorder.setup(state)
    try:
        for time in times:
            # just past the schedule, which adds up 0.1 with rounding error
            state.data.time = time + 1e-9
            recorder.capture_frame(state, [], [], [])
        assert recorder.frame_count == len(times)
        recorder.save()
    finally:
        recorder.close()
    return recorder


def audio_of(path: Path) -> np.ndarray:
    """The audio of a video as mono samples."""
    raw = subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(path),
            "-ac",
            "1",
            "-ar",
            str(RATE),
            "-f",
            "f32le",
            "pipe:1",
        ],
        capture_output=True,
        check=True,
    ).stdout
    return np.frombuffer(raw, dtype="<f4")


def loudness(audio: np.ndarray, start: float, end: float) -> float:
    return float(np.sqrt(np.mean(audio[int(start * RATE) : int(end * RATE)] ** 2)))


def tone(seconds: float) -> np.ndarray:
    return 0.5 * np.sin(2 * np.pi * 440 * np.arange(int(seconds * RATE)) / RATE)


TWO_SECONDS = np.arange(20) / 10


def test_a_file_name_with_a_colon_is_a_file_and_not_a_url(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    with wave.open("take:1.wav", "wb") as file:
        file.setnchannels(1)
        file.setsampwidth(2)
        file.setframerate(RATE)
        file.writeframes((tone(0.1) * 32767).astype("<i2").tobytes())

    samples, rate = AudioTrack(source=Path("take:1.wav")).load()

    assert rate == RATE
    assert len(samples) == pytest.approx(0.1 * RATE, abs=1)


@pytest.mark.parametrize("suffix", [".mp4", ".webm"])
@pytest.mark.parametrize("seconds", [0.5, 5.0])
def test_the_video_sets_the_length(
    state: MjState, tmp_path: Path, suffix: str, seconds: float
) -> None:
    path = tmp_path / f"out{suffix}"
    record(
        state,
        path,
        TWO_SECONDS,
        audio=AudioTrack(source=tone(seconds), sample_rate=RATE),
    )

    audio = audio_of(path)
    assert len(audio) / RATE == pytest.approx(2.0, abs=0.05)
    assert loudness(audio, 0.1, 0.4) > 0.2
    assert (loudness(audio, 1.0, 1.9) > 0.2) == (seconds > 2)


@pytest.mark.parametrize(
    ("suffix", "chosen", "codec"),
    [
        (".mp4", None, "mp3"),
        (".mp4", "mp3", "mp3"),
        (".mp4", "aac", "aac"),
        (".webm", None, "opus"),
        (".webm", "opus", "opus"),
        (".webm", "vorbis", "vorbis"),
    ],
)
def test_the_audio_codec(
    state: MjState, tmp_path: Path, suffix: str, chosen: str | None, codec: str
) -> None:
    path = tmp_path / f"out{suffix}"
    record(
        state,
        path,
        TWO_SECONDS,
        audio=AudioTrack(source=tone(1.0), sample_rate=RATE),
        audio_codec=chosen,
    )

    probed = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "a:0",
            "-show_entries",
            "stream=codec_name",
            "-of",
            "csv=p=0",
            str(path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert probed.stdout.strip() == codec


def test_a_looped_file_fills_the_video(state: MjState, tmp_path: Path) -> None:
    clip = tmp_path / "clip.wav"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=0.5",
            str(clip),
        ],
        check=True,
    )
    path = tmp_path / "out.mp4"
    record(state, path, TWO_SECONDS, audio=AudioTrack(source=clip, loop=True, volume=4))

    assert loudness(audio_of(path), 1.5, 1.9) > 0.2


def test_a_sim_track_follows_the_frames(state: MjState, tmp_path: Path) -> None:
    """Sound from simulation time 1 to 2 plays where those frames are, slowed with the video."""
    samples = np.concatenate([np.zeros(RATE), tone(1.0), np.zeros(RATE)])
    track = AudioTrack(source=samples, sample_rate=RATE, timing="sim")
    path = tmp_path / "out.mp4"
    record(state, path, np.arange(30) / 10, audio=track, playback_speed=0.5)

    audio = audio_of(path)
    assert loudness(audio, 0.2, 1.8) < 0.05
    assert loudness(audio, 2.2, 3.8) > 0.2
    assert loudness(audio, 4.2, 5.8) < 0.05


def test_a_sim_track_leaves_out_what_was_not_filmed(
    state: MjState, tmp_path: Path
) -> None:
    samples = np.concatenate([np.zeros(RATE), tone(1.0)])
    track = AudioTrack(source=samples, sample_rate=RATE, timing="sim")
    path = tmp_path / "out.mp4"
    # the first second of simulation is never filmed, so the sound starts the video
    record(state, path, 1 + np.arange(10) / 10, audio=track)

    assert loudness(audio_of(path), 0.1, 0.9) > 0.2


def test_failed_audio_leaves_the_silent_video(state: MjState, tmp_path: Path) -> None:
    path = tmp_path / "out.mp4"
    recorder = VideoRecorder(
        path=path, camera_name=CameraName("cam"), width=64, height=48
    ).setup(state)
    recorder.capture_frame(state, [], [], [])
    recorder.audio = AudioTrack(source=tmp_path / "missing.wav")

    with pytest.raises(ValueError, match="not found"):
        recorder.save()
    recorder.close()

    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize(
    ("name", "codec", "match"),
    [
        ("out.webm", "mp3", "one of opus, vorbis"),
        ("out.mp4", "opus", "one of mp3, aac"),
        ("out.gif", "mp3", "only be added to"),
    ],
)
def test_setup_rejects_a_codec_the_video_cannot_hold(
    state: MjState,
    tmp_path: Path,
    name: str,
    codec: Literal["mp3", "opus"],
    match: str,
) -> None:
    """Checked even with no tracks yet, since they may be set after the run."""
    recorder = VideoRecorder(
        path=tmp_path / name, camera_name=CameraName("cam"), audio_codec=codec
    )
    with pytest.raises(ValueError, match=match):
        recorder.setup(state)


@pytest.mark.parametrize(
    ("name", "source", "match"),
    [
        ("out.gif", Path(__file__), "only be added to"),
        ("out.mp4", Path("missing.wav"), "not found"),
        ("out.mp4", Path(__file__), "No audio"),
    ],
)
def test_setup_rejects_audio_it_cannot_use(
    state: MjState, tmp_path: Path, name: str, source: Path, match: str
) -> None:
    recorder = VideoRecorder(
        path=tmp_path / name,
        camera_name=CameraName("cam"),
        audio=AudioTrack(source=source),
    )
    with pytest.raises(ValueError, match=match):
        recorder.setup(state)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"source": np.zeros(10)}, "sample_rate is required"),
        ({"source": Path("a.wav"), "sample_rate": RATE}, "leave it out"),
        ({"source": np.zeros(10, dtype=np.int16), "sample_rate": RATE}, "source"),
        ({"source": np.zeros((2, 10)), "sample_rate": RATE}, "source"),
        ({"source": np.zeros(0), "sample_rate": RATE}, "empty"),
        ({"source": np.array([np.nan]), "sample_rate": RATE}, "finite"),
    ],
)
def test_bad_tracks_are_rejected(kwargs: dict[str, object], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        AudioTrack.model_validate(kwargs)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("shape", [(4,), (4, 1), (4, 2)])
def test_samples_survive_a_json_round_trip(
    dtype: type[np.floating], shape: tuple[int, ...]
) -> None:
    track = AudioTrack(source=np.full(shape, 0.5, dtype=dtype), sample_rate=RATE)
    loaded = AudioTrack.model_validate_json(track.model_dump_json())

    assert isinstance(loaded.source, np.ndarray)
    assert np.array_equal(loaded.source, np.full(shape, 0.5))


def test_motor_sound_is_silent_while_still() -> None:
    motor = ActuatorMotor(name=ActuatorName("drive"), joint=JointName("hinge"))
    track = motor.motor_sound([1.0, 2.0, 2.001, 3.0], [0.0, 0.0, -5.0, 5.0])

    assert (track.timing, track.start) == ("sim", 1.0)
    assert isinstance(track.source, np.ndarray)
    assert not track.source[:RATE].any()
    assert np.abs(track.source[RATE + 100 :]).max() > 0.5


def test_motor_sound_is_a_tone_with_two_harmonics_that_rises_with_speed() -> None:
    """The tone is the pitch with its second and third harmonics at half and a quarter the level, as a straightforward sum of sines gives it, to single precision."""
    motor = ActuatorMotor(name=ActuatorName("drive"), joint=JointName("hinge"))
    times = np.linspace(0.0, 2.0, 201)
    speeds = np.linspace(0.0, 5.0, 201)
    track = motor.motor_sound(times, speeds, frequency=300.0, sample_rate=RATE)

    clock = np.arange(times[0], times[-1], 1 / RATE)
    level = np.clip(np.interp(clock, times, speeds) / 5.0, 0, 1)
    phase = 2 * np.pi * np.cumsum(300.0 * (0.2 + 0.8 * level)) / RATE
    tone = (np.sin(phase) + 0.5 * np.sin(2 * phase) + 0.25 * np.sin(3 * phase)) / 1.75

    assert isinstance(track.source, np.ndarray)
    assert track.source.dtype == np.float32
    assert np.abs(track.source - np.sqrt(level) * tone).max() < 1e-4


def test_tracks_read_together_mix_as_they_do_one_by_one() -> None:
    """Tracks that start together, play on one clock and are as long as each other are added before they are read, which must come out as reading each and adding them."""
    rng = np.random.default_rng(0)
    clip = rng.standard_normal(RATE * 2).astype(np.float32)
    tracks = [
        AudioTrack(source=clip, sample_rate=RATE, timing="sim", volume=0.5),
        AudioTrack(source=-clip * 0.5, sample_rate=RATE, timing="sim", volume=0.25),
        AudioTrack(source=clip[::-1].copy(), sample_rate=RATE, timing="sim", start=0.3),
        AudioTrack(
            source=clip[: RATE // 2], sample_rate=RATE, timing="video", loop=True
        ),
    ]
    frame_times = np.arange(60) / 30.0
    loaded = [track.load() for track in tracks]

    mixed = np.concatenate(list(_mix(tracks, loaded, frame_times, 30.0, 30.0)))

    one_by_one = np.zeros_like(mixed)
    for index, chunk in enumerate(
        _mix(tracks[:1], loaded[:1], frame_times, 30.0, 30.0)
    ):
        one_by_one[index * RATE : index * RATE + len(chunk)] += chunk
    for track, sound in zip(tracks[1:], loaded[1:], strict=True):
        for index, chunk in enumerate(_mix([track], [sound], frame_times, 30.0, 30.0)):
            one_by_one[index * RATE : index * RATE + len(chunk)] += chunk

    assert np.abs(mixed).max() > 0.1
    assert np.abs(mixed - one_by_one).max() < 1e-5


def test_motor_sound_needs_a_velocity_for_each_time() -> None:
    motor = ActuatorMotor(name=ActuatorName("drive"), joint=JointName("hinge"))
    with pytest.raises(ValueError, match="one velocity for each"):
        motor.motor_sound([0.0, 1.0], [1.0])
