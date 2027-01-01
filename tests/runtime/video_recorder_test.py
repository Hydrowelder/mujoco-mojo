# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

import shutil
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Never

import mujoco
import numpy as np
import pytest
from PIL import Image, ImageDraw

from mujoco_mojo.mj_state import MjState
from mujoco_mojo.runtime.frame_labels import LabelConfig
from mujoco_mojo.runtime.runtime_manager import RuntimeManager
from mujoco_mojo.runtime.video_recorder import VideoRecorder
from mujoco_mojo.typing import CameraName
from mujoco_mojo.utils.color import Color
from mujoco_mojo.visualization import ArrowConfig, LineConfig

HAS_FFMPEG = shutil.which("ffmpeg") is not None
CAM1 = CameraName("cam1")


def _frames_visually_equal(a: np.ndarray, b: np.ndarray) -> bool:
    """True if two frames are equal modulo the ~1px anti-aliasing jitter that GPU-backed renderers (e.g. macOS's glfw/Metal backend) can introduce between otherwise-identical draws of the same scene.

    A real overlay (arrow/line/trace) changes far more than a handful of pixels by a few intensity levels, so this tolerance won't mask an actual gating bug.
    """
    diff = np.abs(a.astype(np.int16) - b.astype(np.int16))
    return bool(diff.max() <= 4 and int((diff.max(axis=-1) > 0).sum()) <= 4)


type MjSetup = tuple[mujoco.MjModel, mujoco.MjData]


@pytest.fixture
def cam_setup() -> MjSetup:
    """A minimal scene with a named camera, for VideoRecorder tests."""
    xml = """
    <mujoco>
        <worldbody>
            <body name="body1" pos="0 0 0">
                <geom name="geom1" type="sphere" size="0.1" rgba="1 0 0 1"/>
                <camera name="cam1" pos="0 -2 0" euler="90 0 0"/>
            </body>
        </worldbody>
    </mujoco>
    """
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return model, data


@pytest.fixture
def state(cam_setup: MjSetup) -> MjState:
    model, data = cam_setup
    return MjState(model, data)


@pytest.fixture
def recorder(tmp_path: Path, state: MjState) -> Iterator[VideoRecorder]:
    # .gif buffers frames instead of streaming to ffmpeg, so these generic
    # logic tests don't need ffmpeg installed; the actual ffmpeg-streaming
    # path is covered separately by TestSaveEncodesRealVideo.
    rec = VideoRecorder(
        path=tmp_path / "out.gif",
        camera_name=CAM1,
        width=64,
        height=48,
        frame_rate=10,
    ).setup(state)
    yield rec
    rec.close()


class TestSetupValidation:
    def test_raises_on_unknown_camera(self, state: MjState) -> None:
        rec = VideoRecorder(
            path=Path("unused.mp4"),
            camera_name=CameraName("does_not_exist"),
            width=64,
            height=48,
        )
        with pytest.raises(ValueError, match="does not exist"):
            rec.setup(state)

    def test_raises_on_oversized_render(self, state: MjState) -> None:
        rec = VideoRecorder(
            path=Path("unused.mp4"), camera_name=CAM1, width=10_000, height=10_000
        )
        with pytest.raises(ValueError, match="exceeds"):
            rec.setup(state)

    def test_raises_on_out_of_range_encode_speed(self, state: MjState) -> None:
        rec = VideoRecorder(
            path=Path("unused.mp4"),
            camera_name=CAM1,
            width=64,
            height=48,
            encode_speed=9,
        )
        with pytest.raises(ValueError, match="encode_speed"):
            rec.setup(state)

    def test_raises_on_negative_quality(self, state: MjState) -> None:
        rec = VideoRecorder(
            path=Path("unused.mp4"), camera_name=CAM1, width=64, height=48, quality=-1
        )
        with pytest.raises(ValueError, match="quality"):
            rec.setup(state)

    def test_raises_when_ffmpeg_missing_for_streamed_format(
        self, state: MjState, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr("shutil.which", lambda name: None)
        rec = VideoRecorder(
            path=Path("unused.mp4"), camera_name=CAM1, width=64, height=48
        )
        with pytest.raises(RuntimeError, match="ffmpeg was not found"):
            rec.setup(state)

    def test_does_not_require_ffmpeg_for_gif(
        self, state: MjState, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr("shutil.which", lambda name: None)
        rec = VideoRecorder(
            path=tmp_path / "out.gif", camera_name=CAM1, width=64, height=48
        ).setup(state)
        rec.close()


class TestIsDueAndCaptureFrame:
    def test_is_due_true_immediately(
        self, recorder: VideoRecorder, state: MjState
    ) -> None:
        assert recorder.is_due(state) is True

    def test_is_due_respects_fps_decimation(
        self, recorder: VideoRecorder, state: MjState
    ) -> None:
        recorder.capture_frame(state, [], [], [])  # advances _next_record_time to 0.1
        state.data.time = 0.05
        assert recorder.is_due(state) is False

    def test_is_due_respects_recording_trigger(
        self, state: MjState, tmp_path: Path
    ) -> None:
        rec = VideoRecorder(
            path=tmp_path / "out.gif",
            camera_name=CAM1,
            width=64,
            height=48,
            recording_trigger=lambda s: False,
        ).setup(state)
        assert rec.is_due(state) is False
        rec.close()

    def test_is_due_respects_max_frames(
        self, recorder: VideoRecorder, state: MjState
    ) -> None:
        recorder.max_frames = 1
        recorder.capture_frame(state, [], [], [])
        state.data.time = (
            10.0  # past the frame rate gate too, so only max_frames can block it
        )
        assert recorder.is_due(state) is False

    def test_capture_frame_decimates_by_fps(
        self, recorder: VideoRecorder, state: MjState
    ) -> None:
        for i in range(5):
            state.data.time = i * 0.01  # frame_rate=10 -> only t=0 is due among these
            recorder.capture_frame(state, [], [], [])
        assert recorder._frame_count == 1

    def test_trigger_turning_on_late_does_not_burst_frames(
        self, state: MjState, tmp_path: Path
    ) -> None:
        rec = VideoRecorder(
            path=tmp_path / "out.gif",
            camera_name=CAM1,
            width=64,
            height=48,
            frame_rate=10,
            recording_trigger=lambda s: s.data.time >= 1.0,
        ).setup(state)
        for i in range(151):  # 1.5 s in steps of 0.01 s
            state.data.time = i * 0.01
            rec.capture_frame(state, [], [], [])
        rec.close()
        # about 6 frames fit in 1.0 s to 1.5 s at a frame rate of 10; the time before the trigger must not come back as a burst
        assert rec._frame_count <= 7

    def test_capture_frame_warns_once_at_max_frames(
        self, recorder: VideoRecorder, state: MjState, caplog: pytest.LogCaptureFixture
    ) -> None:
        recorder.max_frames = 1
        recorder.capture_frame(state, [], [], [])
        with caplog.at_level("WARNING"):
            state.data.time = 1.0
            recorder.capture_frame(state, [], [], [])
            state.data.time = 2.0
            recorder.capture_frame(state, [], [], [])
        warnings = [r for r in caplog.records if "max_frames" in r.message]
        assert len(warnings) == 1
        assert recorder._frame_count == 1


class TestUnregister:
    def test_unregistered_recorder_captures_and_saves_nothing(
        self, state: MjState, tmp_path: Path
    ) -> None:
        mgr = RuntimeManager()
        rec = (
            VideoRecorder(
                path=tmp_path / "out.gif",
                camera_name=CAM1,
                width=64,
                height=48,
                frame_rate=10,
            )
            .setup(state)
            .register_to_rm(mgr)
        )

        rec.unregister_from_rm(mgr)
        mgr.step(state)
        mgr.save_recordings()

        assert mgr.video_recorders == []
        assert rec.frame_count == 0
        assert not (tmp_path / "out.gif").exists()


class TestRenderFrameOverlayGating:
    """Each `show_*` flag should gate its matching `custom_*` overlay independently."""

    def test_arrows_only_drawn_when_show_loads(
        self, recorder: VideoRecorder, state: MjState
    ) -> None:
        arrow = ArrowConfig(
            # MuJoCo scales arrow length by `force_map / meanmass`, so a unit
            # vector here would render at a sub-pixel fraction of a meter
            pos=np.zeros(3),
            vec=np.array([1000.0, 0.0, 0.0]),
            color=Color.AMBER_500.rgba,
            is_torque=False,
        )
        baseline = recorder._render_frame(state, [], [], [])
        disabled = recorder._render_frame(state, [arrow], [], [])
        assert _frames_visually_equal(baseline, disabled)

        recorder.show_loads = True
        enabled = recorder._render_frame(state, [arrow], [], [])
        assert not np.array_equal(baseline, enabled)

    def test_lines_only_drawn_when_show_proximities(
        self, recorder: VideoRecorder, state: MjState
    ) -> None:
        line = LineConfig(
            pos1=np.array([-0.5, 0.0, 0.0]),
            pos2=np.array([0.5, 0.0, 0.0]),
            color=Color.WHITE.rgba,
            width=0.05,
        )
        baseline = recorder._render_frame(state, [], [], [])
        disabled = recorder._render_frame(state, [], [line], [])
        assert _frames_visually_equal(baseline, disabled)

        recorder.show_proximities = True
        enabled = recorder._render_frame(state, [], [line], [])
        assert not np.array_equal(baseline, enabled)

    def test_traces_only_drawn_when_show_traces(
        self, recorder: VideoRecorder, state: MjState
    ) -> None:
        trace = LineConfig(
            pos1=np.array([-0.5, 0.0, 0.0]),
            pos2=np.array([0.5, 0.0, 0.0]),
            color=Color.VIOLET_500.rgba,
            width=0.05,
        )
        baseline = recorder._render_frame(state, [], [], [])
        disabled = recorder._render_frame(state, [], [], [trace])
        assert _frames_visually_equal(baseline, disabled)

        recorder.show_traces = True
        enabled = recorder._render_frame(state, [], [], [trace])
        assert not np.array_equal(baseline, enabled)


class TestRenderFrameLabels:
    def test_a_single_label_or_a_list_is_drawn(
        self, recorder: VideoRecorder, state: MjState
    ) -> None:
        baseline = recorder._render_frame(state, [], [], [])
        label = LabelConfig(text="A")
        for returned in (label, [label]):
            recorder.frame_label = lambda s, returned=returned: returned
            result = recorder._render_frame(state, [], [], [])
            assert not _frames_visually_equal(baseline, result)

    def test_unknown_label_key_warns_once(
        self, recorder: VideoRecorder, state: MjState, caplog: pytest.LogCaptureFixture
    ) -> None:
        label: Any = {"text": "A", "colour": Color.RED_500.rgba}
        recorder.frame_label = lambda s: label
        with caplog.at_level("WARNING"):
            recorder._render_frame(state, [], [], [])
            recorder._render_frame(state, [], [], [])
        assert len([r for r in caplog.records if "colour" in r.message]) == 1

    def test_overlay_draws_on_the_frame(
        self, recorder: VideoRecorder, state: MjState
    ) -> None:
        def overlay(state: MjState, image: Image.Image) -> None:
            ImageDraw.Draw(image).rectangle((0, 0, 3, 3), fill=(1, 2, 3))

        recorder.frame_overlay = overlay
        result = recorder._render_frame(state, [], [], [])
        assert tuple(result[0, 0]) == (1, 2, 3)

    def test_follows_an_object_with_a_position(
        self, recorder: VideoRecorder, state: MjState
    ) -> None:
        @dataclass
        class Target:
            pos: np.ndarray

            def rt_pos(self, state: MjState) -> np.ndarray:
                return self.pos

        def labeled(x: float) -> np.ndarray:
            recorder.frame_label = lambda s: {
                "text": "o",
                "follow": Target(np.array((x, 0.0, 0.0))),
                "background_color": Color.BLUE_500.rgba,
            }
            return recorder._render_frame(state, [], [], [])

        blue = tuple(round(c * 255) for c in Color.BLUE_500.rgba[:3])
        columns = [
            np.nonzero((labeled(x) == blue).all(axis=-1))[1].mean() for x in (-0.3, 0.3)
        ]
        assert columns[0] < 32 < columns[1]


class TestProjection:
    """`project_to_pixel` must agree with where MuJoCo actually renders a point."""

    @pytest.mark.parametrize(
        "camera",
        [
            "",
            'projection="orthographic" fovy="2"',
            'resolution="160 120" sensorsize="0.016 0.012" focal="0.012 0.012" principal="0.002 0.001"',
        ],
        ids=["perspective", "orthographic", "intrinsics"],
    )
    def test_matches_the_render(self, tmp_path: Path, camera: str) -> None:
        point = np.array((0.35, 0.1, 0.25))
        model = mujoco.MjModel.from_xml_string(f"""
            <mujoco>
                <asset><material name="glow" rgba="1 0 0 1" emission="1"/></asset>
                <worldbody>
                    <geom type="sphere" pos="0.35 0.1 0.25" size="0.04" material="glow"/>
                    <camera name="cam1" pos="0.1 -2 0.05" xyaxes="1 0 0 0 0 1" {camera}/>
                </worldbody>
            </mujoco>
        """)
        state = MjState(model, mujoco.MjData(model))
        mujoco.mj_forward(state.model, state.data)
        rec = VideoRecorder(
            path=tmp_path / "out.gif", camera_name=CAM1, width=160, height=120
        ).setup(state)
        try:
            frame = rec._render_frame(state, [], [], [])
            pixel = rec._target_pixel(state, point)
        finally:
            rec.close()

        rows, cols = np.nonzero(frame[..., 0] > 128)
        assert pixel is not None
        assert pixel[0] == pytest.approx(cols.mean() + 0.5, abs=1.5)
        assert pixel[1] == pytest.approx(rows.mean() + 0.5, abs=1.5)

    def test_a_point_behind_the_camera_has_no_pixel(
        self, recorder: VideoRecorder, state: MjState
    ) -> None:
        recorder._render_frame(state, [], [], [])
        assert recorder._target_pixel(state, np.array((0.0, -5.0, 0.0))) is None


@pytest.mark.skipif(not HAS_FFMPEG, reason="ffmpeg not available")
class TestSaveEncodesRealVideo:
    """Exercises the actual mediapy/ffmpeg/PIL encoding paths: the same code path that broke when numpy 2.5.0 shipped without mediapy support."""

    @pytest.mark.parametrize("suffix", [".mp4", ".webm", ".webp", ".gif"])
    def test_save_writes_a_readable_video(
        self, tmp_path: Path, state: MjState, suffix: str
    ) -> None:
        rec = VideoRecorder(
            path=tmp_path / f"out{suffix}",
            camera_name=CAM1,
            width=64,
            height=48,
            frame_rate=10,
            # burn the frame index into each frame so they're pixel-distinct --
            # the scene itself is static, and PIL's GIF encoder collapses
            # consecutive identical frames into a single frame
            frame_label=lambda s: {"text": f"t={s.data.time:.2f}"},
        ).setup(state)
        try:
            for i in range(3):
                state.data.time = i / rec.frame_rate
                rec.capture_frame(state, [], [], [])
            rec.save()

            assert rec.path.exists()
            assert rec.path.stat().st_size > 0

            if suffix == ".gif":
                with Image.open(rec.path) as img:
                    assert getattr(img, "n_frames", 1) == 3
                # .gif has no incremental encoder, so frames stay buffered until save
                assert len(rec._frames) == 3
            elif suffix == ".webp":
                with Image.open(rec.path) as img:
                    assert getattr(img, "n_frames", 1) == 3
                    # loops forever, like a gif
                    assert img.info["loop"] == 0
                assert len(rec._frames) == 0
            else:
                import mediapy as media

                frames = media.read_video(str(rec.path))
                assert len(frames) == 3
                # .mp4/.webm are piped to ffmpeg as captured, never buffered
                assert len(rec._frames) == 0
        finally:
            rec.close()

    def test_save_is_a_no_op_with_no_frames(
        self, tmp_path: Path, state: MjState
    ) -> None:
        rec = VideoRecorder(
            path=tmp_path / "empty.mp4", camera_name=CAM1, width=64, height=48
        ).setup(state)
        rec.save()
        assert not rec.path.exists()
        rec.close()

    def test_close_kills_unfinished_encoder(
        self, tmp_path: Path, state: MjState
    ) -> None:
        """If `save` is never called, `close` must not leave a hung ffmpeg process behind."""
        rec = VideoRecorder(
            path=tmp_path / "out.mp4",
            camera_name=CAM1,
            width=64,
            height=48,
            frame_rate=10,
        ).setup(state)
        rec.capture_frame(state, [], [], [])
        proc = rec._encoder_proc
        assert proc is not None
        assert proc.poll() is None  # still running, waiting on stdin

        rec.close()
        assert proc.poll() is not None  # killed, not left hanging


class TestEncoderMissingFfmpeg:
    def test_missing_ffmpeg_raises_clear_error(
        self, tmp_path: Path, state: MjState, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def raise_not_found(*args: Any, **kwargs: Any) -> Never:
            raise FileNotFoundError("ffmpeg")

        # Pretend ffmpeg is on PATH so setup()'s eager check passes, letting
        # the FileNotFoundError surface from the Popen call in _open_encoder instead.
        monkeypatch.setattr("shutil.which", lambda name: "/usr/bin/ffmpeg")
        monkeypatch.setattr("subprocess.Popen", raise_not_found)

        rec = VideoRecorder(
            path=tmp_path / "out.mp4", camera_name=CAM1, width=64, height=48
        ).setup(state)
        try:
            with pytest.raises(RuntimeError, match="ffmpeg was not found"):
                rec.capture_frame(state, [], [], [])
        finally:
            rec.close()


class TestEncoderCodecArgs:
    """Verifies `quality`/`encode_speed` reach the ffmpeg command line, without spawning a real process."""

    @pytest.fixture
    def captured_argv(self, monkeypatch: pytest.MonkeyPatch) -> list[Any]:
        calls = []

        class FakeStdin:
            def write(self, data: bytes) -> None:
                pass

        class FakeProc:
            stdin = FakeStdin()
            returncode = 0

            def poll(self) -> int:
                return 0

        def fake_popen(argv: list[str], **kwargs: Any) -> FakeProc:
            calls.append(argv)
            return FakeProc()

        # Pretend ffmpeg is on PATH so setup()'s eager check passes regardless
        # of whether ffmpeg is actually installed in this environment.
        monkeypatch.setattr("shutil.which", lambda name: "/usr/bin/ffmpeg")
        monkeypatch.setattr("subprocess.Popen", fake_popen)
        return calls

    def test_mp4_uses_default_crf_and_preset(
        self, tmp_path: Path, state: MjState, captured_argv: list[Any]
    ) -> None:
        rec = VideoRecorder(
            path=tmp_path / "out.mp4", camera_name=CAM1, width=64, height=48
        ).setup(state)
        rec.capture_frame(state, [], [], [])
        rec.close()
        argv = captured_argv[0]
        assert "-crf" in argv and argv[argv.index("-crf") + 1] == "23"
        assert "-preset" in argv and argv[argv.index("-preset") + 1] == "fast"

    def test_mp4_quality_and_encode_speed_overrides(
        self, tmp_path: Path, state: MjState, captured_argv: list[Any]
    ) -> None:
        rec = VideoRecorder(
            path=tmp_path / "out.mp4",
            camera_name=CAM1,
            width=64,
            height=48,
            quality=18,
            encode_speed=0,
        ).setup(state)
        rec.capture_frame(state, [], [], [])
        rec.close()
        argv = captured_argv[0]
        assert argv[argv.index("-crf") + 1] == "18"
        assert argv[argv.index("-preset") + 1] == "veryslow"

    def test_webm_quality_and_encode_speed_overrides(
        self, tmp_path: Path, state: MjState, captured_argv: list[Any]
    ) -> None:
        rec = VideoRecorder(
            path=tmp_path / "out.webm",
            camera_name=CAM1,
            width=64,
            height=48,
            quality=15,
            encode_speed=8,
        ).setup(state)
        rec.capture_frame(state, [], [], [])
        rec.close()
        argv = captured_argv[0]
        assert argv[argv.index("-crf") + 1] == "15"
        assert argv[argv.index("-cpu-used") + 1] == "8"


class TestSnapshot:
    # the formats the docstring of `snapshot` names
    @pytest.mark.parametrize(
        ("name", "written"),
        [
            ("snap.png", "PNG"),
            ("snap.jpg", "JPEG"),
            ("snap.webp", "WEBP"),
            ("snap.avif", "AVIF"),
            ("snap.gif", "GIF"),
            ("snap.bmp", "BMP"),
            ("snap.tif", "TIFF"),
        ],
    )
    def test_snapshot_writes_the_format_of_the_extension(
        self,
        recorder: VideoRecorder,
        state: MjState,
        tmp_path: Path,
        name: str,
        written: str,
    ) -> None:
        snap_path = tmp_path / name
        recorder.snapshot(state, snap_path)
        with Image.open(snap_path) as img:
            assert img.format == written
            assert img.size == (64, 48)

    def test_a_lossless_webp_keeps_every_pixel(
        self, recorder: VideoRecorder, state: MjState, tmp_path: Path
    ) -> None:
        recorder.snapshot(state, tmp_path / "snap.png")
        recorder.snapshot(state, tmp_path / "snap.webp", lossless=True)

        with (
            Image.open(tmp_path / "snap.png") as png,
            Image.open(tmp_path / "snap.webp") as webp,
        ):
            assert np.array_equal(np.asarray(png), np.asarray(webp.convert("RGB")))

    @pytest.mark.parametrize("name", ["snap.jpg", "snap.webp", "snap.avif"])
    def test_a_lower_image_quality_gives_a_smaller_file(
        self, recorder: VideoRecorder, state: MjState, tmp_path: Path, name: str
    ) -> None:
        recorder.snapshot(state, tmp_path / f"low_{name}", image_quality=5)
        recorder.snapshot(state, tmp_path / f"high_{name}", image_quality=100)

        assert (tmp_path / f"low_{name}").stat().st_size < (
            tmp_path / f"high_{name}"
        ).stat().st_size

    @pytest.mark.parametrize("image_quality", [-1, 101])
    def test_an_image_quality_out_of_range_is_refused(
        self,
        recorder: VideoRecorder,
        state: MjState,
        tmp_path: Path,
        image_quality: int,
    ) -> None:
        with pytest.raises(ValueError, match="between 0 and 100"):
            recorder.snapshot(state, tmp_path / "snap.jpg", image_quality=image_quality)
