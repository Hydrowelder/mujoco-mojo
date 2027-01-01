# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""Recording a simulation to video."""

from __future__ import annotations

import shutil
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Self

import mujoco
import numpy as np

from mujoco_mojo.mj_state import MjState
from mujoco_mojo.runtime.audio_track import (
    AudioCodec,
    AudioTrack,
    add_audio,
    resolve_codec,
)
from mujoco_mojo.runtime.frame_labels import (
    LabelAnchor,
    LabelConfig,
    LabelJustify,
    draw_labels,
    project_to_pixel,
)
from mujoco_mojo.typing import CameraName, Vec3
from mujoco_mojo.utils.log import get_logger
from mujoco_mojo.utils.utils import ffmpeg_file, find_program
from mujoco_mojo.visualization import ArrowConfig, LineConfig, Traceable

if TYPE_CHECKING:
    import subprocess

    from PIL import Image

    from mujoco_mojo.runtime.runtime_manager import RuntimeManager

logger = get_logger(__name__)

__all__ = ["LabelAnchor", "LabelConfig", "LabelJustify", "VideoRecorder"]


STREAMED_VIDEO_FORMAT = {".mp4", ".webm", ".webp"}
"""Formats encoded incrementally by piping frames to ffmpeg as they're captured, instead of buffering them in memory."""

_X264_PRESETS = (
    "veryslow",
    "slower",
    "slow",
    "medium",
    "fast",
    "faster",
    "veryfast",
    "superfast",
    "ultrafast",
)
"""x264 `-preset` names indexed by `VideoRecorder.encode_speed` (0=slowest/best, 8=fastest/worst), mirroring libvpx-vp9's `-cpu-used` scale so `.mp4`/`.webm` share one knob."""


@dataclass
class VideoRecorder:
    """Records a MuJoCo simulation to a video file.

    Frames are captured at a fixed rate (`frame_rate`) relative to simulation time, not wall-clock time, so the output plays back at the exact rate specified regardless of how fast the simulation runs. The recorder skips `capture_frame` calls that fall between the interval boundaries, which prevents duplicate frames when the physics step is finer than 1/frame_rate.

    Typical usage inside a runtime function, within a `with runtime_manager as rm:` block::

        recorder = VideoRecorder(
            path=model.trial_dir / "camera.mp4",
            camera_name="top_view",
            frame_rate=30,
            width=1280,
            height=720,
        ).setup(mj_model).register_to_rm()

    `register_to_rm` wires the recorder into the `RuntimeManager` so that `capture_frame` is called automatically on every physics step and `save` is called when the simulation finishes. If no `runtime_manager` is passed, it registers to the `RuntimeManager` of the active `with` block.

    Supported output formats (determined by the `path` extension):

    - `.mp4`: H.264 via ffmpeg; widest browser and player compatibility.
    - `.webm`: VP9 via ffmpeg; smaller files, fully seekable in the Dojo viewer. Requires ffmpeg with libvpx-vp9 support.
    - `.webp`: animated WebP via ffmpeg; loops like a GIF, in full color. No audio, and the Dojo converts it to scrub it. Requires ffmpeg with libwebp support.
    - `.gif`: via PIL; no audio, loops automatically; large file size, not seekable.

    `.mp4`, `.webm`, and `.webp` frames are piped to ffmpeg as they're captured rather than buffered in memory, so recording length isn't limited by available RAM. `.gif` (and any other extension, which falls back to mediapy) still buffers every frame until `save` is called. `quality` and `encode_speed` tune the ffmpeg encoder for `.mp4`/`.webm`; both have no effect on `.webp` or `.gif`.

    Visual overlays (contact forces, net forces, custom arrows/lines) are controlled by the `show_*` flags and the `show_loads` flag passed to `capture_frame`.

    `playback_speed` scales the frame rate of the saved video relative to `frame_rate`: 0.5 plays back in slow motion, 1 is real time, and 2 plays back at double speed. It does not change how many frames are captured per unit of simulation time, only how quickly they are played back. The saved video plays at `frame_rate * playback_speed` frames per second, so it reads one unit of simulation time as one second.

    `recording_trigger` is a function of the current `MjState` that gates whether a due frame is actually captured, e.g. `lambda state: 5.0 <= state.data.time <= 10.0` to only record a window of the simulation.

    `frame_label`, if set, is called with the current `MjState` and the returned `LabelConfig`, or list of them, is burned into the frame. Where a label goes, what it follows and how it looks are all set per label and per frame. A list is drawn in order, so a later label covers an earlier one where they overlap. `frame_overlay` can then draw anything else on the frame.

    `max_frames` caps the number of frames held in memory; once reached, further `capture_frame` calls are silently ignored (with a one-time warning).

    `audio` adds one `AudioTrack`, or a list of them mixed together, to a `.mp4` or `.webm` when it is saved, so it can be set at any time before then.

    Call `close` once `save` has finished to release the renderer's GL context.
    """

    path: Path
    """Output file path. The extension determines the container and video codec."""

    camera_name: CameraName
    """Name of the MuJoCo camera to render from (must exist in the model)."""

    show_loads: bool = False
    """Whether to render custom arrow overlays (passed via `custom_arrows` in `capture_frame`)."""

    show_net_force: bool = False
    """Whether to render net force visualizations (`mjVIS_PERTFORCE`)."""

    show_contacts: bool = False
    """Whether to render contact force visualizations (`mjVIS_CONTACTFORCE`)."""

    show_proximities: bool = False
    """Whether to render custom line overlays (passed via `custom_lines` in `capture_frame`)."""

    show_traces: bool = False
    """Whether to render `Tracer` trails (passed via `custom_traces` in `capture_frame`)."""

    frame_rate: float = 30
    """Frames to capture per unit of simulation time, in whatever time unit the model uses. Frames are sampled every `1/frame_rate` units of simulation time."""

    playback_speed: float = 1.0
    """Target for playback speed. If using 0.5 the video will record in "slow motion", 2 will record as occurring twice as fast."""

    width: int = 640
    """Render width in pixels."""

    height: int = 480
    """Render height in pixels."""

    recording_trigger: Callable[[MjState], bool] = lambda state: True
    """Function evaluated against the current `MjState` on every step. Frames are only captured while it returns `True`."""

    frame_label: Callable[[MjState], LabelConfig | list[LabelConfig]] | None = None
    """Optional function returning a `LabelConfig`, or a list of them drawn in order, to burn into each captured frame, e.g. `lambda state: {"text": f"t={state.data.time:.2f}s"}`."""

    frame_overlay: Callable[[MjState, Image.Image], None] | None = None
    """Optional function that draws anything else on each captured frame. It is given the state and the frame as a PIL image, labels already on it, to change in place, e.g. to paste a logo."""

    max_frames: int | None = None
    """Optional cap on the number of frames captured. Once reached, further `capture_frame` calls are ignored. For `.gif` and other buffered formats this also bounds memory use; `.mp4`, `.webm`, and `.webp` are encoded as they're captured, so it mostly bounds recording length for those."""

    quality: int | None = None
    """Override for ffmpeg's `-crf` (constant rate factor) on `.mp4`/`.webm`: lower means higher quality and a larger file. Defaults to a codec-specific value (`23` for `.mp4`/libx264, `33` for `.webm`/libvpx-vp9) when unset. Useful range is roughly `18`-`32`; has no effect on `.webp` or `.gif`."""

    encode_speed: int | None = None
    """Override for the `.mp4`/`.webm` encoder's speed-vs-compression trade-off, on a `0`-`8` scale where `0` is slowest/best compression and `8` is fastest/worst (passed straight through as `-cpu-used` for `.webm`; mapped to an x264 `-preset` name for `.mp4`). Defaults to a codec-specific value (`4` for `.mp4`, `2` for `.webm`) when unset. Has no effect on `.webp` or `.gif`."""

    audio: AudioTrack | list[AudioTrack] | None = None
    """Optional sound for a `.mp4` or `.webm`: an `AudioTrack`, or a list of them mixed together. Added by `save`."""

    audio_codec: AudioCodec | None = None
    """How `audio` is encoded: `"mp3"` or `"aac"` for `.mp4`, and `"opus"` or `"vorbis"` for `.webm`. Defaults to `"mp3"` and `"opus"` when unset. VS Code's video preview cannot play `"aac"`."""

    _frames: list[np.ndarray] = field(default_factory=list)
    """Buffered frames awaiting encoding. Only populated for formats outside `STREAMED_VIDEO_FORMAT` (e.g. `.gif`), since those formats can't be written incrementally."""

    _renderer: mujoco.Renderer = field(init=False)
    """The offscreen renderer, created by `setup`."""

    _vopt: mujoco.MjvOption = field(default_factory=mujoco.MjvOption, init=False)
    """Visualization flags the scene is rendered with."""

    _next_record_time: float = field(default=0.0, init=False)
    """Simulation time at which the next frame is due."""

    _max_frames_warned: bool = field(default=False, init=False)
    """Whether reaching `max_frames` has been logged."""

    _frame_count: int = field(default=0, init=False)
    """Number of frames captured. See `frame_count`."""

    _frame_times: list[float] = field(default_factory=list, init=False)
    """Simulation time of each captured frame, which `"sim"` audio tracks follow."""

    _encoder_proc: subprocess.Popen[bytes] | None = field(default=None, init=False)
    """The ffmpeg process that frames are piped to, if one is running."""

    _encode_size: tuple[int, int] = field(default=(0, 0), init=False)
    """Even-rounded `(width, height)` fed to ffmpeg; set once the encoder opens."""

    _warned_label_keys: set[str] = field(default_factory=set, init=False)
    """Unknown label keys that have already been warned about."""

    @property
    def frame_count(self) -> int:
        """Number of frames captured so far via `capture_frame`."""
        return self._frame_count

    @property
    def _output_fps(self) -> float:
        """Frame rate of the saved video, after applying `playback_speed` to `frame_rate`."""
        return self.frame_rate * self.playback_speed

    @property
    def _audio_tracks(self) -> list[AudioTrack]:
        if self.audio is None:
            return []
        return self.audio if isinstance(self.audio, list) else [self.audio]

    def _validate(self, state: MjState) -> None:
        """Checks settings against the model before allocating any GL resources, so failures are raised here rather than as a confusing error deep in the simulation loop."""
        offwidth = state.model.vis.global_.offwidth
        offheight = state.model.vis.global_.offheight
        if self.width > offwidth or self.height > offheight:
            msg = (
                f"Requested render size ({self.width}w x {self.height}h) exceeds the model's offscreen "
                f"buffer size ({offwidth}w x {offheight}h). Increase offwidth/offheight in the model's "
                f"`mojo.Visual(global_=mojo.VisualGlobal(offwidth={self.width}, offheight={self.height}))` element, or reduce the recorder's width/height."
            )
            logger.error(msg)
            raise ValueError(msg)

        if (
            mujoco.mj_name2id(
                state.model, mujoco.mjtObj.mjOBJ_CAMERA.value, self.camera_name
            )
            == -1
        ):
            msg = f'Camera "{self.camera_name}" does not exist in the model.'
            logger.error(msg)
            raise ValueError(msg)

        if self.encode_speed is not None and not (0 <= self.encode_speed <= 8):
            msg = f"encode_speed must be between 0 and 8 (got {self.encode_speed})."
            logger.error(msg)
            raise ValueError(msg)

        if self.quality is not None and self.quality < 0:
            msg = f"quality must be non-negative (got {self.quality})."
            logger.error(msg)
            raise ValueError(msg)

        if self.path.suffix.lower() in STREAMED_VIDEO_FORMAT and not shutil.which(
            "ffmpeg"
        ):
            msg = (
                "ffmpeg was not found on PATH. Install ffmpeg to record "
                f"{self.path.name}, or use a .gif path instead."
            )
            logger.error(msg)
            raise RuntimeError(msg)

        # checked now too, so bad audio is not found only after a long run. the codec is checked even without tracks, since they may be set later
        if self._audio_tracks or self.audio_codec is not None:
            resolve_codec(self.path, self.audio_codec)
        for track in self._audio_tracks:
            track.check_source()

    def setup(self, state: MjState) -> Self:
        """Initializes the MuJoCo renderer for this model. Must be called before the simulation loop."""
        self._validate(state)

        try:
            self._renderer = mujoco.Renderer(
                model=state.model, height=self.height, width=self.width
            )
        except Exception as e:
            msg = "Failed to initialize the MuJoCo Renderer. If on a server, try setting 'export MUJOCO_GL=egl' in your terminal."
            logger.error(msg)
            raise RuntimeError(msg) from e

        # initialize the vopt with defaults
        mujoco.mjv_defaultOption(self._vopt)

        # whether or not to show debug graphics
        self._vopt.flags[mujoco.mjtVisFlag.mjVIS_PERTFORCE] = int(self.show_net_force)
        self._vopt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTFORCE] = int(self.show_contacts)
        return self

    def _render_frame(
        self,
        state: MjState,
        custom_arrows: list[ArrowConfig],
        custom_lines: list[LineConfig],
        custom_traces: list[LineConfig],
    ) -> np.ndarray:
        """Updates the scene for the current state and renders it to an image array."""
        self._renderer.update_scene(
            data=state.data,
            camera=self.camera_name,
            scene_option=self._vopt,
        )

        if custom_arrows and self.show_loads:
            for arrow in custom_arrows:
                arrow.draw_in_scene(state.model, self._renderer.scene)

        if custom_lines and self.show_proximities:
            for line in custom_lines:
                line.draw_in_scene(self._renderer.scene)

        if custom_traces and self.show_traces:
            for line in custom_traces:
                line.draw_in_scene(self._renderer.scene)

        frame = self._renderer.render()

        if self.frame_label is not None:
            returned = self.frame_label(state)
            labels = returned if isinstance(returned, list) else [returned]
            self._warn_unknown_label_keys(labels)
            frame = draw_labels(
                frame, labels, lambda target: self._target_pixel(state, target)
            )

        if self.frame_overlay is not None:
            from PIL import Image

            image = Image.fromarray(frame)
            self.frame_overlay(state, image)
            frame = np.asarray(image)

        return frame

    def _warn_unknown_label_keys(self, labels: list[LabelConfig]) -> None:
        """Warns once about each key that is not part of `LabelConfig`, since it has no effect."""
        keys = {key for label in labels for key in label}
        unknown = keys - LabelConfig.__annotations__.keys() - self._warned_label_keys
        if unknown:
            logger.warning(
                f"VideoRecorder for {self.path} ignores unknown label key(s): {', '.join(sorted(unknown))}. LabelConfig lists the keys it takes."
            )
            self._warned_label_keys |= unknown

    def _target_pixel(
        self, state: MjState, target: Traceable | Vec3
    ) -> tuple[float, float] | None:
        """The pixel of the last updated scene that a label's `follow` target is at, or `None` when it is behind the camera."""
        point = target.rt_pos(state) if isinstance(target, Traceable) else target
        return project_to_pixel(
            self._renderer.scene.camera, point, self.width, self.height
        )

    def is_due(self, state: MjState) -> bool:
        """Returns whether `capture_frame` would actually capture a frame for `state` right now, without any side effects. Lets callers skip expensive work (e.g. building `custom_traces`) that would otherwise go unused on the steps between frames."""
        if state.data.time < self._next_record_time:
            return False
        if not self.recording_trigger(state):
            return False
        if self.max_frames is not None and self._frame_count >= self.max_frames:
            return False
        return True

    def capture_frame(
        self,
        state: MjState,
        custom_arrows: list[ArrowConfig],
        custom_lines: list[LineConfig],
        custom_traces: list[LineConfig],
    ) -> None:
        """Captures the current state as a video frame."""
        if state.data.time < self._next_record_time:
            return

        if not self.recording_trigger(state):
            # while not recording, keep the schedule up with the clock, so the frames the trigger skipped are not owed back as a burst
            self._next_record_time = state.data.time
            return

        if self.max_frames is not None and self._frame_count >= self.max_frames:
            if not self._max_frames_warned:
                logger.warning(
                    f"VideoRecorder for {self.path} reached max_frames={self.max_frames}; "
                    "no further frames will be captured."
                )
                self._max_frames_warned = True
            return

        frame = self._render_frame(state, custom_arrows, custom_lines, custom_traces)

        if self.path.suffix.lower() in STREAMED_VIDEO_FORMAT:
            if self._encoder_proc is None:
                self._open_encoder()
            w, h = self._encode_size
            if self._encoder_proc is None or self._encoder_proc.stdin is None:
                raise RuntimeError("The video encoder is not running")
            self._encoder_proc.stdin.write(frame[:h, :w].tobytes())
        else:
            self._frames.append(frame)

        # the scheduled time keeps audio slices contiguous, unless the schedule has fallen behind the clock
        on_schedule = (
            state.data.time - self._next_record_time <= state.model.opt.timestep
        )
        self._frame_times.append(
            self._next_record_time if on_schedule else float(state.data.time)
        )

        # increment the clock for the next frame
        self._frame_count += 1
        self._next_record_time += 1 / self.frame_rate

    def snapshot(
        self,
        state: MjState,
        path: Path,
        custom_arrows: list[ArrowConfig] | None = None,
        custom_lines: list[LineConfig] | None = None,
        custom_traces: list[LineConfig] | None = None,
        *,
        image_quality: int | None = None,
        lossless: bool = False,
    ) -> None:
        """Renders the current state and saves it as a single image to `path`, regardless of `recording_trigger` or `frame_rate` timing.

        The extension of `path` picks the format, from those Pillow can write. `.png`, `.bmp` and `.tif` keep every pixel. `.jpg`, `.webp` and `.avif` are smaller but lossy, and `.gif` is cut to 256 colors.

        Args:
            state: The state to render.
            path: Where to write the image.
            custom_arrows: Arrows to draw, shown only with `show_loads`.
            custom_lines: Lines to draw, shown only with `show_proximities`.
            custom_traces: Tracer trails to draw, shown only with `show_traces`.
            image_quality: How much a `.jpg`, `.webp` or `.avif` loses, from `0` (smallest file) to `100` (closest to the render), with Pillow's default for the format when unset. It runs the opposite way to the `quality` of a video, and has no effect on other formats.
            lossless: Keeps every pixel of a `.webp`. It has no effect on other formats.

        Raises:
            ValueError: If `image_quality` is outside `0` to `100`.

        """
        from PIL import Image

        if image_quality is not None and not (0 <= image_quality <= 100):
            msg = f"image_quality must be between 0 and 100 (got {image_quality})."
            logger.error(msg)
            raise ValueError(msg)

        frame = self._render_frame(
            state, custom_arrows or [], custom_lines or [], custom_traces or []
        )
        # Pillow takes `quality=None` as a value and not as unset, so only what was asked for is passed
        options: dict[str, Any] = {"lossless": lossless}
        if image_quality is not None:
            options["quality"] = image_quality
        Image.fromarray(frame).save(path, **options)
        logger.info(f"Snapshot saved to {path}")

    def save(self) -> None:
        """Finishes writing the video file.

        Supported formats:
        - `.mp4`: H.264 via ffmpeg; universally compatible.
        - `.webm`: VP9 via ffmpeg; smaller files and fully seekable.
        - `.webp`: animated WebP via ffmpeg; no audio, loops automatically.
        - `.gif`: via PIL; no audio, loops automatically, large file size, not seekable.

        `.mp4`, `.webm`, and `.webp` are encoded incrementally: each frame is piped to ffmpeg as it's captured, so `save` only needs to close that pipe and wait for ffmpeg to finish. `.gif` (and any other format) buffers every frame in memory and is only encoded here.

        The output format is determined by the extension of `path`.

        Any `audio` is added once the video is written. If that fails, the error is logged and raised, and the video is left silent.
        """
        if self._frame_count == 0:
            return

        if self._encoder_proc is not None:
            self._finish_encoding()
        elif self.path.suffix.lower() == ".gif":
            from PIL import Image

            # convert arrays to PIL images
            pil_images = [Image.fromarray(frame) for frame in self._frames]

            # save gif
            pil_images[0].save(
                self.path,
                save_all=True,
                append_images=pil_images[1:],
                duration=int(1000 / self._output_fps),  # ms per frame
                loop=0,  # loop forever
            )
        else:
            import mediapy as media

            media.write_video(path=self.path, images=self._frames, fps=self._output_fps)
        logger.info(f"Video saved to {self.path}")

        if self._audio_tracks:
            self._add_audio()

    def _add_audio(self) -> None:
        try:
            add_audio(
                self.path,
                self._audio_tracks,
                self._frame_times,
                self.frame_rate,
                self._output_fps,
                self.audio_codec,
            )
        except Exception:
            # logged here because `RuntimeManager` saves on a thread pool, which drops the exception
            logger.exception(
                f"Audio was not added to {self.path}, which is left silent."
            )
            raise
        logger.info(f"Audio added to {self.path}")

    def _open_encoder(self) -> None:
        """Spawns the ffmpeg subprocess that frames are piped to as they're captured. Called once, from `capture_frame`, on the first frame, so a recorder that's set up but never used never spawns a process."""
        import subprocess

        w = self.width - (self.width % 2)  # yuv420p requires even dimensions
        h = self.height - (self.height % 2)
        self._encode_size = (w, h)

        suffix = self.path.suffix.lower()
        if suffix == ".webp":
            # `quality` and `encode_speed` are on the video codecs' scales, so libwebp keeps its defaults. a loop count of 0 is forever
            codec_args = ["-c:v", "libwebp_anim", "-loop", "0"]
        elif suffix == ".mp4":
            crf = self.quality if self.quality is not None else 23
            speed = self.encode_speed if self.encode_speed is not None else 4
            codec_args = [
                "-c:v",
                "libx264",
                "-preset",
                _X264_PRESETS[speed],
                "-crf",
                str(crf),
                "-movflags",
                "+faststart",
            ]
        else:
            crf = self.quality if self.quality is not None else 33
            speed = self.encode_speed if self.encode_speed is not None else 2
            codec_args = [
                "-c:v",
                "libvpx-vp9",
                "-b:v",
                "0",
                "-crf",
                str(crf),
                "-cpu-used",
                str(speed),  # 0=slowest/best ... 8=fastest/worst
                "-row-mt",
                "1",  # row-based multithreading
                "-threads",
                "0",  # use all available cores
            ]

        try:
            self._encoder_proc = subprocess.Popen(  # noqa: S603, ffmpeg with local files only
                [
                    find_program("ffmpeg"),
                    "-y",
                    "-f",
                    "rawvideo",
                    "-vcodec",
                    "rawvideo",
                    "-s",
                    f"{w}x{h}",
                    "-pix_fmt",
                    "rgb24",
                    "-r",
                    str(self._output_fps),
                    "-i",
                    "pipe:0",
                    *codec_args,
                    "-an",
                    "-pix_fmt",
                    "yuv420p",
                    ffmpeg_file(self.path),
                ],
                stdin=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
            )
        except FileNotFoundError as e:
            msg = (
                "ffmpeg was not found on PATH. Install ffmpeg to record "
                f"{self.path.name}, or use a .gif path instead."
            )
            logger.error(msg)
            raise RuntimeError(msg) from e

    def _finish_encoding(self) -> None:
        """Closes the ffmpeg stdin pipe opened by `_open_encoder` and waits for it to finish writing `self.path`."""
        if self._encoder_proc is None:
            raise RuntimeError("The video encoder is not running")
        proc = self._encoder_proc
        try:
            if proc.stdin is None:
                raise RuntimeError("ffmpeg was started without an input pipe")
            proc.stdin.close()
            if proc.wait() != 0:
                raise RuntimeError(
                    f"ffmpeg exited with a non-zero status while encoding {self.path}"
                )
        except Exception:
            proc.kill()
            raise

    def close_renderer(self) -> None:
        """Releases the GL context held by the underlying MuJoCo renderer. Safe to call more than once.

        Call it from the thread that called `setup`: the renderer leaves its context current on that thread, and freeing it from another thread fails (on Windows, with a GLFW "context in use" error, and sometimes a crash).
        """
        self._renderer.close()

    def close(self) -> None:
        """Releases the GL context held by the underlying MuJoCo renderer (see `close_renderer`, including which thread to call it from), and kills the ffmpeg encoder if `save` was never called. Call once recording is finished and `save` has been called."""
        if self._encoder_proc is not None and self._encoder_proc.poll() is None:
            proc = self._encoder_proc
            try:
                if proc.stdin is not None:
                    proc.stdin.close()
            except BrokenPipeError:
                pass
            proc.kill()
            proc.wait()
        self.close_renderer()

    def register_to_rm(self, runtime_manager: RuntimeManager | None = None) -> Self:
        """Adds the recorder to a runtime manager, the current one by default."""
        from mujoco_mojo.runtime.runtime_manager import RuntimeManager

        (runtime_manager or RuntimeManager.current()).add_video_recorder(self)
        return self

    def unregister_from_rm(self, runtime_manager: RuntimeManager | None = None) -> Self:
        """Takes this recorder back out of the `RuntimeManager` (the active one if none is passed), so it captures nothing and saves no file, and releases its renderer. Call it after `setup`, on the thread that called `setup`. The recorder cannot be used again."""
        from mujoco_mojo.runtime.runtime_manager import RuntimeManager

        (runtime_manager or RuntimeManager.current()).remove_video_recorder(self)
        self.close()
        return self
