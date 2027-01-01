<!--
SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>

SPDX-License-Identifier: Apache-2.0
-->

# Video Recording

!!! abstract

    **VideoRecorder** films any camera in your model while a run goes and saves the video in the trial's folder. It is the quickest way to check that a run did what you meant, and to show it to someone else.

    <figure markdown="span">
        <video autoplay controls muted loop playsinline width="80%">
            <source src="video-recording.mp4" type="video/mp4">
        </video>
        <figcaption>The example below, at half speed. The recorder switches on when the ball first comes within 0.6 m of the floor, and then keeps going. The violet line is the ball's trail.</figcaption>
    </figure>

    <!-- video-recording.mp4 is made by record_clip in video_recording_example.py: run that file to remake it (set MUJOCO_GL=egl if there is no display) -->

---

## Recording a Camera

A recorder films a camera that is named in the model. The camera can be fixed in the world, as here, or attached to a moving body, and then the video moves with that body. This model has a ball above a tilted wedge, so the ball bounces off sideways, a fixed camera beside the ball's path, and a spotlight overhead:

``` python
--8<-- "docs/user-guides/features/video-recording/video_recording_example.py:model"
```

To film it, make a [`VideoRecorder`][mujoco_mojo.runtime.video_recorder.VideoRecorder] inside the runtime function, call `setup` with the state, and `register_to_rm` so the [`RuntimeManager`][mujoco_mojo.runtime.runtime_manager.RuntimeManager] captures a frame as the run goes and saves the file when it finishes. It needs a `path` and a `camera_name`, and the extension of the path picks the format:

=== "MP4"

    H.264 through ffmpeg, which has to be installed and on your `PATH`. It plays almost everywhere, so it is the safe choice when you do not know where the video will be watched.

    ``` python
    --8<-- "docs/user-guides/features/video-recording/video_recording_example.py:mp4"
    ```

=== "WebM"

    VP9 through ffmpeg, so the file is smaller than an MP4, and it is fully seekable in the Dojo viewer. It needs an ffmpeg with VP9 support.

    ``` python
    --8<-- "docs/user-guides/features/video-recording/video_recording_example.py:webm"
    ```

=== "WebP"

    An animated WebP through ffmpeg, which needs an ffmpeg with libwebp support. It loops and shows wherever an image does, such as a README, and it keeps the full color that a GIF cuts to 256. It has no audio, and the Dojo converts it to a WebM so you can scrub it.

    ``` python
    --8<-- "docs/user-guides/features/video-recording/video_recording_example.py:webp"
    ```

=== "GIF"

    Written with PIL, so it needs no ffmpeg. It loops, and the file is large. Every frame is held in memory until the run ends, and `max_frames` caps how many are taken.

    ``` python
    --8<-- "docs/user-guides/features/video-recording/video_recording_example.py:gif"
    ```

Everything else has a default. The video at the top was filmed with some of the other settings:

``` python
--8<-- "docs/user-guides/features/video-recording/video_recording_example.py:settings"
```

The example makes the recorders in the tabs too, then takes them out again with `unregister_from_rm`, so only this one records.

- `path` is where the video goes. The trial's folder, `mojo_model.trial_dir`, keeps each trial's video next to its telemetry, and the [Trial Details](../dojo/trial-details.md) page of the Dojo plays it.
- `show_traces` draws the trail behind the ball, which is covered under [Overlays](#overlays).
- `frame_rate` is frames per unit of **simulation** time (seconds, unless your model uses another unit), so the same stretch of simulation is always the same number of frames however fast the run goes. `playback_speed` changes only how fast the saved video plays: 0.5 is slow motion, and 2 is double speed.

It also takes a `recording_trigger` and a `frame_label`. Both are functions of the state, defined in the runtime function above the recorders:

``` python
--8<-- "docs/user-guides/features/video-recording/video_recording_example.py:functions"
```

-   `recording_trigger` makes the recorder only take frames while it returns `True`. This one latches on when the ball first comes within 0.6 m of the floor and stays on. A trigger that followed the ball's height instead would skip the top of every bounce, and the video would jump forward over each gap.
    - This is helpful to programmatically control when your recorder is active.

???+ tip "Tip: The Video Does Not Start at t = 0"

    The trigger stays off until the ball first comes within 0.6 m of the floor, so the first frame of the example video is at t = 0.43 s. The label shows the simulation time, so the start is easy to see.

- `frame_label` is a function of the state that returns the text to burn into the frame. Here it is the time and the height. [Labels](#labels) covers what else it can do.

The recorder is made only in the nominal trial, `mojo_model.is_nominal`. A Monte Carlo job runs many trials, and filming every one would cost time and disk for videos nobody watches. The Reloaded `record` command also turns recording off (see [Reloaded](../reloaded/reloaded.md)).

---

## Labels

`frame_label` returns one [`LabelConfig`][mujoco_mojo.runtime.frame_labels.LabelConfig], a dictionary or list of dictionaries with a `text`. A list is drawn in order, so a later label covers an earlier one where they overlap.

### Placing a Label

`position` is a name: `top_left`, `top`, `top_right`, `left`, `center`, `right`, `bottom_left`, `bottom` or `bottom_right`. A named label stays against its side whatever the picture size and however long the text is, and `margin` is its distance from the edge. It can also be the pixel coordinate of the text's top left, such as `(60, 150)`.

Labels that share a name stack one under another, in the order of the list:

``` python
def label(state: mojo.MjState) -> list[rt.LabelConfig]:
    return [
        {"text": f"t = {state.data.time:.2f} s"},
        {"text": f"height = {height(state):.2f} m"},
        {"text": "NOMINAL", "position": "top_right", "bold": True},
    ]
```

### Following an Object

`follow` pins a label to a body, site, geom or point in the world, and the label moves with it in the video. `position` then says which side of the target the label is on, and `margin` is its distance from the target. A pixel `position` is an offset from the target instead.

``` python
{
    "text": "ball",
    "follow": scene.ball,
    "position": "right",
    "margin": 30,
    "leader_color": mojo.utils.Color.WHITE.rgba,
    "keep_in_frame": True
}
```

The label is drawn over the picture, so it still shows when something is in front of its target. It is left out while the target is behind the camera. Labels on the same side of the same target stack.

`leader_color` draws a line from the target to the label, which helps when `margin` sets the label well away from it, and `leader_width` sets how thick it is. With `keep_in_frame`, a label whose target nears or leaves the edge of the picture stays fully inside it.

### Rotating a Label

`rotation` turns a label counterclockwise by a number of degrees, along with its box, so `90` reads from bottom to top. A named label turned this way still keeps its `margin` from the edge, and one at a pixel `position` turns about the center of its box.

### Wrapping Long Text

A line too wide for its label breaks at its spaces, and a word too wide by itself is cut. A named label wraps before it runs out of the picture, and `max_width` sets a narrower limit on how wide its box may be. A label with a pixel `position` or with `follow` only wraps when it has a `max_width`. A `\n` in the text always starts a new line.

``` python
{
    "text": "The arm waits here until the target stops tumbling",
    "position": "bottom",
    "max_width": 240
}
```

### Equations

What sits between dollar signs is drawn as an equation with matplotlib's [math text](https://matplotlib.org/stable/users/explain/text/mathtext.html), which reads most LaTeX math. Write the string as a raw string, `r"..."`, so Python leaves the backslashes alone, and double the braces of the math in an f-string:

``` python
{"text": rf"$\omega_{{max}}$ = {omega_max:.2f} rad/s"}
```

- The dollar signs have to hug the equation, so text such as `costs $5 and $10` stays as written. `\$` is always a plain dollar sign.
- An equation that cannot be read is shown as written, with a warning in the log.
- An equation is never split by wrapping.
- Equations keep their own math letters whatever the font of the label, so use `\mathbf{}` inside one for bold.
- A new equation takes a few milliseconds to draw, and one seen recently is reused. Keep numbers that change on every frame outside the dollar signs, as above.

### Styling

``` python
# the text
{"text": "FAIL", "color": mojo.utils.Color.RED_500.rgba, "font_size": 24}
{"text": "FAIL", "bold": True, "italic": True}
{"text": "t = 1.23 s", "monospace": True}
{"text": "FAIL", "font_path": "fonts/my_font.ttf"}

# an outline around each letter, readable without a box
{"text": "FAIL", "stroke_color": mojo.utils.Color.BLACK.rgba, "stroke_width": 2}

# a box around the text
{"text": "FAIL", "background_color": mojo.utils.Color.SLATE_900.with_alpha(0.7)}
{"text": "FAIL", "border_color": mojo.utils.Color.WHITE.rgba, "border_width": 2}
{"text": "FAIL", "border_color": mojo.utils.Color.WHITE.rgba, "corner_radius": 6, "padding": 8}

# multiple lines, justified "left", "center", "right" or "justify"
{"text": "first line\nsecond", "justify": "right", "line_spacing": 8}

# distance from the edge of the picture
{"text": "FAIL", "position": "bottom_right", "margin": 30}

# the whole label faded, such as one on its way in or out
{"text": "FAIL", "opacity": 0.5}
```

Colors are RGB or RGBA from 0 to 1, and a color with an alpha below 1 lets the picture through. The built-in font has Greek letters and math symbols such as `θ`, `ω` and `≤`. Sizes are in pixels, and a misspelled key is ignored with a warning in the log.

---

## Overlays

A recorder can draw more than the camera sees. `show_proximities` draws the lines of your [Proximity](../proximity/proximity.md) pairs, and `show_loads` draws the custom force arrows from your runtime script (see the [runtime script guide](../../workflow/runtime-script.md#video-recording)).

`show_traces` draws trails. A [`Tracer`][mujoco_mojo.runtime.tracer.Tracer] follows a body, site or geom and keeps its recent path, and any recorder with `show_traces=True` draws that path behind it. The example traces the ball:

``` python
--8<-- "docs/user-guides/features/video-recording/video_recording_example.py:tracer"
```

???+ warning "Warning: Tracers Are Expensive"

    Avoid tracers if you can.

    A tracer records a point on every step, and a recorder redraws the whole trail on every frame. The cost grows with the length of the trail, which is its `duration` divided by the timestep.

    Filming 2 s of simulation in this example took:

    | Trail                            | Time   | Compared with no trail |
    | :------------------------------- | :----- | :--------------------- |
    | None                             | 0.22 s | baseline               |
    | 1 s                              | 0.60 s | 2.7 times slower       |
    | 5 s                              | 0.72 s | 3.3 times slower       |
    | 1 s, with `record_decimation=10` | 0.27 s | 1.2 times slower       |

    If you need a trail, keep `duration` short and raise `record_decimation`. These times are from a small scene, so yours will differ.

`duration` is how far back the trail reaches, and the trail fades toward its oldest end. `color` and `width_scale` style it, and `record_decimation` records a point only every few steps, which keeps the trail short on a fine timestep. The default color and width scale are the `visualization.trace_line` and `visualization.trace_line_width_scale` settings.

### Drawing Anything Else

`frame_overlay` is a function for what labels cannot do, such as a logo or a progress bar. It is given the state and the frame as a [Pillow](https://pillow.readthedocs.io) image, with the labels already on it, and draws on that image:

``` python
from PIL import Image, ImageDraw


def progress_bar(state: mojo.MjState, image: Image.Image) -> None:
    done = min(state.data.time / 2.0, 1.0)
    ImageDraw.Draw(image, "RGBA").rectangle(
        (0, image.height - 6, image.width * done, image.height),
        fill=(255, 255, 255, 180),
    )
```

Pass it to the recorder as `frame_overlay=progress_bar`.

---

## Audio

An `.mp4` or `.webm` can have sound. Give the recorder's `audio` an [`AudioTrack`][mujoco_mojo.runtime.audio_track.AudioTrack], or a list of them to play together. A track can come from a file in any format ffmpeg reads:

``` python
--8<-- "docs/user-guides/features/video-recording/video_audio_example.py:files"
```

The video sets the length. A longer track is cut off where the video ends, and a shorter one is followed by silence unless it has `loop=True`.

The recorder's `audio_codec` picks how the sound is encoded: `"mp3"` or `"aac"` for an `.mp4`, and `"opus"` or `"vorbis"` for a `.webm`.

### Video Time and Simulation Time

A track follows the video unless you say otherwise, so music and narration play normally whatever the recorder films. Sound that belongs to a moment of the run needs `timing="sim"` instead. A track can also be an array of samples in memory, as this one is:

``` python
--8<-- "docs/user-guides/features/video-recording/video_audio_example.py:memory"
```

The first sample of a `"sim"` track belongs to simulation time 0, or to `start`, and the track stays with the picture: what `recording_trigger` skips is left out of the sound too, and at `playback_speed=0.5` it plays at half speed and an octave lower.

### Motor Sounds

Motor and servo actuators (`ActuatorMotor`, `ActuatorDCMotor`, `ActuatorPosition`, `ActuatorVelocity`, `ActuatorIntegratedVelocity` and `ActuatorPid`) have a `motor_sound` method, which makes a whine that rises with the actuator's speed. Collect the speed as the run goes, then give the track to the recorder, here along with the beep from above:

``` python
--8<-- "docs/user-guides/features/video-recording/video_audio_example.py:motor"
```

The tone is highest at the fastest speed of the run. To compare motors or trials by ear, give them all the same `top_speed`. `motor_sound` is also a short example of making a track in memory, if you want a sound of your own.

???+ tip "Tip: The Dojo Starts Videos Muted"

    Unmute with the player's own controls, which the [Trial Details](../dojo/trial-details.md) page shows in play mode.

??? example "All Audio Code"

    ``` python
    --8<-- "docs/user-guides/features/video-recording/video_audio_example.py:example"
    ```

---

## Picture Size

`width` and `height` set the size of the picture, and they default to 640 by 480. MuJoCo renders into an offscreen buffer that is also 640 by 480 unless the model says otherwise, so a recorder that asks for a larger picture raises a `ValueError` when `setup` runs, naming both sizes. If a higher resolution than standard definition is desired, you need to raise the buffer size in the generator like this:

``` python
--8<-- "docs/user-guides/features/video-recording/video_recording_example.py:offscreen"
```

This model makes room for 1280 by 720, so a recorder here can ask for `width=1280` and `height=720`.

---

## Size, Speed and Cost

A larger picture (see [Picture Size](#picture-size)) costs more to render and makes a larger file. `quality` and `encode_speed` tune the ffmpeg encoder for `.mp4` and `.webm`: a lower `quality` number is a better picture and a larger file, and a higher `encode_speed` is a faster encode and a worse compression. `.mp4`, `.webm`, and `.webp` frames are sent to the encoder as they are captured, so a long run does not fill the memory.

Every frame is rendered on the thread that steps the simulation, so it costs wall time. On this small scene a frame took about 1.4 ms, and starting the encoder took about 50 ms once, while a physics step took about 15 microseconds. A bigger scene costs more per frame. The levers are `frame_rate`, the size, and recording only when you need to, with a trigger or only the nominal trial.

---

??? example "All Code"

    ``` python
    --8<-- "docs/user-guides/features/video-recording/video_recording_example.py:example"
    ```

---

!!! success

    You can now film any camera in your model, choose when it records and what the frames say, and keep the cost down.
