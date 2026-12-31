<!--
SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>

SPDX-License-Identifier: Apache-2.0
-->

# Foosball

!!! abstract

    A foosball table with a ball and eight bars with figures. The model is a demonstration of three capabilities that Mojo provides: redrawing a random value that is no good, leaving whole groups of contacts out, and more advanced video labeling.

    <figure markdown="span">
        <video autoplay controls muted loop playsinline width="80%">
            <source src="foosball.mp4" type="video/mp4">
        </video>
        <figcaption>One game, filmed from above. A label follows the ball and another marks the result of the game.</figcaption>
    </figure>

    <!-- foosball.mp4 is trial 5 of seed 42, made by running python -m mujoco_mojo.examples.foosball.simulation (set MUJOCO_GL=egl if there is no display), which copies the video here when run from a checkout -->

---

## Running It

The example ships with Mojo as `mujoco_mojo.examples.foosball`. Open it in [Reloaded](../../features/reloaded/reloaded.md):

``` bash linenums="0"
mujoco-mojo examples run foosball
```

<!-- docs/assets/models/foosball/model.xml is written by scripts/gen_docs_models.py, and a pre-push hook keeps it current. Do not edit it by hand. -->

You can also look around the model in your browser with MuJoCo Live. The players' controllers are Python, so there the figures stay put. The ball is served by a key for each side, `black_serving` and `yellow_serving`, and a MuJoCo viewer opens a model at rest and does not load a key on its own, so pick one in the key picker of the Options panel and press Reset to see the serve.

[Open the model in MuJoCo Live :material-open-in-new:](https://live.mujoco.org/?model=github:Hydrowelder/mujoco-mojo/master/docs/assets/models/foosball/model.xml){ .md-button .md-button--primary target=_blank }

---

## Redrawing a Value

The ball is served at a random angle. Too small of an angle and figures on both side are unable to reach it, so it is drawn again. A [transaction](https://hydrowelder.github.io/stochas/user-guides/orchestration/#retrying-correlated-draws-transaction){target="_blank"} does this: it hands out attempts, and an attempt whose block raises one of the errors named in `retry_on` is thrown away and tried again.

``` python
for attempt in mojo_model.transaction(retry_on=ValueError):
    with attempt:
        angle = float(
            attempt.sample_dist(
                _angle_dist := mojo.NormalDistribution(
                    name=mojo.DistName("serve_angle"),
                    display_name="Serve Angle",
                    nominal=2.0,
                    mu=0.0,
                    sigma=4.0,
                    unit=US.degree,
                    category="initial_condition",
                )
            ).squeeze()
        )

        assert _angle_dist.unit
        if abs(angle / _angle_dist.unit) < 1:
            raise ValueError("Angle was too small, retrying")
```

This approach does a few things:

-   Uses `with attempt:` to automatically roll back on failure
    - The transaction also places an upper bound on the allowed number of attempts to avoid getting stuck in a loop.
-   Sample through `attempt.sample_dist` not the model's own `sample_dist`
-   If the `with` block exists without error, the model only ever gets the draws of the attempt that was successful.

---

## Leaving Contacts Out

The figures only need to hit the ball, so there is no reason to check them against each other, and with eight bars that is a lot of contacts to skip. This is done using an `Exclude` object in this example:

``` python
# the figures only need to hit the ball, so no pair of bars is checked for contact
excludes = []
for bar_a, bar_b in itertools.combinations(bars, 2):
    assert bar_a.body.name and bar_b.body.name
    excludes.append(mojo.Exclude(body1=bar_a.body.name, body2=bar_b.body.name))
mojo_model.mjcf.contacts.append(mojo.Contact(excludes=excludes))
```

The ball and the table are not included in the loop, so they are still checked against every figure. Another way to get the same result is to give the geoms a `contype` and `conaffinity` that make the figures collide with everything but each other. That needs no list of pairs, which helps when the number of bodies is large (the pairs here already come to 28), while the list of excludes is easier to read.

---

## Filming with Labels

A [`VideoRecorder`][mujoco_mojo.runtime.video_recorder.VideoRecorder] takes a `frame_label` function that returns labels to burn into each frame. In this example, one shows the simulation time, seed, trial number, and how the game stands. A second has a `follow`, which pins it to the ball so it moves along with it, and a third appears in the top right corner at the end of the game:

``` python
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
```

The [video recording guide](../../features/video-recording/video-recording.md#labels) covers these features in more detail.

---

!!! success

    Three things here carry over to a model of your own.

    1. A transaction redraws a random value that does not suit the model and rolls back what the failed attempt registered, so the model is still rebuilt exactly from its seed and trial number.
    2. An `Exclude` skips contact checks between pairs of bodies that never need them, which saves time in a model with many moving parts.
    3. A frame labeling function can be used to burn text into recorded videos, and with `follow` it can even attach the label to a moving body.
