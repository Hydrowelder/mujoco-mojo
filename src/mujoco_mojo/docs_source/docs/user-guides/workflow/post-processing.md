# Post-Processing

!!! abstract

    After a Monte Carlo, check that the trials drew what you meant them to. A project from [`mujoco-mojo init`](init.md) comes with `post_process.sh`, which plots every input with [Trendify](https://github.com/Hydrowelder/trendify).

---

## Plot Your Inputs

``` bash linenums="0"
bash post_process.sh
```

Each input gets a histogram of what the trials drew, a dashed line at its nominal, and the curve of the distribution it was drawn from. The plots are in `mojo-models/trendify/assets/inputs/<category>/<name>`.

A categorical input gets a bar for each choice, numbered as in its `choices`. Permutation inputs are left out.

## Change What Is Drawn

`post_process.py` is yours to edit. Pass options to `input_records`, which is [`generate_records`][mujoco_mojo.utils.input_histograms.generate_records].

``` python
records.extend(
    input_records(
        trial_dir,
        categories=["body", "friction"],
        bins={"mass": 20},
        colors={**DEFAULT_COLORS, "drawn": "black"},
        renderer=trendify.Vector(),
    )
)
```

Add your own Trendify records to the same list to plot anything else, such as telemetry.
