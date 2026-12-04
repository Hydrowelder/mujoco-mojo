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

`post_process.py` is yours to edit. Pass options to [`generate_records`][mujoco_mojo.utils.input_histograms.generate_records].

``` python
records.extend(
    mojo.utils.input_histograms.generate_records(
        trial_dir,
        categories=["body", "friction"],
        bins={"mass": 20},
        colors={**mojo.utils.input_histograms.DEFAULT_COLORS, "drawn": "black"},
        renderer=trendify.Vector(),
    )
)
```

Add your own Trendify records to the same list to plot anything else, such as telemetry.

## Configuring a Plot in Dojo

One approach to configuring a plot is to use Dojo. The **Trendify Script** export option copies a Python function that recreates the plot you have open or find it in the **Trendify (Python)** tab of the configuration at the bottom of the page.

Paste the function into your post-processing script, then call it with the `once` argument to ensure that records that are only needed for one trial are only executed once.

``` python
def trial_records(
    df, column_metadata, named_values, requirements, distributions, *, once
) -> trendify.RecordList:
    return [
        *box_motion_records(df, column_metadata, once=once),
    ]
```

SensAI can write it too: ask it for the plot as a Trendify script.

---

!!! success

    That completes the workflow, from a new project to plots of a whole Monte Carlo. To dig into a single trial, see the [Dojo](../features/dojo/dojo.md), and to plot values of your own, see [Custom Signals](../features/custom-signals/custom-signals.md).
