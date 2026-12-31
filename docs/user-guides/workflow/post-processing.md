<!--
SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>

SPDX-License-Identifier: Apache-2.0
-->

# Post-Processing

!!! abstract

    After a Monte Carlo, check that the trials drew what you meant them to, and see which inputs move your results. A project from [`mujoco-mojo init`](init.md) comes with `scripts/post_process.sh`, which plots both with [Trendify](https://github.com/Hydrowelder/trendify).

---

## Plot Your Inputs

``` bash linenums="0"
bash scripts/post_process.sh
```

Each input gets a histogram of what the trials drew, a dashed line at its nominal, and the curve of the distribution it was drawn from. The plots are in `mojo-models/trendify/assets/inputs/<category>/<name>`.

A categorical input gets a bar for each choice, numbered as in its `choices`. Permutation inputs are left out.

What each trial drew is also listed in CSV files, a row for each trial in `inputs/tables/trials` and the nominal run by itself in `inputs/tables/nominal`.

## Change What Is Drawn

`post_process.py` is yours to edit. Its `generate_records` reads the trial as a `TrialData`, whose `input_histogram_records` takes the options of [`generate_records`][mujoco_mojo.utils.post_processing.input_histograms.generate_records].

``` python
def generate_records(trial_dir: Path) -> trendify.RecordList:
    trial = mojo.utils.post_processing.TrialData.read(trial_dir)
    inputs = mojo.utils.post_processing.input_histograms
    return [
        *trial.input_histogram_records(
            categories=["body", "friction"],
            bins={"mass": 20},
            colors={**inputs.DEFAULT_COLORS, "drawn": "black"},
            renderer=trendify.Vector(),
        ),
        *trial.output_statistics_records(),
    ]
```

Add your own Trendify records to the same list to plot anything else, such as telemetry.

## Plot What You Measured

A job with [metrics](../features/requirements/requirements.md#metrics) or requirements also gets statistics across all of its trials, in `mojo-models/trendify/assets/outputs`:

- `correlation/matrix`: the rank correlation of each input with each metric and requirement. Cyan cells rise with the input, rose cells fall, and gray cells are no stronger than chance.
- `correlation/table`: the same numbers as CSV files.
- `correlation/scatter/<metric>/<input>`: each metric and input pair that stands out, with the trials that failed marked, and the nominal run as a star.
- `correlation/pass_rate/<requirement>/<input>`: how the fraction of trials passing a requirement changes with an input.
- `correlation/any_effect`: a matrix and CSV files of how much each output depends on each input in any way, and a plot of each clear effect the rank correlation misses.
- `correlation/rules`: a table of each outcome's [rule of thumb](../features/dojo/mosaic.md#rules-of-thumb), a formula for how the inputs work together and when trials pass, and a plot of what each formula says against what was measured.
- `correlation/pairs/<metric>`: the pairs of inputs that explain most of a metric, and a map of how the leading two trade off when it takes both.
- `metrics/<metric>`: what the trials measured, with the limits, the nominal run, the bounds, and for a metric with limits, how many trials passed and the lowest pass probability that supports.
- `metrics/pass_rates`: how often each requirement passed, and [whether it is met](../features/dojo/mosaic.md#requirements), passing at least as often as `coverage` asks.
- `metrics/percentile_bounds`: what a share of all possible trials should stay under and over for each metric.
- `tables/trials`: CSV files of the trials, with the minimum, mean, maximum, and 3 sigma of each column.
- `tables/nominal`: the nominal run, by itself.

The plots share the colors of the input histograms: cyan for trials, rose for the nominal run, violet for what is computed, such as an ideal curve, a bound, or a fit, and amber for a limit and the trials that failed it.

The [Dojo](../features/dojo/mosaic.md)'s trial list shows these too, without post-processing.

A rank correlation finds any relationship that steadily rises or falls, straight or not, but misses one that rises and then falls, which the any effect matrix finds. Among many inputs and outputs, about one unrelated pair in twenty stands out by chance in either.

The statistics leave out errored trials, which `errors_fail=True` counts as failures in pass rates, and the nominal run, since it was chosen rather than drawn at random. A trial that a requirement terminated counts as a failure in pass rates, and its metrics are left out, since they were measured over a shorter run. An [optimization](#plot-an-optimization) gets a different set, since the optimizer chooses its design variables.

`trial.output_statistics_records`, which calls [`generate_records`][mujoco_mojo.utils.post_processing.output_statistics.generate_records], takes options to narrow what is reported or to keep more:

``` python
def generate_records(trial_dir: Path) -> trendify.RecordList:
    trial = mojo.utils.post_processing.TrialData.read(trial_dir)
    return [
        *trial.output_statistics_records(
            categories=["body", "friction"],
            outputs=["peak_height", "stays_upright"],
            include_terminated=True,
            max_plots=40,
            coverage=0.9973,
            confidence=0.9,
            errors_fail=True,
            allowed_failures=2,
            tag_prefix=("results", "contact"),
        ),
    ]
```

`TrialData.read` expects every trial to have saved telemetry, and raises `FileNotFoundError` for one that failed before it did. A project initialized by an earlier version needs `trial.output_statistics_records()` added to its `post_process.py`.

### Work With the Numbers

[`read_job_table`][mujoco_mojo.utils.job_table.read_job_table] reads the same job without plotting it, for your own analysis. Its columns are named `input:<name>`, `metric:<name>`, and `requirement:<name>`.

``` python
from pathlib import Path

import mujoco_mojo as mojo

table = mojo.utils.job_table.read_job_table(Path("mojo-models"))
table.data  # a Polars DataFrame with a row for each trial
table.correlations()  # each input against each metric and requirement
table.pass_rates(coverage=0.99, confidence=0.9)  # whether each is met at 99%
table.any_effects()  # how much each output depends on each input in any way
table.rule("metric:peak_height")  # a formula for how the inputs work together on it
table.input_pairs("metric:peak_height")  # the pairs of inputs that explain it
table.percentile_bounds(coverage=0.99, confidence=0.9)  # what 99% stay under and over
```

## Plot an Optimization

The optimizer chooses its design variables, so which designs were tried depends on the scores that came before. A pass rate or a histogram of a metric would describe the search more than your model, so an optimization gets neither. `bash scripts/post_process.sh` plots these in `mojo-models/trendify/assets/outputs`:

- `objective`: each trial's objective score against its number, with the best score so far.
- `tables/trials`: CSV files of every trial's inputs, metrics, and objective score.
- `correlation`: the matrices, tables, plots, and input pairs of a Monte Carlo, for the inputs drawn from distributions. Those are random in every trial, so their effects still hold. The changing design adds scatter, which can make them look weaker.

The scores come from `study.db`, which [`mujoco-mojo run optimization`](../../reference/cli.md#mujoco-mojo-run-optimization) writes in the workdir. A run with `--no-storage` saves none, so it gets no score plot. From Python, give `OptimizerConfig` that database as its `storage`.

``` python
storage = f"sqlite:///{workdir / 'study.db'}"
```

Inputs that `generate` draws from distributions get histograms as in a Monte Carlo. Design variables are not distributions, so they get no histograms or correlations; [Morph](../features/dojo/morph.md) shows which of them mattered.

## Configuring a Plot in Dojo

One approach to configuring a plot is to use Dojo. The **Trendify Script** export option copies a Python function that recreates the plot you have open or find it in the **Trendify (Python)** tab of the configuration at the bottom of the page.

Paste the function into your post-processing script and call it with the trial. `generate_records` reads a `mojo.utils.post_processing.TrialData`, which holds everything the trial saved: its telemetry (`df`) and the metadata of each signal (`column_metadata`), what it drew (`named_values`), how its `requirements` and `metrics` came out, its `status`, and the job's `distributions` and `job` status. `is_first` is true for the one trial that should add what a plot needs only once, which the pasted function reads itself.

``` python
def generate_records(trial_dir: Path) -> trendify.RecordList:
    trial = mojo.utils.post_processing.TrialData.read(trial_dir)
    return [
        *trial.input_histogram_records(),
        *trial.output_statistics_records(),
        *box_motion_records(trial),
    ]
```

`TrialData.read(trial_dir)` is how any script reads a trial.

A plot of a [Signal Lab](../features/dojo/signal-lab.md) output, such as `Lab/box1-speed/speed`, comes with the function of its lab ahead of the plot's, and the plot's function runs it on the trial's `df` before anything else. Paste both. A lab that is not saved, or has a node a script cannot do yet, is noted in a comment with the reason, and its signal is left out of `df`.

SensAI can write it too: ask it for the plot as a Trendify script.

---

!!! success

    That completes the workflow, from a new project to plots of a whole Monte Carlo. To dig into a single trial, see the [Dojo](../features/dojo/dojo.md), and to plot values of your own, see [Custom Signals](../features/custom-signals/custom-signals.md).
