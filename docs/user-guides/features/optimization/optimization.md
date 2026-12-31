<!--
SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>

SPDX-License-Identifier: Apache-2.0
-->

# Optimization

!!! abstract

    While a [Monte Carlo](../../workflow/running-jobs/running-jobs.md) campaign explores the "what if" of random chance, Optimization helps answer the "what is best." Instead of drawing from static distributions, Mojo uses Optuna to intelligently navigate your design space, evolving your model parameters to minimize or maximize a specific physical outcome.

!!! note "Install Required"

    Optimization needs the `optimize` extra, which adds the `optuna`, `optuna-dashboard`, and `joblib` packages. Install it with `uv add mujoco-mojo[optimize]` or `pip install mujoco-mojo[optimize]`.

---

## Design Variables vs. Distributions

In a standard Monte Carlo script, you use `mojo_model.sample_dist()` to represent uncertainty. In an optimization study, you replace these with Design Variables.

### Defining the Search Space

Mojo supports two primary types of design variables within your generate script:

- [`DesignFloat`][stochas.DesignFloat]: For continuous parameters like spring stiffness, mass, or damping ratios.
- [`DesignCategorical`][stochas.DesignCategorical]: For discrete choices like material types (`['steel', 'aluminum']`) or solver methods.

???+ example "Example: Defining Design Variables"

    ``` python
    # stiffness = mojo_model.sample_dist(mojo.NormalDistribution(...))
    stiffness = mojo_model.design_float(
        name="spring_stiffness",
        default=100.0,  # initial guess
        low=50.0,
        high=200.0
    )

    # material = mojo_model.sample_dist(mojo.CategoricalDistribution(...))
    material = mojo_model.design_categorical(
        name="structure_material",
        default="steel",
        choices=["steel", "aluminum", "play-doh"],
    )
    ```

???+ note "Note: Random Values and Overrides"

    Just because you are using design variables doesn't restrict you from defining distributions! You can very much still add "chaos" to your runs with the random values as you would for a Monte Carlo.

    If override named values are also provided, those will be used over a design value just like for stochastic values.

---

## The Objective Function Contract

The **Objective Function** is the "grade" you give to a simulation. It is a standalone function that Mojo calls after the runtime script finishes. Its job is to ingest the simulation results and return a single `#!python float`.

???+ example "Example: MojoObjective Handle"

    ``` python
    --8<-- "src/mujoco_mojo/examples/boxes_and_springs_optimization/simulation.py:score-handle"
    ```

A valid objective function must accept the [`MojoModel`][mujoco_mojo.mojo_model.MojoModel], the `Path` to the telemetry outputs requested during runtime, and an [`MjState`][mujoco_mojo.mj_state.MjState] object.

To score on numbers the runtime already measured, read its [metrics](../requirements/requirements.md#metrics) from the telemetry path. The example's runtime registers two, and the Dojo can compare them across trials alongside the score.

???+ example "Example: Registering Metrics"

    ``` python
    --8<-- "src/mujoco_mojo/examples/boxes_and_springs_optimization/simulation.py:metrics"
    ```

???+ example "Example: Scoring Performance"

    ``` python
    --8<-- "src/mujoco_mojo/examples/boxes_and_springs_optimization/simulation.py:score"
    ```

---

## Running the Optimizer

Optimization jobs are launched via the [`mujoco-mojo run optimization`](../../../reference/cli.md#mujoco-mojo-run-optimization) command (instead of `monte-carlo`). This engine orchestrates the feedback loop between your `generate` script, your `runtime` script, and your `objective` function.

### Key Command Line Arguments

| Argument                 | Shortcut | Description                                                                    |
| :----------------------- | :------- | :----------------------------------------------------------------------------- |
| `--direction`            | `-d`     | Whether to `minimize` (e.g., error) or `maximize` (e.g., efficiency).          |
| `--sampler`              | `-sm`    | The search algorithm. `tpe` is the workhorse; `cmaes` is for local refinement. |
| `--storage`              | _N/A_    | Defines if a storage database will be placed in the workdir.                   |
| `--evals-per-trial`      | _N/A_    | Runs the sim _N_ times with different seeds and averages the score.            |
| `--refine-search-factor` | _N/A_    | **Aggressive Refinement**. On resume, shrinks bounds around the current best.  |

``` bash linenums="0"
# Launch a 400-trial study with 10 parallel workers
mujoco-mojo run optimization \
    -g sim.generate \
    -r sim.runtime \
    --objective sim.objective \
    --n-trial 400 \
    --n-proc 10 \
    --seed 42 \
    --storage \
    --direction minimize
```

---

## Advanced Workflows: Zooming and Robustness

### Stochastic Robustness (`--evals-per-trial`)

In MuJoCo, a "lucky" seed can sometimes produce a great score that isn't actually robust. By setting `--evals-per-trial 5`, Mojo runs every trial 5 times with different joint noise and returns the mean score. This ensures the optimizer finds stable designs, not just lucky ones.

### Adaptive Refinement (`--refine-search-factor`)

Once you find a promising "neighborhood," you can resume the job with `--refine-search-factor 0.2 --resume`. This physically shrinks the search bounds by 80% around your current best trial, allowing the solver to find the absolute peak with high precision.

---

## Post-Processing

Open the finished (or running) job in the [Dojo](../dojo/dojo.md) with [`mujoco-mojo dojo ./optimization_study`](../../../reference/cli.md#mujoco-mojo-dojo). An optimization job has everything a Monte Carlo job has: the [Monitor](../dojo/monitor.md) follows the study's progress, and the [Mosaic](../dojo/mosaic.md) opens the telemetry of any trial, so you can lay the best trial against the first in versus mode.

It also has a **Morph** tab, which a Monte Carlo job does not. [Morph](../dojo/morph.md) shows the history of your optimization using [`optuna-dashboard`](https://github.com/optuna/optuna-dashboard): how the score improved, which design variables mattered, and where the search looked.

Morph reads the study's storage database, which an optimization job writes to its workdir by default. Running with `--no-storage`, or `storage=False` from Python, turns it off.

To save plots as files, a project from [`mujoco-mojo init --optimizer`](../../workflow/init.md) comes with `scripts/post_process.sh`, which reads the same database. See [Plot an Optimization](../../workflow/post-processing.md#plot-an-optimization).

---

!!! success

    The **Optimization** toolkit transforms MuJoCo Mojo from a diagnostic simulator into an automated engineering design tool. By replacing manual parameter sweeps with a closed-loop search, you can efficiently navigate high-dimensional design spaces where physical intuition often hits a ceiling.

    Whether you are filtering out physics noise with **multi-evaluation trials** or "zooming in" on a performance sweet spot with **adaptive refinement**, the Morph toolkit ensures that your final design is backed by rigorous convergence, not just a lucky seed.

??? example "Example: Full Optimization Script"

    ``` python
    --8<-- "src/mujoco_mojo/examples/boxes_and_springs_optimization/simulation.py"
    ```
