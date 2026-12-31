<!--
SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>

SPDX-License-Identifier: Apache-2.0
-->

# Requirements Checker

!!! abstract

    **Requirements** are named pass/fail checks that run automatically at the end of every trial (and optionally during the simulation loop itself). They give you a structured way to answer the question:

    > Did this simulation do what it needed to do or meet some specification while it ran?

    Results are saved to `requirements.json` inside each trial directory, stored on [`TrialStatus`][mujoco_mojo.utils.statusing.TrialStatus], and aggregated per-requirement at the job level for reports and the Dojo monitor.

---

## Overview

A **requirement** is a function you register on the [`RuntimeManager`][mujoco_mojo.runtime.runtime_manager.RuntimeManager]. It is called with the model, the last simulation state, and (at end of trial) the full telemetry parquet file. Mojo calls each registered function in order, collects the results, and writes them to disk.

The function signature is:

``` python
def my_check(
    mojo_model: MojoModel, state: MjState, df: MojoDataFrame | None
) -> tuple[bool | None, str]:
    """Every requirement takes `(mojo_model, state, df)` and returns `(passed, message)`."""
    # passed: True = satisfied, False = violated, None = no verdict yet
    return True, "always passes"


```

- `mojo_model`: the [`MojoModel`][mujoco_mojo.mojo_model.MojoModel] for the trial, giving access to `user_data`, distributions, named values, etc.
- `state`: the last [`MjState`][mujoco_mojo.mj_state.MjState] seen before the trial ended (access `state.data.qpos`, `state.data.time`, etc.)
- `df`: the full trial telemetry as a `MojoDataFrame` (a Polars DataFrame with Mojo's signal-aware namespace). `None` when the function is called during a live step check (see [Live checks](#live-checks)), and when the run records no signals because its `signal_manager` is `None`. Requirements and metrics are still checked then and their results saved, so a function that reads only `state` or the model works either way.
- **Return value:** `(passed, message)`: the verdict and a human-readable description. `passed` is tri-state:
- `True`: the requirement is satisfied
- `False`: the requirement is violated
- `None`: no verdict yet. During live checks this is a no-op (nothing is recorded); a check that is still `None` at end of trial is recorded as failed

---

## Completion states

Requirements affect how a trial's [`Completion`][mujoco_mojo.utils.statusing.Completion] is recorded:

| `Completion` | Meaning                                                                       | Counted as          |
| :----------- | :---------------------------------------------------------------------------- | :------------------ |
| `SUCCESS`    | Trial ended normally and _all_ requirements passed (or none were registered)  | Success             |
| `FAILURE`    | Trial ended normally but _at least one_ requirement returned `passed=False`   | Requirement failure |
| `TERMINATED` | A live requirement with `terminate_on_fail=True` stopped the simulation early | Requirement failure |
| `ERROR`      | An unhandled exception was raised while processing the trial                  | Error               |
| `INCOMPLETE` | Trial is still running (intermediate state)                                   | Pending             |

!!! note "Failures vs. errors"

    Job statistics (the runtime report, [`JobStatus`][mujoco_mojo.utils.statusing.JobStatus], and the Dojo monitor) keep requirement failures and errors separate: `FAILURE`/`TERMINATED` mean the run worked but missed its requirements, while `ERROR` means the run itself broke.

    Errored trials are also excluded from throughput and time-remaining estimates, since a run that crashed says nothing about how long a real trial takes.

---

## Registering requirements

There are two equivalent approaches to defining a requirement: using a decorator and direct registration.

!!! info

    It is recommended to define requirements functions before running your main simulation loop.

Both styles accept the same keyword arguments:

| Argument            | Meaning                                                                                                                                   |
| :------------------ | :---------------------------------------------------------------------------------------------------------------------------------------- |
| `name`              | Label used in results and telemetry                                                                                                       |
| `comment`           | What the check is for, in markdown, which the Dojo shows when you hover it. Left empty it is the function's docstring, and a `comment` you give always wins |
| `use_docstring`     | `False` keeps the function's docstring from becoming the comment                                                                          |
| `every`             | `None`: end-of-trial only. `N`: also evaluate every N steps during the simulation                                                         |
| `terminate_on_fail` | When `every` is set, a failing live check stops the simulation (trial fails)                                                              |
| `terminate_on_pass` | When `every` is set, a passing live check stops the simulation (trial succeeds)                                                           |
| `latch_on_fail`     | **Defaults to `True`.** When `every` is set, once the check fails it is never evaluated again (see [Latching Results](#latching-results)) |
| `latch_on_pass`     | Defaults to `False`. When `every` is set, once the check passes it is never evaluated again (see [Latching Results](#latching-results))   |
| `post_result`       | Post live results to the telemetry parquet (see below)                                                                                    |

### Decorator style

``` python
@rm.requirement()  # name inferred: "check_settle_time"
def check_settle_time(
    mojo_model: MojoModel, state: MjState, df: MojoDataFrame | None
) -> tuple[bool, str]:
    """Passes when the simulation ran for at least one second."""
    return state.data.time > 1.0, f"final sim time = {state.data.time:.3f} s"

@rm.requirement("avg_speed_ok")  # explicit name
def check_avg_speed(
    mojo_model: MojoModel, state: MjState, df: MojoDataFrame | None
) -> tuple[bool, str]:
    """Passes when the average forward speed met the per-trial target."""
    target = mojo_model.get_user_data(BumperData).min_speed
    assert df is not None
    avg = df["Bodies/Robotxvelp:x"].mean()
    assert isinstance(avg, float)
    return avg >= target, f"avg speed = {avg:.3f} m/s (target >= {target})"

```

The decorator returns the original function unchanged, so the function remains callable on its own for testing.

### Direct registration

Given an end-of-trial check:

``` python
def check_max_height(
    mojo_model: MojoModel, state: MjState, df: MojoDataFrame | None
) -> tuple[bool, str]:
    """Passes when the robot's peak height stayed under 2 m for the whole trial."""
    assert df is not None  # end-of-trial checks always receive the telemetry frame
    max_z = df["Bodies/Robot/xpos:z"].max()
    assert isinstance(max_z, float)
    return max_z < 2.0, f"max z = {max_z:.3f} m"


```

register it with `add_requirement`:

``` python
runtime_manager: RuntimeManager

runtime_manager.add_requirement(
    check_max_height
)  # name inferred: "check_max_height"
runtime_manager.add_requirement(
    check_max_height, name="max_height_ok"
)  # explicit name

with runtime_manager as rm:
    for _ in range(10_000):
        rm.step(state)

# the requirement is checked here upon leaving the with block!
```

---

## Live checks

By default (`every=None`), requirements are evaluated once at end of trial. Set `every=N` to also run the check inside `step()` every N steps:

``` python
@rm.requirement(every=100)
def upright(
    mojo_model: MojoModel, state: MjState, df: MojoDataFrame | None
) -> tuple[bool, str]:
    """Passes while the base stays above 5 cm."""
    # df is None during live checks; use state directly
    z_up = float(state.data.qpos[2])
    return z_up > 0.05, f"base height = {z_up:.3f} m"

```

- `every=N`: evaluate every N steps. Useful for expensive checks or when only coarse monitoring is needed
- `df` is always `None` during live calls; use `state` for real-time values or cache key values in your `mojo_model.user_data` object
- Returning `None` means no verdict yet, for example "reached the goal" before the goal is reachable, so an unfinished objective is not mistaken for a violation.
- It never posts telemetry, fails the requirement (see the note below), or triggers `terminate_on_fail`/`terminate_on_pass`.
- It is still recorded for that sim time, so `last_passed()` can tell "evaluated, no verdict yet" from "not evaluated at this step".
- Unless `post_result=False`, each `True`/`False` verdict is recorded in the telemetry parquet as `Requirements/{name}:result` (`1.0` passed, `0.0` failed), so you can plot it in the Dojo beside other signals, where the two values are labeled `PASS` and `FAIL`.
- The last known verdict is re-posted on steps with no evaluation or no verdict, so the signal is continuous.

???+ note "Note: Failed Live Requirement"

    **A live requirement that explicitly fails (returns `False`) at any point during the run is failed for the trial**, even if it passes again by end of trial. `None` verdicts never trigger this.

    Since `latch_on_fail` [defaults to `True`](#latching-results), the function stops being called right after that first failure, and the recorded message reads `latched failed at t=...`. Pass `latch_on_fail=False` to keep evaluating after a failure. The message then reports how many live checks failed, when the first failure occurred, and the end-of-trial result.

### Reacting to Live Results in the Loop

Live results are cached by simulation time, so your control code can read the outcome of the most recent evaluation at no additional cost:

``` python
for _ in range(10_000):
    rm.step(state)
    # returns the cached live result at the current sim time, or None if
    # there is no verdict yet. Pass the function itself (returned
    # unchanged by the decorator) instead of retyping its name.
    if rm.last_passed(upright, state) is False:
        apply_recovery(state)
```

### Early termination

#### On Failure

Add `terminate_on_fail=True` to stop the simulation as soon as a live check fails:

``` python
@rm.requirement(every=50, terminate_on_fail=True)
def upright(
    mojo_model: MojoModel,
    state: MjState,
    df: MojoDataFrame | None,
) -> tuple[bool, str]:
    """Terminates the trial if the robot falls over."""
    return float(state.data.qpos[2]) > 0.05, "robot fell over"

try:
    for _ in range(10_000):
        rm.step(state)
except RequirementTerminated as e:
    print(f"stopped early: {e}")
```

When the check fails, [`RuntimeManager.step()`][mujoco_mojo.runtime.runtime_manager.RuntimeManager.step] raises [`RequirementTerminated`][mujoco_mojo.runtime.requirements_manager.RequirementTerminated] (a subclass of [`SimulationStopped`][mujoco_mojo.runtime.requirements_manager.SimulationStopped], so existing handlers keep working), which unwinds the simulation loop.

- The trial is marked [`Completion.TERMINATED`][mujoco_mojo.utils.statusing.Completion.TERMINATED].
- End-of-trial evaluation still runs, so every requirement appears in `requirements.json`.
- If several terminating requirements fail on the same step, all are evaluated and their messages are combined into the one exception.
- In an [optimization](../optimization/optimization.md), the objective does not score the trial, which counts as a failed one.

#### On Success

The mirror image: add `terminate_on_pass=True` to stop the simulation as soon as a live check passes, without spending the rest of the simulation budget. Combine it with `None` verdicts so the waiting period is not counted as a failure:

``` python
@rm.requirement(every=25, terminate_on_pass=True)
def reached_goal(
    mojo_model: MojoModel, state: MjState, df: MojoDataFrame | None
) -> tuple[bool | None, str]:
    """Ends the trial successfully once the base gets within 10 cm of the goal."""
    handoff = mojo_model.get_user_data(BumperData)

    goal = np.asarray(handoff.goal_position)
    dist = float(np.linalg.norm(handoff.base.rt_xipos(state) - goal))

    if dist < 0.1:
        return True, f"goal reached at t={state.data.time:.2f} s"

    # None: no verdict yet; being far from the goal mid-run is not a failure
    return None, f"distance to goal = {dist:.2f} m"

try:
    for _ in range(100_000):
        rm.step(state)
except RequirementSatisfied as e:
    print(f"success, ending early: {e}")
```

When the check passes, [`RuntimeManager.step()`][mujoco_mojo.runtime.runtime_manager.RuntimeManager.step] raises [`RequirementSatisfied`][mujoco_mojo.runtime.requirements_manager.RequirementSatisfied] (also a subclass of [`SimulationStopped`][mujoco_mojo.runtime.requirements_manager.SimulationStopped]). Unlike `terminate_on_fail=True`, this is a **normal completion**: end-of-trial evaluation runs as usual and the trial is marked `SUCCESS` (or `FAILURE` if some _other_ requirement failed), not `TERMINATED`. An optimization's objective scores it like any other.

If a failing terminator and a passing one fire on the same step, the failure wins and the trial terminates as a failure.

!!! note

    Only requirements with `every` set and `terminate_on_fail=True`/`terminate_on_pass=True` can stop the simulation early. Non-terminating live checks let it continue.

### Latching Results

Latching is for a requirement that is expensive to keep checking once it has passed or failed. `latch_on_pass` and `latch_on_fail` lock in a verdict the first time the check produces it. The function is never called again, live or at end of trial, and the locked-in result is replayed for free. Each can be set independently.

They are not symmetric, though:

- `latch_on_fail`: Any live failure already dooms the trial for that requirement (see the note above), so locking it in does not change the outcome. It only saves calls to `fn`. Because of that, **`latch_on_fail` defaults to `True`**. Pass `latch_on_fail=False` to keep the function running after a failure, for example for its own logging or side effects.
- `latch_on_pass`: Without it, a requirement that passes once but fails on a later evaluation is still failed for the trial. With it, the check is never run again once it passes, so the requirement stays passed. This is the only way to get "once passed, stays passed" without ending the simulation via `terminate_on_pass`. Because it can hide a real later violation, **`latch_on_pass` defaults to `False`** and must be opted into.

Latching logs one debug line when it locks in ("requirement 'x' latched pass/fail at t=..."), not on every step that replays the verdict.

``` python
# latch_on_fail=True is the default; spelled out here for symmetry with
# latch_on_pass, which must be opted into explicitly
@rm.requirement(every=23, latch_on_pass=True, latch_on_fail=True)
def check_expensive_requirement(
    mojo_model: MojoModel, state: MjState, df: MojoDataFrame | None
) -> tuple[bool | None, str]:
    """Runs a very expensive function."""
    value = very_expensive_function(state)

    if value < 2.7128:
        # check_expensive_requirement will always return this value
        return False, "Expensive function was below Euler's number"
    elif value > 2 * 3.1415:
        # check_expensive_requirement will always return this value
        return True, "Expensive function was above 2 pi!"

    # check_expensive_requirement will be run again in 23 timesteps
    return None, "Requirement neither passed nor failed"

```

---

## Metrics

A **metric** is a number measured at the end of a trial, such as a peak height or a settle time. A requirement says whether a trial passed, while a metric keeps the number itself, which you can compare against the trial's inputs.

``` python
us = mojo_model.us  # the unit system `generate()` set
assert us is not None

# with a limit: the number is recorded, and the trial must stay within it
@rm.metric(
    unit=us.inch,
    upper=12 * us.inch,
    direction=Direction.MINIMIZE,  # lower is better, which the Dojo starts from
    comment="The greatest height of the robot over the whole trial.",
)
def peak_height(
    mojo_model: MojoModel, state: MjState, df: MojoDataFrame | None
) -> float:
    """The greatest height of the robot over the whole trial."""
    assert df is not None
    max_z = df["Bodies/Robot/xpos:z"].max()
    assert isinstance(max_z, float)
    return max_z  # in model units, which Mojo converts to inches

# without one: only a number
@rm.metric(unit=us.s, comment="How long the trial ran.")
def final_time(
    mojo_model: MojoModel, state: MjState, df: MojoDataFrame | None
) -> float:
    """How long the trial ran."""
    return state.data.time

```

The function takes the same arguments as a requirement and returns a number in model units, or `None` when the trial has none to give. It runs once, when the trial ends, unless it is [checked live](#live-metrics). [`add_metric`][mujoco_mojo.runtime.runtime_manager.RuntimeManager.add_metric] registers one without the decorator.

- `lower` and `upper` are limits in model units. A metric with either one is also a requirement: it counts toward the trial's [completion](#completion-states), appears with the other requirements, and fails if it has no number. Since registration happens inside `runtime`, a limit can differ from trial to trial.
- A metric without limits cannot fail a trial.
- `direction` says which way is better, `Direction.MINIMIZE` or `Direction.MAXIMIZE`. It is only recorded, so it changes neither a verdict nor an optimization's search, and the Dojo's Pareto Front starts from it, while the person looking can switch it.
- `comment` says what the number measures, in markdown. The Dojo shows it when you hover the metric in its pickers, as it does an input's `comment`. Left empty it is the function's docstring, which `use_docstring=False` turns off.

Mojo writes the requirement message of a metric with limits from its value and limits. To have your own message appear, return `(value, message)` instead of just a `value`.

``` python
@rm.metric(
    lower=0.05,
    direction=Direction.MAXIMIZE,
    comment="The lowest height of the chassis over the whole trial.",
)
def ground_clearance(
    mojo_model: MojoModel, state: MjState, df: MojoDataFrame | None
) -> tuple[float, str]:
    """The lowest height of the chassis over the whole trial."""
    assert df is not None
    lowest = df["Bodies/Chassis/xpos:z"].min()
    assert isinstance(lowest, float)
    when = df.filter(df["Bodies/Chassis/xpos:z"] == lowest)[TIME_COLUMN_NAME][0]
    return lowest, f"lowest at t={when:.2f} s: {lowest:.3f} m"

```

### Live metrics

A metric also takes `every`, `terminate_on_fail`, `terminate_on_pass`, `latch_on_fail`, `latch_on_pass` and `post_result`, which work as they do for a [requirement](#live-checks). With `every` set, the function also runs during the simulation, where `df` is `None`, so it has to measure from `state` there.

``` python
@rm.metric(unit=us.inch, upper=12 * us.inch, every=50)
def height(
    mojo_model: MojoModel, state: MjState, df: MojoDataFrame | None
) -> float:
    """The height of the base now, or its greatest over the whole trial."""
    if df is None:  # a live check
        return float(state.data.qpos[2])
    max_z = df["Bodies/Robot/xpos:z"].max()
    assert isinstance(max_z, float)
    return max_z

```

The number is posted as `Requirements/{name}:value`, in the metric's unit, and a metric with limits also posts `Requirements/{name}:result`. A limit broken at any point fails the trial, even when the final number is within it. A latch locks in only the verdict, so the number is still measured, both during the run and when the trial ends.

Control code can read the latest live number with [`last_value`][mujoco_mojo.runtime.runtime_manager.RuntimeManager.last_value], and the latest verdict with `last_passed`:

``` python
for _ in range(10_000):
    rm.step(state)
    # the latest live number, in the metric's unit, or None before the first
    height_now = rm.last_value(height)
    if height_now is not None and height_now > 10:
        apply_recovery(state)
```

A trial that a requirement ended early still measures its metrics, over the shorter history. A trial that raised an error has none.

The results are available using the manager:

``` python
for result in rm.metric_results:
    print(result.name, result.value, result.unit)
```

An [objective function](../optimization/optimization.md#the-objective-function-contract) reads them with [`load_metrics`][mujoco_mojo.runtime.metric.load_metrics], giving it the telemetry path. Only a unit's name is saved, so also give it `mojo_model.us` to convert with the loaded `unit`:

``` python
def objective(mojo_model: MojoModel, telemetry: Path, state: MjState) -> float:
    """Scores a trial by how high the robot got."""
    peak = load_metrics(telemetry, mojo_model.us)["peak_height"]
    if peak.value is None:  # the metric gave no number
        return float("-inf")
    assert peak.unit is not None
    # `value` is in the metric's unit, so this is the height in model units
    return peak.value * peak.unit


```

They are also stored on [`TrialStatus`][mujoco_mojo.utils.statusing.TrialStatus] and written to `metrics.json` in the trial directory:

``` json
[
  {
    "name": "peak_height",
    "value": 9.84,
    "unit": { "name": "inch" },
    "lower": null,
    "upper": 12.0,
    "direction": "minimize",
    "comment": "The greatest height of the robot over the whole trial.",
    "message": "",
    "verdict": true
  }
]
```

---

## Accessing results

### In-process

After the `with runtime_manager` block exits, the results are available directly on the manager:

``` python
for result in rm.requirement_results:
    print(result.name, result.passed, result.message)
```

### Per-Trial JSON

After each trial, Mojo writes a `requirements.json` to the trial directory:

``` json
[
  { "name": "max_height_ok", "passed": true, "message": "max z = 1.73 m" },
  {
    "name": "avg_speed_ok",
    "passed": false,
    "message": "avg speed = 0.41 m/s (target >= 0.5)"
  }
]
```

### Runtime Report

The standard Mojo job runner aggregates results across all trials. The generated `MOJO_RUNTIME_REPORT.md` includes a per-requirement table and pass/fail counters.

### Dojo

The Dojo monitor separates successes, requirement failures, and errors in its chips, progress bar, and timeline chart. This provides a graphical way to quickly identify trials with failed requirements.

- **Monitor** provides a way to view the job requirements at a glance via the top level summary, callouts for the individual trials, and a timeline chart to indicate if any failures are time based
- **Mosaic** provides a tabular view for a particular trial in the `Trial Execution` expander which includes any of the logs provided for verdicts

---

## Using `user_data` in checks

Because the `model` argument is the full [`MojoModel`][mujoco_mojo.mojo_model.MojoModel], you can access your handoff data to make requirements parametric per-trial. Define your handoff model:

``` python
class BumperData(UserData):
    """Handoff data written during `generate()` and read back inside requirement checks."""

    min_speed: float = 0.5
    min_ground_clearance: float = 0.02
    goal_position: tuple[float, float, float] = (0.0, 0.0, 0.0)
    base: Body


```

then read it back with `get_user_data` inside the check:

``` python
@rm.requirement("clearance_ok")
def check_clearance(
    mojo_model: MojoModel, state: MjState, df: MojoDataFrame | None
) -> tuple[bool, str]:
    """Passes if the chassis never dipped below the generated clearance threshold."""
    min_clearance = mojo_model.get_user_data(BumperData).min_ground_clearance
    assert df is not None
    lowest_z = df["Bodies/Chassis/xpos:z"].min()
    assert isinstance(lowest_z, float)
    return (
        lowest_z >= min_clearance,
        f"min z = {lowest_z:.4f} (threshold = {min_clearance})",
    )

```

This makes the same check automatically adapt to each trial's generated configuration.

---

## Using `state` for final-state checks

End-of-trial requirements receive the last state the simulation reached, which is useful for checking where things ended up without needing the full telemetry:

``` python
@rm.requirement("reached_goal")
def check_goal(
    mojo_model: MojoModel, state: MjState, df: MojoDataFrame | None
) -> tuple[bool, str]:
    """Passes if the base finished within 10 cm of the goal position."""
    handoff = mojo_model.get_user_data(BumperData)

    goal = np.asarray(handoff.goal_position)
    dist = float(np.linalg.norm(handoff.base.rt_xipos(state) - goal))

    return dist < 0.1, f"final distance to goal = {dist:.3f} m"

```

---

!!! success

    You now know the ins and outs of using automated requirement evaluation to cleanly trigger simulation shutdowns and more easily gain insight on simulation performance!
