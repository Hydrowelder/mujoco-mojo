# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""A job as a table with a row for each trial: what it drew of each input, what it measured, which requirements it passed, and how it ended. `read_job_table` reads one from a workdir, and `mujoco_mojo.utils.post_processing.output_statistics` plots it with Trendify.

```python
table = mojo.utils.job_table.read_job_table(Path("mojo-models"))
table.data  # a Polars DataFrame
table.correlations()
table.pass_rates()
table.any_effects()
table.rule("metric:peak_height")
table.input_pairs("metric:peak_height")
table.percentile_bounds(coverage=0.99)
```
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np
import polars as pl
import stochas
from pydantic import BaseModel, ConfigDict, Field

from mujoco_mojo.settings import MujocoMojoSettings
from mujoco_mojo.stochas import NOMINAL_TRIAL_NUM, ureg
from mujoco_mojo.typing import Direction
from mujoco_mojo.utils.curve_fits import Level
from mujoco_mojo.utils.defaults import NAMED_VALUES_FNAME
from mujoco_mojo.utils.dependence import any_effects
from mujoco_mojo.utils.input_groups import GroupSearch
from mujoco_mojo.utils.layers.dojo.trial_dists import (
    extract_sampled_labels,
    extract_sampled_values,
    read_distributions,
    read_named_values,
    sampled_values_of_trials,
)
from mujoco_mojo.utils.log import get_logger
from mujoco_mojo.utils.rules import MIN_TRIALS, Rule, find_pass_rule, find_rule
from mujoco_mojo.utils.statusing import (
    TRIAL_STATUS_FNAME,
    Completion,
    MetricResult,
    RequirementResult,
    TrialStatus,
)

__all__ = [
    "CONFIDENCE",
    "DESIGN_VARIABLES_NOTE",
    "PAIRING_ADDS",
    "CheckSettings",
    "JobColumn",
    "JobTable",
    "TrialCache",
    "Verdict",
    "default_allowed_failures",
    "default_confidence",
    "further_trials_text",
    "input_columns",
    "noise_floor",
    "pass_allowance",
    "pass_bounds",
    "read_job_table",
    "rounded_down",
    "share_interval",
    "trade_off_levels",
    "trials_needed",
    "trials_to_show",
]

logger = get_logger(__name__)

CONFIDENCE = 0.95
"""Confidence of the chance tests: a correlation or dependence stands out from chance when unrelated columns would reach it less often than `1 - CONFIDENCE`. A requirement's verdict and a metric's bounds take theirs from `default_confidence`."""

DESIGN_VARIABLES_NOTE = "Design variables are left out, since the optimizer chooses them rather than drawing them at random."
"""What to say beside an optimization's correlations, which are of the inputs it drew from distributions."""

MAX_INPUT_SIZE = 12
"""The most numbers one draw of an input can hold and still get a column for each. A larger one, such as a noise history, is left out."""

PAIRING_ADDS = 0.05
"""How much more of a metric two inputs have to explain together than the better one alone for the pair to be worth a look."""

# the shares of all trials a percentile bound is given for when none is asked for, the first there are trials for
_USUAL_COVERAGES = (0.99, 0.95, 0.9)

# where a trade-off's lines are drawn on a metric without limits, when no value is asked for
_GUIDE_QUANTILES = (0.1, 0.5, 0.9)

type Kind = Literal["input", "metric", "requirement"]

CORRELATION_SCHEMA = {
    "input": pl.String,
    "output": pl.String,
    "r": pl.Float64,
    "trials": pl.Int64,
    "noise_floor": pl.Float64,
}

PASS_RATE_SCHEMA = {
    "requirement": pl.String,
    "passed": pl.Int64,
    "trials": pl.Int64,
    "pass_rate": pl.Float64,
    "lower_bound": pl.Float64,
    "upper_bound": pl.Float64,
    "no_verdict": pl.Int64,
    "of_trials": pl.Int64,
    "allowed": pl.Int64,
    "verdict": pl.String,
    "more": pl.Int64,
    "more_failures": pl.Int64,
}

type Verdict = Literal["met", "open", "missed"]
"""Whether a requirement is `met`, its least pass probability reaching the one asked, or is not: `open` while there are too few trials to tell, and `missed` when they show it falls short."""

ANY_EFFECT_SCHEMA = {
    "input": pl.String,
    "output": pl.String,
    "strength": pl.Float64,
    "p_value": pl.Float64,
    "trials": pl.Int64,
}

INPUT_PAIR_SCHEMA = {
    "first": pl.String,
    "second": pl.String,
    "together": pl.Float64,
    "alone": pl.Float64,
    "trials": pl.Int64,
}

PERCENTILE_SCHEMA = {
    "metric": pl.String,
    "coverage": pl.Float64,
    "confidence": pl.Float64,
    "under": pl.Float64,
    "over": pl.Float64,
    "trials": pl.Int64,
    "needed": pl.Int64,
    "left_out": pl.Int64,
}


class CheckSettings(BaseModel):
    """How a requirement was checked: the settings it was registered with. See `statusing.RequirementResult`."""

    model_config = ConfigDict(frozen=True, use_attribute_docstrings=True)

    every: int | None
    """Steps between live checks, `None` for a check only at the end of a trial."""

    terminate_on_fail: bool
    """Whether a failing live check ends the trial."""

    terminate_on_pass: bool
    """Whether a passing live check ends the trial."""

    latch_on_fail: bool
    """Whether the check stops once it first fails."""

    latch_on_pass: bool
    """Whether the check stops once it first passes."""

    varies: list[str] = Field(default_factory=list)
    """Names of the settings above that differ between trials, whose value here is the first trial's."""


class JobColumn(BaseModel):
    """What one column of a job table holds."""

    model_config = ConfigDict(frozen=True, use_attribute_docstrings=True)

    kind: Kind
    """Whether the column is an input's draws, a metric, or a requirement's verdicts."""

    name: str
    """Name of the input, metric, or requirement. An input that draws several numbers has a column for each, named like `position[0]`."""

    label: str
    """The name to show, with the unit if there is one. No two inputs or metrics share it."""

    category: str | None = None
    """Category of an input."""

    distribution: str | None = None
    """Name of the distribution an input's column holds draws of."""

    unit: str | None = None
    """Unit of the column's numbers, which for an input is the unit its distribution was declared in."""

    lower: float | None = None
    """A metric's lower limit, when every trial has the same."""

    upper: float | None = None
    """A metric's upper limit, when every trial has the same."""

    limits_vary: bool = False
    """Whether a metric's limits differ from trial to trial."""

    direction: Direction | None = None
    """Which way is better for a metric, as its first trial's result declared it. `None` when it did not, and for an optimization's scores, whose direction is the job's."""

    description: str | None = None
    """What the column holds, for the pickers to show beside its name: a metric's description as its first trial's result gave it, and an input's distribution `comment`. `None` when there is none."""

    checks: CheckSettings | None = None
    """How a requirement was checked."""

    is_score: bool = False
    """Whether the column is an optimization's scores."""

    @property
    def key(self) -> str:
        """The column's name in the table, such as `metric:peak_height`."""
        return f"{self.kind}:{self.name}"


def default_confidence() -> float:
    """How sure to be of a requirement's verdict or a metric's bound when no confidence is asked for: the `statistics.confidence` setting."""
    return MujocoMojoSettings().statistics.confidence


def default_allowed_failures() -> int:
    """The failures a requirement's number of trials is planned around when none are asked for: the `statistics.allowed_failures` setting."""
    return MujocoMojoSettings().statistics.allowed_failures


def noise_floor(trials: int) -> float:
    """The size a rank correlation of this many trials has to reach to stand out from chance, at `CONFIDENCE`. Unrelated columns exceed it about one time in twenty."""
    from scipy import stats

    if trials < 2:
        return math.inf
    return float(stats.norm.ppf(0.5 + CONFIDENCE / 2)) / math.sqrt(trials - 1)


def trials_needed(coverage: float, confidence: float = CONFIDENCE) -> int:
    """The fewest trials that can bound the share `coverage` of all possible ones, with a confidence of `confidence`."""
    for name, value in (("coverage", coverage), ("confidence", confidence)):
        if not 0 < value < 1:
            raise ValueError(f"A {name} is between 0 and 1, not {value}")
    return math.ceil(math.log(1 - confidence) / math.log(coverage))


def share_interval(
    count: int, trials: int, confidence: float = CONFIDENCE
) -> tuple[float, float]:
    """The range the probability of something lies in, with a confidence of `confidence`, when it happened in `count` of `trials` random trials (Clopper-Pearson, both sides)."""
    from scipy import stats

    if not 0 < confidence < 1:
        raise ValueError(f"A confidence is between 0 and 1, not {confidence}")
    tail = (1 - confidence) / 2
    low = float(stats.beta.ppf(tail, count, trials - count + 1)) if count else 0.0
    high = (
        float(stats.beta.ppf(1 - tail, count + 1, trials - count))
        if count < trials
        else 1.0
    )
    return low, high


def rounded_down(share: float) -> float:
    """A share to six places, rounded down, so a lower bound never reads as reaching what it falls short of."""
    return math.floor(share * 1e6) / 1e6


def pass_bounds(
    passed: int, trials: int, confidence: float = CONFIDENCE
) -> tuple[float, float]:
    """The least and the most the probability of passing is, each by itself with a confidence of `confidence`, when `passed` of `trials` random trials passed (Clopper-Pearson, one sided)."""
    from scipy import stats

    if not 0 < confidence < 1:
        raise ValueError(f"A confidence is between 0 and 1, not {confidence}")
    least = (
        float(stats.beta.ppf(1 - confidence, passed, trials - passed + 1))
        if passed
        else 0.0
    )
    most = (
        float(stats.beta.ppf(confidence, passed + 1, trials - passed))
        if passed < trials
        else 1.0
    )
    return least, most


def trials_to_show(
    failures: int, probability: float, confidence: float = CONFIDENCE
) -> int:
    """The fewest random trials, `failures` of them failed, that show the probability of passing is at least `probability`, with a confidence of `confidence`."""
    # with no failures there is a formula, and each failure only takes more
    enough = max(trials_needed(probability, confidence), failures + 1)
    if not failures:
        return enough
    short = enough - 1
    while pass_bounds(enough - failures, enough, confidence)[0] < probability:
        short, enough = enough, 2 * enough
    while enough - short > 1:
        middle = (short + enough) // 2
        if pass_bounds(max(middle - failures, 0), middle, confidence)[0] < probability:
            short = middle
        else:
            enough = middle
    return enough


def pass_allowance(
    trials: int, probability: float, confidence: float = CONFIDENCE, failures: int = 0
) -> tuple[int, int]:
    """A number of random trials, and the most of them that can fail and still show the probability of passing is at least `probability`, with a confidence of `confidence`. The number is `trials`, or when those are too few to allow `failures` of them, the fewest that could."""
    of = max(trials, trials_to_show(failures, probability, confidence))
    allowed, too_many = failures, of
    while too_many - allowed > 1:
        middle = (allowed + too_many) // 2
        if pass_bounds(of - middle, of, confidence)[0] >= probability:
            allowed = middle
        else:
            too_many = middle
    return of, allowed


def further_trials_text(more: int, more_failures: int) -> str:
    """The further trials that would meet a requirement, such as `203 more passes`, or `532 more trials, of which 2 may fail`."""
    if more_failures:
        return f"{more} more trials, of which {more_failures} may fail"
    return f"{more} more passes"


def trade_off_levels(
    lower: float | None,
    upper: float | None,
    values: Sequence[float],
    target: float | None = None,
) -> list[Level]:
    """The values of a metric worth a line on a map of two inputs: its limits and `target`, or without any of them a few of the values measured."""
    asked = (("lower limit", lower), ("upper limit", upper), ("target", target))
    levels = [Level(name=name, y=at) for name, at in asked if at is not None]
    if levels or len(values) == 0:
        return levels
    return [
        Level(name="guide", y=float(f"{at:.3g}"))
        for at in np.quantile(values, _GUIDE_QUANTILES)
    ]


class JobTable(BaseModel):
    """The trials of a job as a table, and the statistics of it."""

    model_config = ConfigDict(
        frozen=True, arbitrary_types_allowed=True, use_attribute_docstrings=True
    )

    data: pl.DataFrame
    """A row for each trial, in trial order, with `trial`, `completion`, and a column for each of `columns` under its `key`. A trial with nothing to put in a column has a null there."""

    columns: list[JobColumn]
    """The inputs, then the metrics, then the requirements."""

    def of_kind(self, kind: Kind) -> list[JobColumn]:
        """The columns of one kind, in table order."""
        return [column for column in self.columns if column.kind == kind]

    def finished(self, include_terminated: bool = False) -> pl.DataFrame:
        """The rows of the trials with results. Errored trials have none.

        Args:
            include_terminated: Also keep trials a requirement terminated. Their metrics were measured over a shorter run.

        Returns:
            The rows.

        """
        kept = [Completion.SUCCESS, Completion.FAILURE]
        if include_terminated:
            kept.append(Completion.TERMINATED)
        return self.data.filter(
            pl.col("completion").is_in([completion.value for completion in kept])
        )

    def nominal(self, include_terminated: bool = False) -> pl.DataFrame:
        """The nominal trial's row, which is shown beside the statistics and not counted in them, since it was chosen rather than drawn at random. Empty when it has no results.

        Args:
            include_terminated: Also give it when a requirement terminated it.

        Returns:
            The row, or an empty frame.

        """
        return self.finished(include_terminated).filter(
            pl.col("trial") == NOMINAL_TRIAL_NUM
        )

    def sampled(self, include_terminated: bool = False) -> pl.DataFrame:
        """The rows statistics are taken from: every finished trial but the nominal one, which was not drawn at random.

        Args:
            include_terminated: Also keep trials a requirement terminated. Their metrics were measured over a shorter run.

        Returns:
            The rows.

        """
        return self.finished(include_terminated).filter(
            pl.col("trial") != NOMINAL_TRIAL_NUM
        )

    def numeric_inputs(self) -> list[JobColumn]:
        """The inputs that draw numbers, which the statistics of inputs are of."""
        return [c for c in self.of_kind("input") if self.data[c.key].dtype.is_float()]

    def correlations(self, include_terminated: bool = False) -> pl.DataFrame:
        """The Spearman rank correlation of each numeric input with each metric and requirement, where a pass counts as 1 and a fail as 0.

        A pair is left out when fewer than three trials have both, or either never changes.

        Args:
            include_terminated: Also use terminated trials for metrics. Requirements always use them, since termination is one of their outcomes.

        Returns:
            Columns `input` and `output` (column keys), `r`, `trials`, and `noise_floor`, the size `r` has to reach to stand out from chance.

        """
        from scipy import stats

        rows: list[dict[str, Any]] = []
        inputs = self.numeric_inputs()
        for output in [*self.of_kind("metric"), *self.of_kind("requirement")]:
            trials = self.sampled(include_terminated or output.kind == "requirement")
            for source in inputs:
                pairs = trials.select(
                    x=pl.col(source.key), y=pl.col(output.key).cast(pl.Float64)
                ).filter(pl.col("x").is_finite(), pl.col("y").is_finite())
                if (
                    pairs.height < 3
                    or pairs["x"].n_unique() < 2
                    or pairs["y"].n_unique() < 2
                ):
                    continue
                r = np.corrcoef(
                    stats.rankdata(pairs["x"].to_numpy()),
                    stats.rankdata(pairs["y"].to_numpy()),
                )[0, 1]
                rows.append(
                    {
                        "input": source.key,
                        "output": output.key,
                        "r": float(r),
                        "trials": pairs.height,
                        "noise_floor": noise_floor(pairs.height),
                    }
                )
        return pl.DataFrame(rows, schema=CORRELATION_SCHEMA)

    def any_effects(self, include_terminated: bool = False) -> pl.DataFrame:
        """How much each metric and requirement depends on each numeric input in any way, of which `correlations` only sees a steady rise or fall. See `mujoco_mojo.utils.dependence`.

        Args:
            include_terminated: Also use terminated trials for metrics. Requirements always use them.

        Returns:
            Columns `input` and `output` (column keys), `strength` from 0 to 1, `p_value`, and `trials`. A pair is left out with fewer than `dependence.MIN_TRIALS` trials, or when either never changes.

        """
        rows: list[dict[str, Any]] = []
        inputs = self.numeric_inputs()
        for output in [*self.of_kind("metric"), *self.of_kind("requirement")]:
            trials = self.sampled(include_terminated or output.kind == "requirement")
            found = any_effects(
                [trials[source.key].to_numpy() for source in inputs],
                trials[output.key].cast(pl.Float64).to_numpy(),
            )
            rows.extend(
                {"input": source.key, "output": output.key, **effect.model_dump()}
                for source, effect in zip(inputs, found)
                if effect is not None
            )
        return pl.DataFrame(rows, schema=ANY_EFFECT_SCHEMA)

    def group_search(
        self, metric: str, size: int = 2, include_terminated: bool = False
    ) -> GroupSearch:
        """A search for the groups of numeric inputs that explain most of a metric, by a low order surface fitted over each group. Nothing is fitted until it is advanced. See `mujoco_mojo.utils.input_groups`.

        Args:
            metric: Column key of the metric, such as `metric:peak_height`.
            size: How many inputs a group has.
            include_terminated: Also use the metrics of terminated trials.

        Returns:
            The search.

        """
        trials = self.sampled(include_terminated)
        return GroupSearch(
            inputs={c.key: trials[c.key].to_numpy() for c in self.numeric_inputs()},
            values=trials[metric].to_numpy(),
            size=size,
            chance=1 - CONFIDENCE,
        )

    def input_pairs(
        self, metric: str, include_terminated: bool = False
    ) -> pl.DataFrame:
        """How much of a metric's variation each two numeric inputs explain together, by a low order surface fitted over the pair. See `mujoco_mojo.utils.curve_fits.explained_share`.

        Args:
            metric: Column key of the metric, such as `metric:peak_height`.
            include_terminated: Also use the metrics of terminated trials.

        Returns:
            Columns `first` and `second` (input keys), the one that explains more by itself being `first`, `together`, `alone`, which is what `first` explains by itself, and `trials`, the pair that explains most coming first. Both shares are from 0 to 1.

        """
        search = self.group_search(metric, 2, include_terminated)
        search.advance()
        return pl.DataFrame(
            [
                {
                    "first": first,
                    "second": second,
                    "together": together,
                    "alone": alone,
                    "trials": trials,
                }
                for (first, second), (alone, together), trials in search.leading()
            ],
            schema=INPUT_PAIR_SCHEMA,
        )

    def rule(
        self, output: str, include_terminated: bool = False
    ) -> tuple[Rule, list[int]] | None:
        """A rule of thumb for how the numeric inputs work together on a metric or a requirement: a formula, what each input is worth in it, and where trials pass. See `mujoco_mojo.utils.rules`.

        Args:
            output: Column key of a metric or requirement, such as `metric:peak_height`.
            include_terminated: Also use terminated trials for a metric. Requirements always use them.

        Returns:
            The rule and the trial number of each of its points, or `None` when there is no such output, too few trials, or no input explains it beyond chance.

        """
        column = next((c for c in self.columns if c.key == output), None)
        if column is None or column.kind == "input":
            return None
        include_terminated = include_terminated or column.kind == "requirement"
        known = pl.col(output).is_not_null()
        if column.kind == "metric":
            known = pl.col(output).is_finite()
        trials = self.sampled(include_terminated).filter(known)
        # an input most trials lack would leave too few of them
        inputs = [
            c
            for c in self.numeric_inputs()
            if trials[c.key].drop_nulls().n_unique() > 1
            and trials[c.key].is_finite().sum() >= 0.9 * trials.height
        ]
        if not inputs:
            return None
        finite = [pl.col(c.key).is_finite() for c in inputs]
        trials = trials.filter(finite)
        if trials.height < MIN_TRIALS:
            return None
        across = np.column_stack([trials[c.key].to_numpy() for c in inputs])
        names = [c.name for c in inputs]
        first = self.nominal(include_terminated).filter(finite)
        nominal = [first[c.key][0] for c in inputs] if first.height else None
        if column.kind == "requirement":
            rule = find_pass_rule(
                across, names, trials[output].to_numpy(), nominal=nominal
            )
        else:
            rule = find_rule(
                across,
                names,
                trials[output].to_numpy(),
                outcome=column.name,
                lower=None if column.limits_vary else column.lower,
                upper=None if column.limits_vary else column.upper,
                nominal=nominal,
            )
        return None if rule is None else (rule, [int(n) for n in trials["trial"]])

    def default_coverage(
        self, confidence: float | None = None, include_terminated: bool = False
    ) -> float:
        """The share of all possible trials a requirement or bound is held to when none is asked for: the `statistics.pass_probability` setting, or when that is 0, the highest of 0.99, 0.95 and 0.9 the job has the trials for, and 0.99 when it has too few for any."""
        if asked := MujocoMojoSettings().statistics.pass_probability:
            return asked
        if confidence is None:
            confidence = default_confidence()
        most = self.sampled(include_terminated).height
        return next(
            (c for c in _USUAL_COVERAGES if most >= trials_needed(c, confidence)),
            _USUAL_COVERAGES[0],
        )

    def errored(self) -> int:
        """How many trials besides the nominal one errored, and so have no results."""
        return self.data.filter(
            pl.col("trial") != NOMINAL_TRIAL_NUM,
            pl.col("completion") == Completion.ERROR.value,
        ).height

    def percentile_bounds(
        self,
        coverage: float | None = None,
        include_terminated: bool = False,
        confidence: float | None = None,
    ) -> pl.DataFrame:
        """For each metric, a value that the share `coverage` of all possible trials stays under, and one it stays over, each with a confidence of `confidence`.

        A bound is one of the measured values, chosen by how many there are, so nothing is assumed about how the metric is distributed. It takes at least `trials_needed(coverage, confidence)` of them.

        Args:
            coverage: The share of all possible trials a bound holds, between 0 and 1. `None` is `default_coverage`.
            include_terminated: Also bound the metrics of terminated trials.
            confidence: How sure to be of each bound, between 0 and 1. `None` is `default_confidence`.

        Returns:
            Columns `metric` (its name), `coverage`, `confidence`, `under` and `over` (null with too few trials), `trials`, `needed`, and `left_out`, which counts the ended trials besides the nominal one that a bound says nothing about: they errored, were terminated, or recorded no value.

        """
        from scipy import stats

        if confidence is None:
            confidence = default_confidence()
        if coverage is None:
            coverage = self.default_coverage(confidence, include_terminated)
        needed = trials_needed(coverage, confidence)
        ended = self.data.filter(
            pl.col("trial") != NOMINAL_TRIAL_NUM,
            pl.col("completion") != Completion.INCOMPLETE.value,
        ).height
        rows: list[dict[str, Any]] = []
        for column in self.of_kind("metric"):
            measured = self.sampled(include_terminated)[column.key].drop_nulls()
            values = np.sort(measured.filter(measured.is_finite()).to_numpy())
            under = over = None
            if values.size >= needed:
                # how far in from the largest value the bound can be taken
                rank = int(stats.binom.ppf(confidence, values.size, coverage)) + 1
                under = float(values[rank - 1])
                over = float(values[values.size - rank])
            rows.append(
                {
                    "metric": column.name,
                    "coverage": coverage,
                    "confidence": confidence,
                    "under": under,
                    "over": over,
                    "trials": values.size,
                    "needed": needed,
                    "left_out": ended - values.size,
                }
            )
        return pl.DataFrame(rows, schema=PERCENTILE_SCHEMA)

    def pass_rates(
        self,
        coverage: float | None = None,
        confidence: float | None = None,
        errors_fail: bool = False,
        allowed_failures: int | None = None,
    ) -> pl.DataFrame:
        """How often each requirement passed over the sampled trials, terminated ones included, and whether that meets the probability `coverage` asks.

        The bounds and the verdict hold for a number of trials chosen beforehand. Adding trials until a requirement is met overstates the confidence.

        Args:
            coverage: The share of all possible trials that have to pass, between 0 and 1. `None` is `default_coverage`.
            confidence: How sure to be of each bound and verdict, between 0 and 1. `None` is `default_confidence`.
            errors_fail: Count each errored trial as a failure of every requirement. Otherwise they are left out.
            allowed_failures: The fewest failures to plan the trials of a requirement not yet met around. It changes what is said to be needed, not a verdict. `None` is `default_allowed_failures`.

        Returns:
            Columns `requirement` (its name), `passed`, `trials`, `pass_rate`, `lower_bound` and `upper_bound`, the least and the most the probability of passing is (see `pass_bounds`), `no_verdict`, the finished trials that gave the requirement none, `of_trials` and `allowed`, how many of how many trials could fail and still meet it (see `pass_allowance`), `verdict`, a `Verdict`, and for an open one `more`, how many further trials would meet it, and `more_failures`, how many of those may fail.

        """
        if allowed_failures is None:
            allowed_failures = default_allowed_failures()
        if confidence is None:
            confidence = default_confidence()
        if coverage is None:
            coverage = self.default_coverage(confidence)
        # checks both, even with no requirement to judge
        trials_needed(coverage, confidence)
        trials = self.sampled(include_terminated=True)
        errored = self.errored() if errors_fail else 0
        rows: list[dict[str, Any]] = []
        for column in self.of_kind("requirement"):
            verdicts = trials[column.key].drop_nulls()
            total = len(verdicts) + errored
            if total == 0:
                continue
            passed = int(verdicts.sum())
            least, most = pass_bounds(passed, total, confidence)
            verdict: Verdict = "open"
            if least >= coverage:
                verdict = "met"
            elif most < coverage:
                verdict = "missed"
            # one already met asks for nothing more
            planned = 0 if verdict == "met" else allowed_failures
            of_trials, allowed = pass_allowance(total, coverage, confidence, planned)
            more = more_failures = None
            if verdict == "open":
                # no fewer failures than it already has
                tolerated = max(total - passed, allowed_failures)
                more = trials_to_show(tolerated, coverage, confidence) - total
                more_failures = tolerated - (total - passed)
            rows.append(
                {
                    "requirement": column.name,
                    "passed": passed,
                    "trials": total,
                    "pass_rate": passed / total,
                    "lower_bound": least,
                    "upper_bound": most,
                    "no_verdict": trials.height - len(verdicts),
                    "of_trials": of_trials,
                    "allowed": allowed,
                    "verdict": verdict,
                    "more": more,
                    "more_failures": more_failures,
                }
            )
        return pl.DataFrame(rows, schema=PASS_RATE_SCHEMA)


@dataclass
class _TrialRead:
    """What was read of one trial, and the state of its files at the time."""

    stamp: tuple[tuple[int, int] | None, ...]
    status: TrialStatus
    named: dict[str, Any]


@dataclass
class TrialCache:
    """What `read_job_table` read of each trial, so that the next read of the same job only opens the files of trials that are new or have changed. Keep one for each job."""

    names: frozenset[str] = frozenset()
    """The distributions the named values were cut down to."""
    trials: dict[Path, _TrialRead] = field(default_factory=dict)
    """By the path of the trial's status file."""


def read_job_table(workdir: Path, cache: TrialCache | None = None) -> JobTable:
    """Reads every trial of a job into a table. A trial without a readable status file is left out.

    Args:
        workdir: The job's working directory, which holds `trials/` and `stochas/`.
        cache: What an earlier read of this job kept, which is brought up to date.

    Returns:
        The table.

    """
    dists = read_distributions(workdir)
    plotted: list[stochas.AnyDist] = [] if dists is None else list(dists.values())
    trials = _read_trials(
        workdir,
        TrialCache() if cache is None else cache,
        frozenset(dist.name for dist in plotted),
    )
    statuses = [status for status, _ in trials]
    columns: list[JobColumn] = []
    series: list[pl.Series] = [
        pl.Series("trial", [s.trial_num for s in statuses], dtype=pl.Int64),
        pl.Series(
            "completion", [s.completion.value for s in statuses], dtype=pl.String
        ),
    ]
    for column, drawn in input_columns(plotted, [named for _, named in trials]):
        columns.append(column)
        series.append(drawn)
    _add_metrics(columns, series, statuses)
    _add_score(columns, series, statuses)
    _add_requirements(columns, series, statuses)
    return JobTable(data=pl.DataFrame(series), columns=_unique_labels(columns))


def _stamp(path: Path) -> tuple[int, int] | None:
    try:
        found = path.stat()
    except OSError:
        return None
    return found.st_mtime_ns, found.st_size


def _read_trials(
    workdir: Path, cache: TrialCache, names: frozenset[str]
) -> list[tuple[TrialStatus, dict[str, Any]]]:
    """Each trial's status and what it drew of `names`, in trial order."""
    if cache.names != names:
        cache.names = names
        cache.trials.clear()

    found: dict[Path, _TrialRead] = {}
    for path in (workdir / "trials").glob(f"*/{TRIAL_STATUS_FNAME}"):
        # taken before reading, so a file written meanwhile is read again next time
        stamp = (_stamp(path), _stamp(path.parent / NAMED_VALUES_FNAME))
        read = cache.trials.get(path)
        if read is None or read.stamp != stamp:
            try:
                status = TrialStatus.model_validate_json(
                    path.read_text(encoding="utf-8")
                )
            except (OSError, ValueError) as e:
                logger.warning(f"Could not read {path}, so its trial is left out: {e}")
                continue
            # only the distributions' draws are kept, as the rest can be much larger
            named = read_named_values(path.parent)
            nested = named.get("root", {})
            kept = {
                name: entry
                for name in names
                if (entry := named.get(name) or nested.get(name)) is not None
            }
            read = _TrialRead(stamp, status, kept)
        found[path] = read

    cache.trials = found
    ordered = sorted(found.values(), key=lambda read: read.status.trial_num)
    return [(read.status, read.named) for read in ordered]


def _draws(
    dist: stochas.AnyDist, named_values: list[dict[str, Any]]
) -> list[list[float]] | list[list[str]]:
    """What each trial drew of `dist`: numbers in the unit it was declared in, or the choices of a categorical one. Empty for a trial that drew none."""
    if not isinstance(dist, stochas.CategoricalDistribution):
        return [values or [] for values in sampled_values_of_trials(named_values, dist)]
    # a choice that is a number was saved as one
    return [
        extract_sampled_labels(named, dist.name)
        or [f"{number:g}" for number in extract_sampled_values(named, dist.name) or []]
        for named in named_values
    ]


def input_columns(
    dists: Sequence[stochas.AnyDist],
    named_values: list[dict[str, Any]],
    *,
    warn: bool = True,
) -> list[tuple[JobColumn, pl.Series]]:
    """A column for each number the trials drew of each of `dists`, with a row for each of `named_values`, in the unit the input was declared in. A permutation gets none, nor does a draw of more than `MAX_INPUT_SIZE` numbers, which `warn` says."""
    found: list[tuple[JobColumn, pl.Series]] = []
    for dist in dists:
        # a permutation is an ordering, which no one number stands for
        if isinstance(dist, stochas.PermutationDistribution):
            continue
        draws = _draws(dist, named_values)
        size = max((len(draw) for draw in draws), default=0)
        if size > MAX_INPUT_SIZE:
            if warn:
                logger.warning(
                    f"{dist.name} draws {size} numbers at a time, more than the {MAX_INPUT_SIZE} that get a column each, so it is left out"
                )
            continue
        categorical = isinstance(dist, stochas.CategoricalDistribution)
        unit = None if dist.unit is None else str(dist.unit)
        for index in range(size):
            suffix = "" if size == 1 else f"[{index}]"
            shown = f"{dist.display_name or dist.name}{suffix}"
            column = JobColumn(
                kind="input",
                name=f"{dist.name}{suffix}",
                label=shown if unit is None else f"{shown} ({unit})",
                category=dist.category,
                distribution=dist.name,
                unit=unit,
                description=dist.comment or None,
            )
            drawn = pl.Series(
                column.key,
                [draw[index] if index < len(draw) else None for draw in draws],
                dtype=pl.String if categorical else pl.Float64,
                strict=False,
            )
            found.append((column, drawn))
    return found


def _converted(
    value: float | None, from_unit: str | None, to_unit: str | None
) -> float | None:
    """`value` in `to_unit`, or `None` when there is none or it cannot be converted."""
    if value is None or from_unit == to_unit:
        return value
    if from_unit is None or to_unit is None:
        return None
    try:
        return float(ureg.Quantity(value, from_unit).to(to_unit).magnitude)
    except Exception:
        return None


def _shared_limit(limits: list[float | None]) -> tuple[float | None, bool]:
    """The one limit every trial has, and whether they differ."""
    first = limits[0]
    same = all(
        limit == first
        if limit is None or first is None
        # converting units leaves the last digits uncertain
        else math.isclose(limit, first, rel_tol=1e-9)
        for limit in limits
    )
    return (first, False) if same else (None, True)


def _add_metrics(
    columns: list[JobColumn], series: list[pl.Series], statuses: list[TrialStatus]
) -> None:
    per_trial: list[dict[str, MetricResult]] = [
        {metric.name: metric for metric in status.metrics} for status in statuses
    ]
    for name in dict.fromkeys(n for metrics in per_trial for n in metrics):
        results = [metrics.get(name) for metrics in per_trial]
        present = [result for result in results if result is not None]
        # every trial's numbers are put in the first's unit
        unit = None if present[0].unit is None else present[0].unit.name

        values: list[float | None] = []
        lowers: list[float | None] = []
        uppers: list[float | None] = []
        lost = 0
        for result in results:
            if result is None:
                values.append(None)
                continue
            own = None if result.unit is None else result.unit.name
            value = _converted(result.value, own, unit)
            lost += result.value is not None and value is None
            values.append(value)
            lowers.append(_converted(result.lower, own, unit))
            uppers.append(_converted(result.upper, own, unit))
        if lost:
            logger.warning(
                f"Metric {name} could not be put in {unit or 'no unit'} for {lost} trial(s), so they have no value"
            )

        lower, lower_varies = _shared_limit(lowers)
        upper, upper_varies = _shared_limit(uppers)
        column = JobColumn(
            kind="metric",
            name=name,
            label=name if unit is None else f"{name} ({unit})",
            unit=unit,
            lower=lower,
            upper=upper,
            limits_vary=lower_varies or upper_varies,
            direction=next(
                (r.direction for r in present if r.direction is not None), None
            ),
            description=next((r.comment for r in present if r.comment), None),
        )
        columns.append(column)
        series.append(pl.Series(column.key, values, dtype=pl.Float64, strict=False))


SCORE_DESCRIPTION = "What the objective function gave each trial, which the optimization looks for the best of. When a trial is evaluated several times it is their mean."
"""What the score column says it is, for the pickers to show beside its name."""

SCORE_COLUMN = "score"
"""The name of the column an optimization's scores are in, which is a metric with no unit and no limits, so the Mosaic can sort by it and the correlations can show which inputs move it."""


def _add_score(
    columns: list[JobColumn], series: list[pl.Series], statuses: list[TrialStatus]
) -> None:
    scores = [status.score for status in statuses]
    if all(score is None for score in scores):
        return
    taken = {column.name for column in columns if column.kind == "metric"}
    name = SCORE_COLUMN if SCORE_COLUMN not in taken else f"optimization {SCORE_COLUMN}"
    column = JobColumn(
        kind="metric",
        name=name,
        label=name,
        is_score=True,
        description=SCORE_DESCRIPTION,
    )
    columns.append(column)
    series.append(pl.Series(column.key, scores, dtype=pl.Float64, strict=False))


def _add_requirements(
    columns: list[JobColumn], series: list[pl.Series], statuses: list[TrialStatus]
) -> None:
    per_trial = [
        {result.name: result for result in status.requirements} for status in statuses
    ]
    for name in dict.fromkeys(n for results in per_trial for n in results):
        found = [results.get(name) for results in per_trial]
        column = JobColumn(
            kind="requirement",
            name=name,
            label=f"passes {name}",
            description=next((r.comment for r in found if r and r.comment), None),
            checks=_check_settings([r for r in found if r is not None]),
        )
        columns.append(column)
        series.append(
            pl.Series(
                column.key,
                [None if r is None else r.passed for r in found],
                dtype=pl.Boolean,
            )
        )


def _check_settings(results: list[RequirementResult]) -> CheckSettings:
    """The settings the first of `results` was checked with, naming those another differs in."""
    settings = [
        CheckSettings.model_validate(result, from_attributes=True) for result in results
    ]
    first = settings[0]
    varies = [
        name
        for name in CheckSettings.model_fields
        if any(getattr(other, name) != getattr(first, name) for other in settings)
    ]
    return first.model_copy(update={"varies": varies})


def _unique_labels(columns: list[JobColumn]) -> list[JobColumn]:
    """The columns with the kind added to any label that two of them share."""
    counts = Counter(column.label for column in columns)
    return [
        column
        if counts[column.label] == 1
        else column.model_copy(update={"label": f"{column.label} [{column.kind}]"})
        for column in columns
    ]
