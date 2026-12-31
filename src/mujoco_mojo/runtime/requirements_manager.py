# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""Requirements and metrics that are checked while a simulation runs."""

from __future__ import annotations

import json
from pathlib import Path
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from mujoco_mojo.mj_state import MjState
from mujoco_mojo.mojo_model import MojoModel
from mujoco_mojo.runtime.metric import MetricFn, MetricSpec
from mujoco_mojo.runtime.requirement import CheckOutcome, RequirementSpec
from mujoco_mojo.stochas import BaseDict, UnitDescriptor, UnitSystem
from mujoco_mojo.typing import Direction, SignalCategory
from mujoco_mojo.utils.column import Column
from mujoco_mojo.utils.dataframe import MojoDataFrame
from mujoco_mojo.utils.signal_metadata import (
    ColumnMetadata,
    TransformType,
    dimensionless_metadata,
)
from mujoco_mojo.utils.log import get_logger
from mujoco_mojo.utils.statusing import (
    METRICS_FNAME,
    REQUIREMENTS_FNAME,
    MetricResult,
    RequirementResult,
)

if TYPE_CHECKING:
    from mujoco_mojo.runtime.signal_manager import SignalManager

type RequirementFn = Callable[
    [MojoModel, MjState, MojoDataFrame | None], tuple[bool | None, str]
]
"""A requirement check. Returns `(passed, message)` where `passed` is `True` (satisfied), `False` (violated), or `None` (undetermined yet; only meaningful during live checks)."""

logger = get_logger(__name__)

_RESULT_METADATA = (
    dimensionless_metadata()
    | ColumnMetadata(enumeration_map={"FAIL": 0, "PASS": 1})
    | TransformType.SCALAR.metadata
)
"""Metadata of a requirement's live `result` signal, which is posted as 1.0 when satisfied and 0.0 when violated."""

__all__ = [
    "RequirementFn",
    "RequirementSatisfied",
    "RequirementState",
    "RequirementTerminated",
    "RequirementsManager",
    "SimulationStopped",
]


class SimulationStopped(Exception):
    """Raised by `RuntimeManager.step` to unwind a running simulation when the user requests a stop."""


class RequirementTerminated(SimulationStopped):
    """Raised when one or more live requirements with `terminate_on_fail=True` fail. Subclasses `SimulationStopped` so existing catch blocks need no changes."""


class RequirementSatisfied(SimulationStopped):
    """Raised when one or more live requirements with `terminate_on_pass=True` pass, ending the trial early as a normal (successful) completion rather than a failure."""


@dataclass(frozen=True)
class RequirementState:
    """Where a requirement stands partway through a run, for showing it while the run goes on."""

    name: str
    """Name of the requirement or metric."""

    every: int | None
    """How many steps apart its live checks are, or `None` for one check at the end of the run."""

    verdict: bool | None
    """The last live check's verdict, or `None` while none has decided."""

    message: str
    """What the last live check said."""

    checked_at: float | None
    """The simulation time of the last live check, or `None` before the first."""

    latched: bool
    """Whether its verdict is locked in."""

    failed_at: float | None
    """When it first failed a live check, which fails it for the run whatever comes after, or `None` if it has not."""


@dataclass
class RequirementsManager:
    """Owns all requirement and metric registration, live-step evaluation, and end-of-trial evaluation for a simulation trial."""

    _requirements: BaseDict[RequirementSpec] = field(
        default_factory=BaseDict[RequirementSpec], init=False, repr=False
    )
    """Registered requirements keyed by name (via `stochas.BaseDict`, which stores by `.name`)."""

    _metrics: BaseDict[MetricSpec] = field(
        default_factory=BaseDict[MetricSpec], init=False, repr=False
    )
    """Registered metrics keyed by name. A requirement and a metric cannot share one."""

    _live_cache: dict[tuple[str, float], bool | None] = field(
        default_factory=dict, init=False, repr=False
    )
    """Every live evaluation's verdict keyed by (name, sim_time), including undetermined (`None`) ones, so a cache hit means "evaluated at this exact time", distinct from a miss ("never evaluated at this time"). Stops growing for a requirement once it latches (see `_latched`); `last_passed()` and `run_end_of_trial_evaluation()` both read the latched verdict directly instead."""

    _last_live_result: dict[str, bool] = field(
        default_factory=dict, init=False, repr=False
    )
    """Maps name to its latest decided live verdict, which is what its `result` signal posts."""

    _last_value: dict[str, float] = field(default_factory=dict, init=False, repr=False)
    """Maps metric name to its latest live number, in its unit."""

    _last_check: dict[str, tuple[bool | None, str, float]] = field(
        default_factory=dict, init=False, repr=False
    )
    """Maps name to (verdict, message, sim_time) of its latest live check, an undetermined one included, for `states`."""

    _first_live_failure: dict[str, tuple[float, str]] = field(
        default_factory=dict, init=False, repr=False
    )
    """Maps name to (sim_time, message) of its first failed live check. A requirement that ever failed live is failed for the trial, even if its end-of-trial evaluation passes."""

    _latched: dict[str, tuple[bool, str, float]] = field(
        default_factory=dict, init=False, repr=False
    )
    """Maps name to (verdict, message, sim_time) once `latch_on_pass`/`latch_on_fail` locks in a final verdict, which is replayed afterward."""

    _step_count: int = field(default=0, init=False, repr=False)
    """Steps seen by the live checks, which each `every` counts against."""

    _termination_reason: str | None = field(default=None, init=False, repr=False)
    """Why a live check ended the run, or `None` if none has."""

    results: list[RequirementResult] = field(default_factory=list, init=False)
    """Verdicts of the requirements and of the metrics with limits, filled at the end of the trial."""

    metric_results: list[MetricResult] = field(default_factory=list, init=False)
    """Values of the metrics, filled at the end of the trial."""

    @property
    def _specs(self) -> list[RequirementSpec]:
        """The requirements, then the metrics, each in the order they were registered."""
        return [*self._requirements.values(), *self._metrics.values()]

    @property
    def _live_specs(self) -> list[RequirementSpec]:
        return [s for s in self._specs if s.every is not None]

    @property
    def has_end_of_trial_checks(self) -> bool:
        """Whether anything is evaluated once the run ends."""
        return bool(self._requirements) or bool(self._metrics)

    def _claim_name(self, fn: Callable[..., object], name: str | None) -> str:
        claimed: str = name or str(getattr(fn, "__name__", repr(fn)))
        if claimed in self._requirements or claimed in self._metrics:
            raise ValueError(
                f"A requirement or metric named '{claimed}' has already been registered"
            )
        return claimed

    def _check_live_options(
        self,
        label: str,
        *,
        every: int | None,
        terminate_on_fail: bool,
        terminate_on_pass: bool,
        latch_on_pass: bool,
    ) -> None:
        if every is not None and every < 1:
            msg = f"{label} has every={every}, which must be at least 1, or None to check only at the end of the trial"
            logger.error(msg)
            raise ValueError(msg)

        if every is None:
            if terminate_on_fail or terminate_on_pass:
                logger.warning(
                    f"{label} was set to terminate the simulation but its function will only be evaluated at the end of the simulation"
                )
            # latch_on_fail defaults to True and is a no-op without `every`
            # regardless (the check only ever runs once), so it's not worth
            # warning about; latch_on_pass is still opt-in and worth flagging
            if latch_on_pass:
                logger.warning(
                    f"{label} was set to latch but its function will only be evaluated once, at the end of the simulation"
                )

    def _result_column(self, name: str) -> Column:
        return Column(
            category=SignalCategory.REQUIREMENTS,
            subgroups=(name,),
            attr="result",
            metadata=_RESULT_METADATA
            | ColumnMetadata(
                description=f"Result of requirement {name}: 1 when it is satisfied and 0 when it is violated"
            ),
        )

    def add_metric(
        self,
        fn: MetricFn,
        *,
        name: str | None = None,
        unit: UnitDescriptor | None = None,
        lower: float | None = None,
        upper: float | None = None,
        direction: Direction | None = None,
        comment: str = "",
        use_docstring: bool = True,
        every: int | None = None,
        terminate_on_fail: bool = False,
        terminate_on_pass: bool = False,
        latch_on_fail: bool = True,
        latch_on_pass: bool = False,
        post_result: bool = True,
        unit_system: UnitSystem | None = None,
    ) -> None:
        """Registers a metric."""
        resolved_name = self._claim_name(fn, name)
        self._check_live_options(
            f"Metric {resolved_name}",
            every=every,
            terminate_on_fail=terminate_on_fail,
            terminate_on_pass=terminate_on_pass,
            latch_on_pass=latch_on_pass,
        )
        spec = MetricSpec(
            name=resolved_name,
            fn=fn,
            unit=unit,
            lower=lower,
            upper=upper,
            direction=direction,
            comment=comment,
            use_docstring=use_docstring,
            every=every,
            terminate_on_fail=terminate_on_fail,
            terminate_on_pass=terminate_on_pass,
            latch_on_fail=latch_on_fail,
            latch_on_pass=latch_on_pass,
            post_result=post_result,
        ).resolved(unit_system)

        if not spec.has_limits and (
            terminate_on_fail or terminate_on_pass or latch_on_pass
        ):
            logger.warning(
                f"Metric {resolved_name} has no limits, so it has no verdict to terminate or latch on"
            )

        # only a live metric posts, so only its name has to make a column name
        if post_result and every is not None:
            spec = spec.model_copy(
                update={
                    "column": self._result_column(resolved_name)
                    if spec.has_limits
                    else None,
                    "value_column": Column(
                        category=SignalCategory.REQUIREMENTS,
                        subgroups=(resolved_name,),
                        attr="value",
                        metadata=TransformType.SCALAR.metadata
                        | ColumnMetadata(
                            unit=None if spec.unit is None else spec.unit.name,
                            description=f"Value of metric {resolved_name}",
                        ),
                    ),
                }
            )
        self._metrics.update(spec)

    def add(
        self,
        fn: RequirementFn,
        *,
        name: str | None = None,
        comment: str = "",
        use_docstring: bool = True,
        every: int | None = None,
        terminate_on_fail: bool = False,
        terminate_on_pass: bool = False,
        latch_on_fail: bool = True,
        latch_on_pass: bool = False,
        post_result: bool = True,
    ) -> None:
        """Registers a requirement."""
        resolved_name = self._claim_name(fn, name)
        self._check_live_options(
            f"Requirement {resolved_name}",
            every=every,
            terminate_on_fail=terminate_on_fail,
            terminate_on_pass=terminate_on_pass,
            latch_on_pass=latch_on_pass,
        )
        self._requirements.update(
            RequirementSpec(
                name=resolved_name,
                fn=fn,
                comment=comment,
                use_docstring=use_docstring,
                every=every,
                terminate_on_fail=terminate_on_fail,
                terminate_on_pass=terminate_on_pass,
                latch_on_fail=latch_on_fail,
                latch_on_pass=latch_on_pass,
                post_result=post_result,
                # built now, so a name that cannot be a column name fails here rather than partway through a run
                column=self._result_column(resolved_name) if post_result else None,
            )
        )

    def decorator(
        self,
        name: str | None = None,
        *,
        comment: str = "",
        use_docstring: bool = True,
        every: int | None = None,
        terminate_on_fail: bool = False,
        terminate_on_pass: bool = False,
        latch_on_fail: bool = True,
        latch_on_pass: bool = False,
        post_result: bool = True,
    ) -> Callable[[RequirementFn], RequirementFn]:
        """Registers the decorated function as a requirement."""

        def _wrap(fn: RequirementFn) -> RequirementFn:
            self.add(
                fn,
                name=name,
                comment=comment,
                use_docstring=use_docstring,
                every=every,
                terminate_on_fail=terminate_on_fail,
                terminate_on_pass=terminate_on_pass,
                latch_on_fail=latch_on_fail,
                latch_on_pass=latch_on_pass,
                post_result=post_result,
            )
            return fn

        return _wrap

    def last_passed(
        self, name_or_fn: str | RequirementFn | MetricFn, state: MjState
    ) -> bool | None:
        """The latest verdict of a requirement or metric."""
        name = self._resolve_name(name_or_fn)
        # a latched verdict applies to every sim time from the latch point
        # onward, not just the exact tick it was replayed at, so check it
        # first rather than relying on _live_cache to have an entry at this
        # exact `state.data.time`
        if (latched := self._latched.get(name)) is not None:
            return latched[0]
        return self._live_cache.get((name, state.data.time))

    def last_value(self, name_or_fn: str | MetricFn) -> float | None:
        """The latest value of a metric."""
        return self._last_value.get(self._resolve_name(name_or_fn))

    def states(self) -> list[RequirementState]:
        """Where each requirement and each metric with limits stands. Safe to call from another thread while the run goes on."""
        # copies first, since the run's thread changes these as it steps
        specs = self._specs
        last_check = dict(self._last_check)
        latched = dict(self._latched)
        failures = dict(self._first_live_failure)
        states = []
        for spec in specs:
            if not spec.decides:
                continue
            lock = latched.get(spec.name)
            verdict, message, checked_at = lock or last_check.get(
                spec.name, (None, "", None)
            )
            failure = failures.get(spec.name)
            states.append(
                RequirementState(
                    name=spec.name,
                    every=spec.every,
                    verdict=verdict,
                    message=message,
                    checked_at=checked_at,
                    latched=lock is not None,
                    failed_at=None if failure is None else failure[0],
                )
            )
        return states

    def _resolve_name(self, name_or_fn: str | RequirementFn | MetricFn) -> str:
        if isinstance(name_or_fn, str):
            return name_or_fn
        for spec in self._specs:
            if spec.fn is name_or_fn:
                # `BaseDict.values()` is untyped in stochas, so the name is declared here
                name: str = spec.name
                return name
        fn_repr = getattr(name_or_fn, "__name__", repr(name_or_fn))
        raise ValueError(f"{fn_repr} is not registered as a requirement or metric")

    def _keep_value(self, name: str, outcome: CheckOutcome) -> None:
        # a check with no number leaves the last one posted
        if outcome.value is not None:
            self._last_value[name] = outcome.value

    def step(
        self,
        state: MjState,
        *,
        signal_manager: SignalManager | None,
        mojo_model: MojoModel | None,
    ) -> None:
        """Evaluates live requirements for the current step, posts telemetry, and raises `SimulationStopped` if a terminating check fails."""
        if not self._live_specs or mojo_model is None:
            return

        self._step_count += 1
        terminate_msgs: list[str] = []
        satisfied_msgs: list[str] = []

        for spec in self._live_specs:
            if spec.every is None:
                raise RuntimeError("A live requirement has no `every`")

            if self._step_count % spec.every == 0:
                if spec.name not in self._latched:
                    outcome = spec.check(mojo_model, state, None)
                    passed, req_msg = outcome.passed, outcome.message
                    self._keep_value(spec.name, outcome)
                    logger.debug(
                        f"{spec.noun} '{spec.name}' evaluated at t={state.data.time:.6f}: "
                        f"{'undetermined' if passed is None else 'passed' if passed else 'failed'} "
                        f"({req_msg or 'no message'})"
                    )

                    # cache every verdict, including undetermined (None), so
                    # last_passed() can tell "evaluated, no verdict yet" apart
                    # from "not evaluated at this sim time". None never latches
                    # a failure, terminates the trial, or posts a result,
                    # though. Once latched (see below), this stops: neither
                    # run_end_of_trial_evaluation() nor last_passed() consult
                    # the cache for a latched requirement anymore (both read
                    # straight from _latched), so caching a fresh entry on
                    # every subsequent tick would just grow the dict forever
                    # with nothing left to read it.
                    self._live_cache[spec.name, state.data.time] = passed
                    self._last_check[spec.name] = (
                        passed,
                        req_msg,
                        state.data.time,
                    )
                    if passed is not None:
                        self._last_live_result[spec.name] = passed
                        if not passed and spec.name not in self._first_live_failure:
                            self._first_live_failure[spec.name] = (
                                state.data.time,
                                req_msg or "no message attached",
                            )
                        if not passed and spec.terminate_on_fail:
                            terminate_msgs.append(
                                f"{spec.noun} '{spec.name}' triggered early termination ({req_msg or 'no message attached'})"
                            )
                        if passed and spec.terminate_on_pass:
                            satisfied_msgs.append(
                                f"{spec.noun} '{spec.name}' was satisfied and ended the trial early ({req_msg or 'no message attached'})"
                            )
                        if (passed and spec.latch_on_pass) or (
                            not passed and spec.latch_on_fail
                        ):
                            self._latched[spec.name] = (
                                passed,
                                req_msg or "no message attached",
                                state.data.time,
                            )
                            logger.debug(
                                f"{spec.noun} '{spec.name}' latched {'pass' if passed else 'fail'} "
                                f"at t={state.data.time:.6f}"
                            )
                elif isinstance(spec, MetricSpec):
                    # a latch freezes the verdict, not the number
                    self._keep_value(spec.name, spec.check(mojo_model, state, None))

            # post what is last known on every step so the signals are continuous;
            # skip entirely what has never been known yet.
            if signal_manager is None:
                continue
            if spec.column is not None and spec.name in self._last_live_result:
                signal_manager.post(
                    value=1.0 if self._last_live_result[spec.name] else 0.0,
                    column=spec.column,
                )
            if (
                isinstance(spec, MetricSpec)
                and spec.value_column is not None
                and spec.name in self._last_value
            ):
                signal_manager.post(
                    value=self._last_value[spec.name], column=spec.value_column
                )

        # a failing terminator wins over a satisfied one on the same step
        if terminate_msgs:
            combined = "; ".join(terminate_msgs)
            self._termination_reason = combined
            logger.info(combined)
            raise RequirementTerminated(combined)
        if satisfied_msgs:
            combined = "; ".join(satisfied_msgs)
            self._termination_reason = combined
            logger.info(combined)
            raise RequirementSatisfied(combined)

    def _final_verdict(
        self,
        spec: RequirementSpec,
        outcome: CheckOutcome | None,
        end_time: float,
    ) -> RequirementResult:
        """The verdict of the trial. `outcome` is the end-of-trial check, which a latched requirement does not get."""
        # the requirement's static configuration, shown alongside the
        # per-trial verdict so callers can tell e.g. "this failed" apart
        # from "this failed and would have kept re-checking every 10 steps"
        config = {
            "comment": spec.comment,
            "every": spec.every,
            "terminate_on_fail": spec.terminate_on_fail,
            "terminate_on_pass": spec.terminate_on_pass,
            "latch_on_fail": spec.latch_on_fail,
            "latch_on_pass": spec.latch_on_pass,
        }

        if (latched := self._latched.get(spec.name)) is not None:
            passed, latch_msg, latch_time = latched
            message = f"latched {'passed' if passed else 'failed'} at t={latch_time:.6f} ({latch_msg})"
            if outcome is None:
                message += "; evaluation skipped afterward to save compute"
            return RequirementResult(
                name=spec.name,
                passed=passed,
                message=message,
                decided_at=latch_time,
                **config,
            )

        if outcome is None:
            raise RuntimeError("The requirement was not evaluated")
        passed, message = outcome.passed, outcome.message

        # end of trial is the last chance to decide: a check that is still
        # undetermined here never passed, so it fails
        if passed is None:
            passed = False
            message = spec.undetermined_message(message)

        # a plain end-of-trial verdict is decided at the final sim time;
        # overridden below if a live failure decided it earlier
        decided_at = end_time

        # a live requirement that failed at any point during the run is a
        # failure for the trial, even if its end-of-trial evaluation passes
        if (failure := self._first_live_failure.get(spec.name)) is not None:
            fail_time, fail_msg = failure
            # only count determinate (True/False) evaluations; undetermined
            # (None) verdicts are cached but never counted as checks or failures
            n_evals = sum(
                1
                for (n, _), ok in self._live_cache.items()
                if n == spec.name and ok is not None
            )
            n_fails = sum(
                1
                for (n, _), ok in self._live_cache.items()
                if n == spec.name and ok is False
            )
            message = (
                f"failed {n_fails}/{n_evals} live checks, first at t={fail_time:.6f} ({fail_msg}); "
                f"end-of-trial evaluation {'passed' if passed else 'failed'} ({message})"
            )
            passed = False
            decided_at = fail_time

        return RequirementResult(
            name=spec.name,
            passed=passed,
            message=message,
            decided_at=decided_at,
            **config,
        )

    def run_end_of_trial_evaluation(
        self,
        last_state: MjState,
        *,
        signal_manager: SignalManager | None,
        mojo_model: MojoModel,
        results_dir: Path | None = None,
    ) -> None:
        """Runs all requirements and metrics against the final simulation state and telemetry parquet, stores results, and writes `requirements.json` and `metrics.json` to `results_dir`.

        Without a `signal_manager` there is no telemetry, so the functions are given `None` for it. `results_dir` is then the only place the files can go, and with it unset the results are kept in memory alone.

        Raises:
            RuntimeError: If a metric was left without a result.

        """
        from mujoco_mojo.utils.dataframe import _MojoFrame

        parquet_path = None if signal_manager is None else signal_manager.export_path
        df = (
            _MojoFrame.read_parquet(parquet_path)
            if parquet_path is not None and parquet_path.exists()
            else None
        )
        if results_dir is None and parquet_path is not None:
            results_dir = parquet_path.parent

        results: list[RequirementResult] = []
        metric_results: list[MetricResult] = []
        for spec in self._specs:
            # a latched requirement is not called again, but a metric is still measured so its number is kept
            outcome = (
                spec.check(mojo_model, last_state, df)
                if isinstance(spec, MetricSpec) or spec.name not in self._latched
                else None
            )
            verdict = (
                self._final_verdict(spec, outcome, last_state.data.time)
                if spec.decides
                else None
            )
            if verdict is not None:
                results.append(verdict)
            if isinstance(spec, MetricSpec):
                if outcome is None:
                    raise RuntimeError("The metric was not evaluated")
                metric_results.append(
                    spec.result(
                        outcome.value,
                        outcome.note,
                        None if verdict is None else verdict.passed,
                    )
                )

        self.results = results
        self.metric_results = metric_results
        if results_dir is None:
            return
        files: tuple[tuple[str, list[RequirementResult] | list[MetricResult]], ...] = (
            (REQUIREMENTS_FNAME, results),
            (METRICS_FNAME, metric_results),
        )
        for fname, saved in files:
            if saved:
                (results_dir / fname).write_text(
                    json.dumps([r.model_dump() for r in saved], indent=2),
                    encoding="utf-8",
                )
