from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from mujoco_mojo.mj_state import MjState
from mujoco_mojo.mojo_model import MojoModel
from mujoco_mojo.runtime.metric import MetricFn, MetricSpec
from mujoco_mojo.stochas import BaseDict, UnitDescriptor, UnitSystem
from mujoco_mojo.typing import SignalCategory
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
class _RequirementSpec:
    """A registered requirement and how its live checks behave."""

    name: str
    """Label of the requirement in results and telemetry."""

    fn: RequirementFn
    """The check itself."""

    every: int | None = None
    """`None` to check only at the end of the trial, or N to also check live every N steps."""

    terminate_on_fail: bool = False
    """Whether a failed live check ends the trial."""

    terminate_on_pass: bool = False
    """Whether a passed live check ends the trial early as a success."""

    latch_on_fail: bool = True
    """Whether a live failure is final, so `fn` is not called again."""

    latch_on_pass: bool = False
    """Whether a live pass is final, so `fn` is not called again."""

    post_result: bool = True
    """Whether the live result is posted to telemetry."""

    column: Column | None = None
    """The telemetry column the live result is posted to (`None` when `post_result` is off). Built when the requirement is registered, so a name that cannot be a column name fails there rather than partway through a run."""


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
    """Whether its verdict is locked in, so it is not checked again."""

    failed_at: float | None
    """When it first failed a live check, which fails it for the run whatever comes after, or `None` if it has not."""


@dataclass
class RequirementsManager:
    """Owns all requirement and metric registration, live-step evaluation, and end-of-trial evaluation for a simulation trial."""

    _requirements: BaseDict[_RequirementSpec] = field(
        default_factory=BaseDict[_RequirementSpec], init=False, repr=False
    )
    """Registered requirements keyed by name (via `stochas.BaseDict`, which stores by `.name` and raises on duplicate keys), preventing two requirements from silently sharing a name."""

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
    """Maps requirement name to its latest decided live verdict, which is what its telemetry signal posts."""

    _last_check: dict[str, tuple[bool | None, str, float]] = field(
        default_factory=dict, init=False, repr=False
    )
    """Maps requirement name to (verdict, message, sim_time) of its latest live check, an undetermined one included, for `states`."""

    _first_live_failure: dict[str, tuple[float, str]] = field(
        default_factory=dict, init=False, repr=False
    )
    """Maps requirement name to (sim_time, message) of its first failed live check. A requirement that ever failed live is failed for the trial, even if its end-of-trial evaluation passes."""

    _latched: dict[str, tuple[bool, str, float]] = field(
        default_factory=dict, init=False, repr=False
    )
    """Maps requirement name to (verdict, message, sim_time) once `latch_on_pass`/`latch_on_fail` locks in a final verdict. The check function is never called again afterward (neither live nor at end-of-trial); the locked verdict is replayed instead."""

    _step_count: int = field(default=0, init=False, repr=False)
    """Steps seen by the live checks, which each requirement's `every` counts against."""

    _termination_reason: str | None = field(default=None, init=False, repr=False)
    """Why a live check ended the run, or `None` if none has."""

    results: list[RequirementResult] = field(default_factory=list, init=False)
    """Verdicts of the requirements and of the metrics with limits, filled at the end of the trial."""

    metric_results: list[MetricResult] = field(default_factory=list, init=False)
    """Values of the metrics, filled at the end of the trial."""

    @property
    def _live_requirements(self) -> list[_RequirementSpec]:
        return [s for s in self._requirements.values() if s.every is not None]

    @property
    def has_end_of_trial_checks(self) -> bool:
        """Whether anything is evaluated once the run ends."""
        return bool(self._requirements) or bool(self._metrics)

    def add_metric(
        self,
        fn: MetricFn,
        *,
        name: str | None = None,
        unit: UnitDescriptor | None = None,
        lower: float | None = None,
        upper: float | None = None,
        unit_system: UnitSystem | None = None,
    ) -> None:
        resolved_name = name or getattr(fn, "__name__", repr(fn))
        if resolved_name in self._requirements or resolved_name in self._metrics:
            raise ValueError(
                f"A requirement or metric named '{resolved_name}' has already been registered"
            )
        spec = MetricSpec(
            name=resolved_name, fn=fn, unit=unit, lower=lower, upper=upper
        )
        self._metrics.update(spec.resolved(unit_system))

    def add(
        self,
        fn: RequirementFn,
        *,
        name: str | None = None,
        every: int | None = None,
        terminate_on_fail: bool = False,
        terminate_on_pass: bool = False,
        latch_on_fail: bool = True,
        latch_on_pass: bool = False,
        post_result: bool = True,
    ) -> None:
        resolved_name = name or getattr(fn, "__name__", repr(fn))
        if resolved_name in self._metrics:
            raise ValueError(
                f"A requirement or metric named '{resolved_name}' has already been registered"
            )

        if every is not None and every < 1:
            msg = f"Requirement {resolved_name} has every={every}, which must be at least 1, or None to check only at the end of the trial"
            logger.error(msg)
            raise ValueError(msg)

        if every is None:
            if terminate_on_fail or terminate_on_pass:
                logger.warning(
                    f"Requirement {resolved_name} was set to terminate the simulation but its function will only be evaluated at the end of the simulation"
                )
            # latch_on_fail defaults to True and is a no-op without `every`
            # regardless (the check only ever runs once), so it's not worth
            # warning about; latch_on_pass is still opt-in and worth flagging
            if latch_on_pass:
                logger.warning(
                    f"Requirement {resolved_name} was set to latch but its function will only be evaluated once, at the end of the simulation"
                )

        column = (
            Column(
                category=SignalCategory.REQUIREMENTS,
                subgroups=(resolved_name,),
                attr="result",
                metadata=_RESULT_METADATA
                | ColumnMetadata(
                    description=f"Result of requirement {resolved_name}: 1 when it is satisfied and 0 when it is violated"
                ),
            )
            if post_result
            else None
        )

        try:
            self._requirements.update(
                _RequirementSpec(
                    name=resolved_name,
                    fn=fn,
                    every=every,
                    terminate_on_fail=terminate_on_fail,
                    terminate_on_pass=terminate_on_pass,
                    latch_on_fail=latch_on_fail,
                    latch_on_pass=latch_on_pass,
                    post_result=post_result,
                    column=column,
                )
            )
        except KeyError:
            raise ValueError(
                f"A requirement named '{resolved_name}' has already been registered"
            ) from None

    def decorator(
        self,
        name: str | None = None,
        *,
        every: int | None = None,
        terminate_on_fail: bool = False,
        terminate_on_pass: bool = False,
        latch_on_fail: bool = True,
        latch_on_pass: bool = False,
        post_result: bool = True,
    ) -> Callable[[RequirementFn], RequirementFn]:
        def _wrap(fn: RequirementFn) -> RequirementFn:
            self.add(
                fn,
                name=name,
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
        self, name_or_fn: str | RequirementFn, state: MjState
    ) -> bool | None:
        name = self._resolve_name(name_or_fn)
        # a latched verdict applies to every sim time from the latch point
        # onward, not just the exact tick it was replayed at, so check it
        # first rather than relying on _live_cache to have an entry at this
        # exact `state.data.time`
        if (latched := self._latched.get(name)) is not None:
            return latched[0]
        return self._live_cache.get((name, state.data.time))

    def states(self) -> list[RequirementState]:
        """Where each registered requirement stands, in the order they were registered, followed by the metrics with limits. Safe to call from another thread while the run goes on."""
        # copies first, since the run's thread changes these as it steps
        specs: list[_RequirementSpec] = list(self._requirements.values())
        metrics: list[MetricSpec] = list(self._metrics.values())
        last_check = dict(self._last_check)
        latched = dict(self._latched)
        failures = dict(self._first_live_failure)
        states = []
        for spec in specs:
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
        states.extend(
            RequirementState(
                name=metric.name,
                every=None,
                verdict=None,
                message="",
                checked_at=None,
                latched=False,
                failed_at=None,
            )
            for metric in metrics
            if metric.has_limits
        )
        return states

    def _resolve_name(self, name_or_fn: str | RequirementFn) -> str:
        if isinstance(name_or_fn, str):
            return name_or_fn
        for spec in self._requirements.values():
            if spec.fn is name_or_fn:
                # `BaseDict.values()` is untyped in stochas, so the name is declared here
                name: str = spec.name
                return name
        fn_repr = getattr(name_or_fn, "__name__", repr(name_or_fn))
        raise ValueError(f"{fn_repr} is not registered as a requirement")

    def step(
        self,
        state: MjState,
        *,
        signal_manager: SignalManager | None,
        mojo_model: MojoModel | None,
    ) -> None:
        """Evaluates live requirements for the current step, posts telemetry, and raises `SimulationStopped` if a terminating check fails."""
        if not self._live_requirements or mojo_model is None:
            return

        self._step_count += 1
        terminate_msgs: list[str] = []
        satisfied_msgs: list[str] = []

        for spec in self._live_requirements:
            assert spec.every is not None

            if self._step_count % spec.every == 0:
                already_latched = self._latched.get(spec.name)
                if already_latched is None:
                    req_msg = ""
                    try:
                        passed, req_msg = spec.fn(mojo_model, state, None)
                    except Exception as e:
                        logger.warning(
                            f"Requirement {spec.name} raised an exception during its evaluation: {e}"
                        )
                        passed = False
                    logger.debug(
                        f"requirement '{spec.name}' evaluated at t={state.data.time:.6f}: "
                        f"{'undetermined' if passed is None else 'passed' if passed else 'failed'} "
                        f"({req_msg or 'no message'})"
                    )

                    # cache every verdict, including undetermined (None), so
                    # last_passed() can tell "evaluated, no verdict yet" apart
                    # from "not evaluated at this sim time". None never latches
                    # a failure, terminates the trial, or posts telemetry,
                    # though. Once latched (see below), this stops: neither
                    # run_end_of_trial_evaluation() nor last_passed() consult
                    # the cache for a latched requirement anymore (both read
                    # straight from _latched), so caching a fresh entry on
                    # every subsequent tick would just grow the dict forever
                    # with nothing left to read it.
                    self._live_cache[(spec.name, state.data.time)] = passed
                    self._last_check[spec.name] = (
                        passed,
                        req_msg or "",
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
                                f"requirement '{spec.name}' triggered early termination ({req_msg or 'no message attached'})"
                            )
                        if passed and spec.terminate_on_pass:
                            satisfied_msgs.append(
                                f"requirement '{spec.name}' was satisfied and ended the trial early ({req_msg or 'no message attached'})"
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
                                f"requirement '{spec.name}' latched {'pass' if passed else 'fail'} "
                                f"at t={state.data.time:.6f}; further evaluations will be skipped"
                            )
                # else: verdict already locked in. Replay it silently instead
                # of paying to call (possibly expensive) fn again. This was
                # already logged once, when the latch was first set above, not
                # on every replay tick. Nothing else to do: _last_live_result
                # already holds the latched value (telemetry below reads it
                # unchanged), and _live_cache/_latched don't need updating.

            # post last known result on every step so the telemetry signal is continuous;
            # skip entirely if this requirement has never been evaluated yet.
            if (
                signal_manager
                and spec.column is not None
                and spec.name in self._last_live_result
            ):
                signal_manager.post(
                    value=1.0 if self._last_live_result[spec.name] else 0.0,
                    column=spec.column,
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

    def run_end_of_trial_evaluation(
        self,
        last_state: MjState,
        *,
        signal_manager: SignalManager,
        mojo_model: MojoModel,
    ) -> None:
        """Runs all requirements and metrics against the final simulation state and telemetry parquet, stores results, and writes `requirements.json` and `metrics.json` to the trial directory."""
        from mujoco_mojo.utils.dataframe import _MojoFrame

        parquet_path = signal_manager.export_path
        df = _MojoFrame.read_parquet(parquet_path) if parquet_path.exists() else None

        results: list[RequirementResult] = []
        for spec in self._requirements.values():
            # the requirement's static configuration, shown alongside the
            # per-trial verdict so callers can tell e.g. "this failed" apart
            # from "this failed and would have kept re-checking every 10 steps"
            config = {
                "every": spec.every,
                "terminate_on_fail": spec.terminate_on_fail,
                "terminate_on_pass": spec.terminate_on_pass,
                "latch_on_fail": spec.latch_on_fail,
                "latch_on_pass": spec.latch_on_pass,
            }

            if (latched := self._latched.get(spec.name)) is not None:
                # verdict already locked in by latch_on_pass/latch_on_fail:
                # never call fn again, just report the locked-in verdict
                passed, latch_msg, latch_time = latched
                message = (
                    f"latched {'passed' if passed else 'failed'} at t={latch_time:.6f} "
                    f"({latch_msg}); evaluation skipped afterward to save compute"
                )
                results.append(
                    RequirementResult(
                        name=spec.name,
                        passed=passed,
                        message=message,
                        decided_at=latch_time,
                        **config,
                    )
                )
                continue

            try:
                passed, message = spec.fn(mojo_model, last_state, df)
            except Exception as e:
                passed = False
                message = f"requirement raised {type(e).__name__}: {e}"

            # end of trial is the last chance to decide: a check that is still
            # undetermined here never passed, so it fails
            if passed is None:
                passed = False
                message = f"undetermined at end of trial ({message})"

            # a plain end-of-trial verdict is decided at the final sim time;
            # overridden below if a live failure decided it earlier
            decided_at = last_state.data.time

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

            results.append(
                RequirementResult(
                    name=spec.name,
                    passed=passed,
                    message=message,
                    decided_at=decided_at,
                    **config,
                )
            )

        metric_results: list[MetricResult] = []
        metrics: list[MetricSpec] = list(self._metrics.values())
        for metric in metrics:
            measured, verdict = metric.evaluate(mojo_model, last_state, df)
            metric_results.append(measured)
            if verdict is not None:
                results.append(verdict)

        self.results = results
        self.metric_results = metric_results
        trial_dir = parquet_path.parent
        files: tuple[tuple[str, list[RequirementResult] | list[MetricResult]], ...] = (
            (REQUIREMENTS_FNAME, results),
            (METRICS_FNAME, metric_results),
        )
        for fname, saved in files:
            if saved:
                (trial_dir / fname).write_text(
                    json.dumps([r.model_dump() for r in saved], indent=2),
                    encoding="utf-8",
                )
