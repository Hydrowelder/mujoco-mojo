# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""The routes of the Mosaic, the trial viewer and the Signal Lab."""

from __future__ import annotations

import asyncio
import atexit
import hashlib
import json
import math
import re
import shutil
import tempfile
import time
from collections.abc import Collection
from functools import cache, lru_cache
from pathlib import Path
from typing import Any, get_args

import numpy as np
import polars as pl
from fastapi import APIRouter, HTTPException, Query, Request, Response
from fastapi.responses import FileResponse, HTMLResponse
from pint.errors import PintError
from pydantic import BaseModel, Field, ValidationError

from mujoco_mojo.meta import LAB_DIR, LAB_TRASH_DIR, PROFILES_DIR
from mujoco_mojo.settings import GenerateJsonSchemaWithDefaults, MujocoMojoSettings
from mujoco_mojo.typing import SignalCategory
from mujoco_mojo.utils.dataframe import (
    ColumnManifest,
    MojoDataFrame,
    origin_for_positions_only,
    unit_conversion,
)
from mujoco_mojo.utils.defaults import TIME_COLUMN_NAME as _TIME_COLUMN_NAME
from mujoco_mojo.stochas import UnitSystem as _UnitSystem
from mujoco_mojo.utils.signal_metadata import (
    ColumnMetadata,
    TransformType,
)
from mujoco_mojo.utils.signal_metadata import (
    resolve_dimension_metadata as _resolve_dim_meta,
)
from mujoco_mojo.utils.filters.filters import UNIT_GROUPS as _UNIT_GROUPS
from mujoco_mojo.utils.filters.filters import ureg as _ureg
from mujoco_mojo.utils.filters.filters import AnyFilter as _AnyFilter
from mujoco_mojo.utils.filters.filters import BaseFilter as _BaseFilter
from mujoco_mojo.utils.filters.filters import FilterType as _FilterType
from mujoco_mojo.utils.filters.filters import filter_adapter as _filter_adapter
from mujoco_mojo.utils.curve_fits import FitKind, FitPoint, FitReport
from mujoco_mojo.utils.input_groups import MAX_GROUP_SIZE
from mujoco_mojo.utils.log import get_logger
from mujoco_mojo.utils.utils import ffmpeg_file, find_program, get_local_ip
from mujoco_mojo.utils.statusing import TRIAL_STATUS_FNAME, Completion, JobStatus

from .. import (
    lab_index,
    lab_inspect,
    lab_move,
    lab_problems,
    lab_run,
    lab_script,
    lab_trash,
    lab_variables,
    shared,
)
from ..correlations import (
    AnyEffectReport,
    BoundsReport,
    CorrelationColumn,
    CorrelationReport,
    GroupRanking,
    InputDraws,
    MetricValues,
    PairPoints,
    RequirementsReport,
    RuleReport,
    ScoreHistory,
    TradeOff,
    any_effect_report,
    bounds_report,
    correlation_report,
    group_ranking,
    input_draws,
    metric_values,
    pair_fits,
    pair_points,
    requirements_report,
    rule_report,
    score_history,
    trade_off,
    trial_columns,
    trial_values,
)
from ..lab_graph import LabGraph, editor_catalog
from ..plot_config import PlotConfig as _PlotConfig
from ..trial_dists import (
    dist_entry,
    read_distributions,
    read_named_values,
)
from ..plot_config import PlotProfile as _PlotProfile
from ..plot_config import PlotProfileTab as _PlotProfileTab
from ..trial_log import find_log_file, parse_log_file
from ..unit_conversions import UnitConversions, unit_conversions
from ..validation import validation_summary

logger = get_logger(__name__)

router = APIRouter()

# Derived from FilterType enum ; automatically includes any new filter type added to filters.py.
# Used to identify the filter name in Pydantic error location tuples when formatting messages.
_FILTER_TYPE_NAMES: set[str] = {str(ft) for ft in _FilterType}

# Derived from AnyFilter's union members ; automatically includes any new filter class.
# AnyFilter = Annotated[ScaleFilter | AbsoluteValueFilter | ..., Field(discriminator="type")]
# get_args(AnyFilter)[0] is the bare union; get_args of that gives the individual classes.
_annotated_args = get_args(_AnyFilter)
_FILTER_CLASSES: list[type[_BaseFilter]] = (
    list(get_args(_annotated_args[0])) if _annotated_args else []
)


_UNIT_SYSTEMS: dict[str, _UnitSystem] = {
    "si": _UnitSystem.si(),
    "cgs": _UnitSystem.cgs(),
    "fps": _UnitSystem.fps(),
    "ips": _UnitSystem.ips(),
    "fff": _UnitSystem.fff(),
}


def _json_safe_list(series: pl.Series) -> list[Any]:
    """Converts a polars `Series` to a plain Python list, replacing any `NaN`/`Infinity`/`-Infinity` with `None`.

    Starlette's `JSONResponse.render()` calls `json.dumps(..., allow_nan=False)`, which raises `ValueError: Out of range float values are not JSON compliant` for any of those three - unlike Python's own `json.dumps` default, which would otherwise silently emit the (strictly invalid) literal tokens `NaN`/`Infinity`/`-Infinity` rather than erroring. A non-float column (e.g. a string or bool signal) is returned via a plain `to_list()`, skipping the per-value scan entirely.

    Returns:
        The values, safe to send as JSON.

    """
    if not series.dtype.is_float():
        return series.to_list()
    values = series.fill_nan(None).to_list()
    return [None if v is not None and math.isinf(v) else v for v in values]


def _peak_rows(values: list[Any], max_points: int) -> list[int]:
    """The rows of a column's lows and highs, among those that have a value."""
    column = np.array(values, dtype=float)
    filled = np.flatnonzero(np.isfinite(column))
    return [
        int(filled[i]) for i in lab_inspect.extreme_rows(column[filled], max_points)
    ]


def _downsample(
    data: dict[str, list[Any]], max_points: int, keep_peaks: Collection[str] = ()
) -> dict[str, list[Any]]:
    """Downsample all columns in `data` to at most `max_points` rows.

    Uses uniform time-domain buckets when a time column is present: the full time range is divided into `max_points` equal-width intervals and one row is kept per interval. This gives equal temporal coverage regardless of variable timestep. Falls back to a uniform index stride when no time column exists.

    The columns of `keep_peaks` also keep their lows and highs, so up to that many more rows each come back. They are the ones with short features a stride would skip, such as a spectrum's narrow peaks.

    Returns:
        The columns cut to the rows kept, or `data` itself when it is short enough.

    """
    lengths = {len(v) for v in data.values()}
    if not lengths:
        return data
    n = max(lengths)
    if n <= max_points:
        return data

    t = data.get(_TIME_COLUMN_NAME, [])
    if len(t) == n and float(t[-1]) > float(t[0]):
        t_min = float(t[0])
        span = float(t[-1]) - t_min
        # compute bucket index for each row, then keep first row per bucket
        seen: set[int] = set()
        indices: list[int] = []
        for i, tv in enumerate(t):
            bucket = int((float(tv) - t_min) / span * max_points)
            bucket = min(bucket, max_points - 1)
            if bucket not in seen:
                seen.add(bucket)
                indices.append(i)
    else:
        # fallback: uniform index stride
        indices = list(range(0, n, max(1, n // max_points)))

    peaks = [
        _peak_rows(data[col], max_points)
        for col in keep_peaks
        if len(data.get(col, [])) == n
    ]
    if peaks:
        indices = sorted(set(indices).union(*peaks))
    return {
        col: [vals[i] for i in indices] for col, vals in data.items() if len(vals) == n
    }


def _unit_group_dimension(units: list[str]) -> str | None:
    """Returns the Pint dimensionality string for a unit group, derived from its first parseable unit."""
    for u in units:
        try:
            return str(_ureg.parse_units(u).dimensionality)
        except PintError:
            continue
    return None


@lru_cache(maxsize=256)
def _find_group_unit(unit_str: str) -> str | None:
    """Find a unit in UNIT_GROUPS that is scale-equivalent (factor=1.0) to unit_str."""
    try:
        src = _ureg.Quantity(1.0, unit_str)
        for _, units in _UNIT_GROUPS:
            for u in units:
                try:
                    if abs(src.to(u).magnitude - 1.0) < 1e-9:
                        return u
                except PintError:
                    continue
    except Exception:
        # a unit string read from a file can fail pint's parser in many ways, not only with its own errors
        logger.debug(f"Could not parse the unit {unit_str!r}", exc_info=True)
    return None


@lru_cache(maxsize=256)
def _find_group_unit_by_dimension(dimension: str) -> str | None:
    """Find the first unit in UNIT_GROUPS whose Pint dimensionality matches dimension."""
    for _, units in _UNIT_GROUPS:
        if _unit_group_dimension(units) == dimension:
            return units[0]
    return None


def _is_enum_column(meta: ColumnMetadata | None) -> bool:
    """True if `meta` labels an integer-coded signal, whose values are codes that no filter can meaningfully act on."""
    return meta is not None and bool(meta.enumeration_map)


def _augment_col_meta(meta: ColumnMetadata) -> ColumnMetadata:
    """Adds group_unit to column metadata if a matching unit group member can be found."""
    unit = meta.unit
    if unit:
        group = _find_group_unit(unit)
        if group and group != unit:
            return meta.model_copy(update={"group_unit": group})
        return meta
    dimension = meta.dimension
    if dimension and dimension != "[]":
        group = _find_group_unit_by_dimension(dimension)
        if group:
            return meta.model_copy(update={"group_unit": group})
    return meta


def _display_meta(meta: ColumnMetadata, unit_system: _UnitSystem) -> ColumnMetadata:
    """`meta` with the unit the display unit system shows its column in.

    A column with a `dimension` is labeled with it, written in the system's units; for a built-in signal that is the unit `with_unit_system` converted its values to. A column with only a `unit` has nothing else to label it by, so it is labeled with the unit `unit_conversion` says its values became, and keeps its own unit when they were not converted (an angle). Its `group_unit` is dropped, since it came from the unit it was recorded in.

    Returns:
        The metadata to label the column with.

    """
    if meta.dimension is None:
        conversion = unit_conversion(meta, unit_system)
        if conversion is None:
            return meta
        _, converted = conversion
        return meta.model_copy(update={"unit": converted, "group_unit": None})
    return _resolve_dim_meta(meta, unit_system)


_CONSTRAINT_OPS = {
    "less_than_equal": "≤",
    "less_than": "<",
    "greater_than_equal": "≥",
    "greater_than": ">",
}


def _format_filter_error(exc: Exception) -> str:
    """Format a Pydantic ValidationError into a short, human-readable message."""
    from pydantic import ValidationError

    if not isinstance(exc, ValidationError):
        return str(exc).split("\n")[0] or "Filter error"

    try:
        errors = exc.errors(include_url=False)
    except TypeError:
        errors = exc.errors()  # older pydantic build without include_url kwarg

    if not errors:
        return "Filter validation failed - check filter settings"

    first = errors[0]
    loc: tuple[Any, ...] = first.get("loc", ())
    msg: str = first.get("msg", "")
    err_type: str = first.get("type", "")
    ctx: dict[str, Any] = first.get("ctx", {}) or {}

    # Resolve filter type and field from location tuple
    # e.g. ('/Bodies/xpos:x', 0, 'low_pass', 'alpha') → filter='Low Pass', field='alpha'
    filter_label: str | None = None
    field_name: str | None = None
    for i, part in enumerate(loc):
        if isinstance(part, str) and part in _FILTER_TYPE_NAMES:
            filter_label = part.replace("_", " ").title()
            if i + 1 < len(loc) and isinstance(loc[i + 1], str):
                field_name = loc[i + 1]

    prefix = f"{filter_label}: " if filter_label else ""

    # ── Unit-specific model validator errors ──────────────────────────────
    m = re.match(r"Value error, Unknown unit definition: '(.+?)' is not defined", msg)
    if m:
        return f"Unknown unit '{m.group(1)}'"
    units = msg.removeprefix("Value error, Incompatible units: ")
    if units != msg:
        source, found_and, rest = units.partition(" and ")
        target, found_dimensions, _ = rest.partition(" (")
        if found_and and found_dimensions:
            return f"Incompatible units: {source} → {target}"

    # ── Generic model validator (custom @model_validator) ─────────────────
    if msg.startswith("Value error, "):
        clean = msg.removeprefix("Value error, ")
        return f"{prefix}{clean}"

    # ── Field-level numeric constraint (gt, ge, lt, le) ───────────────────
    if err_type in _CONSTRAINT_OPS:
        op = _CONSTRAINT_OPS[err_type]
        # Use next/in to avoid treating 0 as falsy (ctx.get("gt") or ... breaks on gt=0)
        limit = next((ctx[k] for k in ("gt", "ge", "lt", "le") if k in ctx), None)
        field_str = f"{field_name} " if field_name else ""
        return f"{prefix}{field_str}must be {op} {limit}"

    # ── Tagged-union discriminator mismatch (bad filter type string) ───────
    if "union" in err_type or "tagged" in err_type:
        return "Unknown filter type - check filter configuration"

    # ── Fallback: clean up the raw Pydantic message ───────────────────────
    clean = msg.strip()
    if clean.endswith("]"):
        clean = clean.partition("[type=")[0].strip()
    clean = clean.removeprefix("Value error,").strip()
    return (
        f"{prefix}{clean}"
        if clean
        else "Filter validation failed - check filter settings"
    )


@router.get("/", response_class=HTMLResponse)
async def get_mosaic(request: Request) -> HTMLResponse:
    """Serves the initial mosiac frame."""
    return shared.templates.TemplateResponse(
        request=request, name="mosaic.html", context={"request": request}
    )


async def _latest_job() -> JobStatus | None:
    """The job being shown, replaced first if another run has taken over its workdir."""
    job = shared.current_job()
    if job and (new_job := await asyncio.to_thread(job.reload_if_new_run)):
        job = new_job
        shared.replace_job(job)
    return job


@router.get("/api/trials")
async def get_valid_trials() -> dict[str, list[str]]:
    """The folders of the trials the Mosaic lists: the finished ones, and any with signals to plot."""
    job = await _latest_job()
    from mujoco_mojo.runtime.signal_manager import SignalManager

    if job is None:
        logger.warning("Mosaic accessed but CURRENT_JOB is None.")
        return {"trials": []}

    def listed() -> list[str]:
        found = []
        for tn in job.trial_nums:
            status = job.current_trial_status(tn)
            trial_dir = job.trial_num_to_path(tn)
            if status is not None and (
                status.completion is not Completion.INCOMPLETE
                or (trial_dir / SignalManager.default_output_name()).exists()
            ):
                found.append(trial_dir.name)
        return found

    return {"trials": sorted(await asyncio.to_thread(listed))}


@router.get("/api/trials/columns")
async def get_trial_columns() -> list[CorrelationColumn]:
    """The inputs, metrics, and requirements the Mosaic's tiles can be sorted and filtered by."""
    job = shared.current_job()
    if job is None:
        return []
    try:
        # reading every trial is too slow for the event loop
        return await asyncio.to_thread(trial_columns, job)
    except ValueError as exc:
        logger.exception("Could not read the job's columns")
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.get("/api/trials/values")
async def get_trial_values(column: str = Query(...)) -> dict[str, float | bool | str]:
    """Each trial's value in one column, such as `metric:peak_height`, by trial folder name."""
    job = shared.current_job()
    if job is None:
        raise HTTPException(status_code=503, detail="No job loaded")
    try:
        values = await asyncio.to_thread(trial_values, job, column)
    except ValueError as exc:
        logger.exception("Could not read a column of the job")
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    if values is None:
        raise HTTPException(status_code=404, detail=f"No column {column} in this job")
    return values


@router.get("/api/scores")
async def get_score_history(column: str | None = None) -> ScoreHistory | None:
    """The score of each trial of an optimization, or nothing for a job that has none. `column` is the key of a metric to give instead, such as `metric:peak_height`."""
    job = shared.current_job()
    if job is None:
        return None
    try:
        found = await asyncio.to_thread(score_history, job, column)
    except ValueError as exc:
        logger.exception("Could not read the scores of the job")
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    if found is None and column is not None:
        raise HTTPException(status_code=404, detail=f"No metric {column} in this job")
    return found


@router.get("/api/inputs/draws")
async def get_input_draws(column: str = Query(...)) -> InputDraws:
    """An input's distribution and what each trial drew of it. `column` is its column key, such as `input:mass`."""
    job = shared.current_job()
    if job is None:
        raise HTTPException(status_code=503, detail="No job loaded")
    try:
        found = await asyncio.to_thread(input_draws, job, column)
    except ValueError as exc:
        logger.exception("Could not read the draws of an input")
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    if found is None:
        raise HTTPException(status_code=404, detail=f"No input {column} in this job")
    return found


@router.get("/api/correlations")
async def get_correlations() -> CorrelationReport:
    """The rank correlation of each input of the job with each metric and requirement."""
    job = shared.current_job()
    if job is None:
        return CorrelationReport(reason="No job loaded.")
    try:
        # reading every trial is too slow for the event loop
        return await asyncio.to_thread(correlation_report, job)
    except ValueError as exc:
        logger.exception("Could not correlate the job")
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.get("/api/correlations/pair")
async def get_correlation_pair(
    source: str = Query(...), output: str = Query(...)
) -> PairPoints:
    """The trials behind one cell of the correlation matrix. `source` and `output` are column keys, such as `input:mass` and `metric:peak_height`."""
    job = shared.current_job()
    if job is None:
        raise HTTPException(status_code=503, detail="No job loaded")
    try:
        points = await asyncio.to_thread(pair_points, job, source, output)
    except ValueError as exc:
        logger.exception("Could not read the trials of a correlation")
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    if points is None:
        raise HTTPException(
            status_code=404, detail=f"No pair of {source} and {output} in this job"
        )
    return points


@router.get("/api/correlations/fits")
async def get_correlation_fits(
    source: str = Query(...),
    output: str = Query(...),
    fit: list[FitKind] = Query([]),
    through_x: float | None = Query(None, allow_inf_nan=False),
    through_y: float | None = Query(None, allow_inf_nan=False),
    unit: str | None = Query(None),
) -> FitReport:
    """Curves fitted to a metric's plot against an input. `through_x` and `through_y`, given together, are a point every curve passes through, its value in the recorded unit, and `unit` is the unit to fit the metric in."""
    job = shared.current_job()
    if job is None:
        raise HTTPException(status_code=503, detail="No job loaded")
    if (through_x is None) != (through_y is None):
        raise HTTPException(
            status_code=422, detail="A point takes both through_x and through_y"
        )
    through = (
        None
        if through_x is None or through_y is None
        else FitPoint(x=through_x, y=through_y)
    )
    try:
        report = await asyncio.to_thread(
            pair_fits, job, source, output, fit, through=through, unit=unit
        )
    except ValueError as exc:
        logger.warning(f"Could not fit {output} against {source}: {exc}")
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if report is None:
        raise HTTPException(
            status_code=404, detail=f"No pair of {source} and {output} in this job"
        )
    return report


@router.get("/api/correlations/any-effect")
async def get_any_effects() -> AnyEffectReport:
    """How much each metric and requirement of the job depends on each input in any way."""
    job = shared.current_job()
    if job is None:
        return AnyEffectReport(reason="No job loaded.")
    try:
        return await asyncio.to_thread(any_effect_report, job)
    except ValueError as exc:
        logger.exception("Could not measure what the inputs affect")
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.get("/api/rules")
async def get_rule(
    output: str = Query(...), unit: str | None = Query(None)
) -> RuleReport:
    """A rule of thumb for how the inputs work together on a metric or requirement. `output` is its column key, and `unit` the unit to give a metric's rule in."""
    job = shared.current_job()
    if job is None:
        raise HTTPException(status_code=503, detail="No job loaded")
    try:
        report = await asyncio.to_thread(rule_report, job, output, unit)
    except ValueError as exc:
        logger.warning(f"Could not find a rule for {output}: {exc}")
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if report is None:
        raise HTTPException(
            status_code=404, detail=f"No metric or requirement {output} in this job"
        )
    return report


@router.get("/api/pairs")
async def get_input_groups(
    output: str = Query(...), size: int = Query(2, ge=2, le=MAX_GROUP_SIZE)
) -> GroupRanking:
    """The groups of `size` inputs that explain most of one metric. `output` is its column key, such as `metric:peak_height`. Each request searches for a short while, so ask again while `searching`."""
    job = shared.current_job()
    if job is None:
        raise HTTPException(status_code=503, detail="No job loaded")
    try:
        ranking = await asyncio.to_thread(group_ranking, job, output, size)
    except ValueError as exc:
        logger.exception("Could not rank the groups of inputs")
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    if ranking is None:
        raise HTTPException(status_code=404, detail=f"No metric {output} in this job")
    return ranking


@router.get("/api/pairs/trade-off")
async def get_trade_off(
    first: str = Query(...),
    second: str = Query(...),
    output: str = Query(...),
    target: float | None = Query(None, allow_inf_nan=False),
    unit: str | None = Query(None),
) -> TradeOff:
    """A metric over two inputs, with the lines where a surface fitted to the trials is at the metric's limits and at `target`, a value in the recorded unit. `unit` is the unit to give the metric in."""
    job = shared.current_job()
    if job is None:
        raise HTTPException(status_code=503, detail="No job loaded")
    try:
        found = await asyncio.to_thread(
            trade_off, job, first, second, output, target=target, unit=unit
        )
    except ValueError as exc:
        logger.warning(f"Could not draw {output} over {first} and {second}: {exc}")
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if found is None:
        raise HTTPException(
            status_code=404,
            detail=f"No inputs {first} and {second} with a metric {output} in this job",
        )
    return found


@router.get("/api/requirements")
async def get_requirements(
    coverage: float | None = Query(None, gt=0, lt=1),
    confidence: float | None = Query(None, gt=0, lt=1),
    errors_fail: bool = Query(False),
    allowed_failures: int | None = Query(None, ge=0, le=10_000),
) -> RequirementsReport:
    """Whether each requirement is met: passes at least as often as `coverage`, with a confidence of `confidence`, counting errored trials as failures with `errors_fail`, and saying what it takes to allow `allowed_failures`. What is left out comes from the `statistics` settings."""
    job = shared.current_job()
    if job is None:
        return RequirementsReport(reason="No job loaded.")
    try:
        return await asyncio.to_thread(
            requirements_report,
            job,
            coverage,
            confidence,
            errors_fail,
            allowed_failures,
        )
    except ValueError as exc:
        logger.exception("Could not judge the requirements")
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.get("/api/bounds")
async def get_bounds(
    coverage: float | None = Query(None, gt=0, lt=1),
    confidence: float | None = Query(None, gt=0, lt=1),
) -> BoundsReport:
    """What the share `coverage` of all possible trials stays within, for each metric, at `confidence`. Either left out comes from the `statistics` settings."""
    job = shared.current_job()
    if job is None:
        return BoundsReport(reason="No job loaded.")
    try:
        return await asyncio.to_thread(bounds_report, job, coverage, confidence)
    except ValueError as exc:
        logger.exception("Could not bound the metrics")
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.get("/api/bounds/values")
async def get_metric_values(
    metric: str = Query(...),
    at: float | None = Query(None, allow_inf_nan=False),
    confidence: float | None = Query(None, gt=0, lt=1),
) -> MetricValues:
    """What the counted trials measured of one metric, by its column key, and how likely a trial is to land at or under `at`, a value in the recorded unit."""
    job = shared.current_job()
    if job is None:
        raise HTTPException(status_code=503, detail="No job loaded")
    try:
        found = await asyncio.to_thread(metric_values, job, metric, at, confidence)
    except ValueError as exc:
        logger.exception("Could not read a metric of the job")
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    if found is None:
        raise HTTPException(status_code=404, detail=f"No metric {metric} in this job")
    return found


@router.get("/api/unit-conversions")
async def get_unit_conversions(
    unit: list[str] = Query([]),
) -> dict[str, UnitConversions]:
    """The conversions from each `unit` into the unit filter's units, for showing a metric recorded in it."""
    return {name: unit_conversions(name) for name in unit}


@router.get("/{trial_id}", response_class=HTMLResponse)
async def get_trial_viewer(request: Request, trial_id: str) -> HTMLResponse:
    """Land here when clicking a trial."""
    job = await _latest_job()

    if not job:
        raise HTTPException(status_code=404, detail="No active job found.")

    server_ip = get_local_ip()
    port = request.url.port or 8000

    # 1. Get the sorted list of all trials that have started, whatever they saved
    def started(shown: JobStatus) -> list[str]:
        return [
            shown.trial_num_to_path(tn).name
            for tn in shown.trial_nums
            if shown.current_trial_status(tn) is not None
        ]

    valid_ids = await asyncio.to_thread(started, job)

    if trial_id not in valid_ids:
        raise HTTPException(
            status_code=404, detail=f"Trial '{trial_id}' does not exist."
        )

    # 2. Find the neighbors of the current trial_id
    idx = valid_ids.index(trial_id)
    prev_id = valid_ids[idx - 1] if idx > 0 else None
    next_id = valid_ids[idx + 1] if idx < len(valid_ids) - 1 else None

    return shared.templates.TemplateResponse(
        request=request,
        name="trial_viewer.html",
        context={
            "request": request,
            "trial_id": trial_id,
            "prev_id": prev_id,
            "next_id": next_id,
            "external_url": f"http://{server_ip}:{port}",  # NOSONAR(S5332) the Dojo serves only http
            "show_quick_filters": MujocoMojoSettings().dojo.show_quick_filters,
            "lab_editor_types": editor_catalog(),
        },
    )


@router.get("/api/filter-schema")
async def get_filter_schema() -> list[dict[str, Any]]:
    """Returns metadata for all available filter types, derived from Pydantic models.

    Filter classes are auto-discovered from AnyFilter's union; no changes needed here
    when a new filter is added to filters.py.
    """
    from pydantic_core import PydanticUndefined

    def _infer_type(prop: dict[str, Any]) -> str:
        if prop.get("ui_type") == "col":
            return "col"
        if prop.get("ui_type") == "quat_col":
            return "quat_col"
        if prop.get("ui_type") == "vec_col":
            return "vec_col"
        if prop.get("ui_type") == "select":
            return "select"
        if prop.get("ui_type") == "col_value":
            return "col_value"
        if "anyOf" in prop:
            non_null = [s for s in prop["anyOf"] if s.get("type") != "null"]
            prop = non_null[0] if non_null else {}
        t = prop.get("type", "")
        if t == "integer":
            return "int"
        if t == "number":
            return "float"
        if t == "boolean":
            return "bool"
        return "string"

    result = []
    for cls in _FILTER_CLASSES:
        schema = cls.model_json_schema()
        props = schema.get("properties", {})
        type_val = str(cls.model_fields["type"].default)

        params = []
        for name, field_info in cls.model_fields.items():
            if name in ("type", "enabled"):
                continue
            # model_json_schema() keys properties by alias when serialize_by_alias=True.
            # alias_generator may be a plain callable (to_camel) or an AliasGenerator
            # object; only call it when it's actually callable.
            ag = cls.model_config.get("alias_generator")
            generated = ag(name) if callable(ag) else name
            alias = field_info.alias or (
                generated if isinstance(generated, str) else name
            )
            prop = props.get(alias, props.get(name, {}))
            if "anyOf" in prop:
                non_null = [s for s in prop["anyOf"] if s.get("type") != "null"]
                prop_clean = {**prop, **(non_null[0] if non_null else {})}
            else:
                prop_clean = prop

            default = field_info.default
            if default is PydanticUndefined:
                default = None
            elif isinstance(default, float):
                default = round(float(default), 8)

            p: dict[str, Any] = {
                "name": alias,
                "type": _infer_type(prop),
                "default": default,
            }
            if p["type"] == "select" and "enum" in prop:
                p["options"] = prop["enum"]
            if any(s.get("type") == "null" for s in prop.get("anyOf", [])):
                p["nullable"] = True
            if "minimum" in prop_clean:
                p["min"] = prop_clean["minimum"]
            if "maximum" in prop_clean:
                p["max"] = prop_clean["maximum"]
            if "exclusiveMinimum" in prop_clean:
                p["exclusive_min"] = prop_clean["exclusiveMinimum"]
            if "exclusiveMaximum" in prop_clean:
                p["exclusive_max"] = prop_clean["exclusiveMaximum"]
            params.append(p)

        description = (cls.__doc__ or "").strip()
        description = description.split("\n")[0].strip()

        entry: dict[str, Any] = {
            "type": type_val,
            "label": type_val.replace("_", " ").title(),
            "description": description,
            "category": cls.category,
            "params": params,
        }
        if type_val == "unit":
            entry["unit_groups"] = [
                {
                    "label": label,
                    "units": units,
                    "dimension": _unit_group_dimension(units),
                }
                for label, units in _UNIT_GROUPS
            ]
        result.append(entry)

    return result


@router.get("/api/plot-config-schema")
async def get_plot_config_schema() -> dict[str, Any]:
    """Returns PlotConfig's raw JSON schema, descriptions included - single source of truth for the Plot Editor's and JSON editor's hover tooltips (trial-viewer.ts), so a Field(description=...) change in plot_config.py shows up in both without any manual sync.

    Properties are keyed by their camelCase alias (e.g. "lineMode"), matching `config.*` in the frontend and the JSON editor's own document, since PlotConfig's model_config serializes by alias.

    Uses GenerateJsonSchemaWithDefaults (settings.py - the same generator
    the Dojo settings panel's own schema endpoint uses, not redefined here)
    for two extras beyond plain model_json_schema(): each field's
    description gets its default value appended, and each enum type in
    $defs gets an `x-enum-descriptions` map of value -> attribute-docstring
    (e.g. GridMode.ALL's own docstring), since standard JSON Schema's
    `enum` keyword has no room for per-value metadata - that's what lets a
    dropdown show a tooltip on "Major + Minor" itself, not just on the
    Gridlines field as a whole.
    """
    return _PlotConfig.model_json_schema(
        schema_generator=GenerateJsonSchemaWithDefaults
    )


@router.post("/api/plot-config/trendify-script")
async def post_trendify_script(config: _PlotConfig) -> dict[str, str]:
    """Returns the Python function that draws the plot as Trendify records, for the Export menu to copy and the JSON panel's Python tab to show.

    The body is the plot config as the page holds it. `PlotConfig.to_trendify_script` writes the function, with the functions of the saved labs the plot reads ahead of it, so a plot SensAI is asked about gets the same one. A failure is logged with its traceback and sent back as the detail, which the page shows.

    Returns:
        The function's source under `script`.

    Raises:
        HTTPException: 500 if the script cannot be written.

    """
    try:
        # imported here, as `to_trendify_script` does, so Jinja loads on first use
        from ..plot_script import render_with_saved_labs

        return {"script": render_with_saved_labs(config, _resolve_lab_path)}
    except Exception as exc:
        logger.exception("Could not write the Trendify script")
        raise HTTPException(
            status_code=500, detail=f"{type(exc).__name__}: {exc}"
        ) from exc


# ---------------------------------------------------------------------------
# Profiles  ·  named saved views stored in PROFILES_DIR
# ---------------------------------------------------------------------------


def _get_profiles_dir() -> Path:
    # resolved, as the paths inside it are, so the two compare when a home folder is a symlink
    d: Path = PROFILES_DIR.resolve()
    d.mkdir(parents=True, exist_ok=True)
    return d


def _sanitize_profile_name(name: str) -> str:
    """Return a filesystem-safe relative path from the user-supplied profile name.

    Supports folder separators, e.g. 'robotics/arm_reach/baseline'.
    Each segment is sanitized independently; empty segments are dropped.
    """
    name = name.strip()[:256]
    segments = [s.strip() for s in name.split("/") if s.strip()]
    safe: list[str] = []
    for seg in segments:
        seg = re.sub(r"[^\w\s\-]", "", seg)
        seg = re.sub(r"\s+", "_", seg)
        seg = re.sub(r"_+", "_", seg).strip("_")
        if seg:
            safe.append(seg[:64])
    return "/".join(safe) or "profile"


def _resolve_profile_path(name: str) -> Path:
    """Return the resolved path for a profile, raising 400 if it escapes the profiles dir."""
    d = _get_profiles_dir()
    path = (d / f"{_sanitize_profile_name(name)}.json").resolve()
    if not path.is_relative_to(d):
        raise HTTPException(status_code=400, detail="Invalid profile name")
    return path


@router.get("/api/profiles")
async def list_profiles() -> list[dict[str, Any]]:
    """List all saved profiles, including those in sub-folders."""
    d = _get_profiles_dir()
    profiles = [
        {
            "name": f.relative_to(d).with_suffix("").as_posix(),
            "modified": int(f.stat().st_mtime * 1000),
        }
        for f in sorted(
            d.rglob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True
        )
    ]
    return profiles


def _parse_profile(data: object, name: str) -> _PlotProfile:
    """Parse a profile's JSON payload, transparently upgrading the legacy single-`PlotConfig`-per-file format to a one-tab `PlotProfile`.

    The `"tabs" in data` check is an explicit, cheap discriminator rather
    than relying on `ValidationError` control flow - it's also required for
    correctness, not just style: a bare `PlotConfig` payload would otherwise
    validate as a (new-format) `_PlotProfile` too, silently filling in
    defaults and dropping every field it doesn't recognize (`camel_case_dict`
    doesn't set `extra="forbid"`), which for an old single-config file means
    silently discarding the entire saved plot.

    Returns:
        The profile.

    """
    if isinstance(data, dict) and "tabs" in data:
        return _PlotProfile.model_validate(data)
    legacy = _PlotConfig.model_validate(data)
    return _PlotProfile(tabs=[_PlotProfileTab(config=legacy)])


@router.get("/api/profiles/{name:path}")
async def get_profile(name: str) -> dict[str, Any]:
    """Return the saved profile (tabs + active index), validated against the schema."""
    from pydantic import ValidationError

    path = _resolve_profile_path(name)
    if not path.exists():
        raise HTTPException(status_code=404, detail="Profile not found")
    # the page names the profile in front of what is sent
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        profile = _parse_profile(data, name)
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except ValidationError as exc:
        raise HTTPException(status_code=422, detail=validation_summary(exc)) from exc
    return profile.model_dump()


_PROFILE_MAX_BYTES = (
    512 * 1024
)  # 512 KB (more than enough for any real set of plot tabs)


@router.post("/api/profiles/{name:path}")
async def save_profile(
    name: str,
    request: Request,
    body: dict[str, Any],
    overwrite: bool = Query(True),
) -> dict[str, str]:
    """Save the current set of plot tabs as a named profile.

    With `overwrite=false` a profile that is already stored under the name this one sanitizes to is left alone and the request fails with 409, whose detail carries the stored name, so the caller can ask before replacing it. The names are compared the way the files are, so this agrees with what a save would write.

    `body` is a plain dict (not `_PlotProfile` directly) so the legacy-format
    discriminator in `_parse_profile` can run before Pydantic's own request
    validation would otherwise reject an old-shaped payload with a 422 - in
    practice the frontend only ever POSTs the current (tabs-based) format,
    but accepting a legacy body here too keeps this endpoint's behavior
    symmetric with `get_profile`. The Content-Length header is checked first
    as a lightweight size guard. Sub-folder paths (e.g. 'project/baseline')
    are supported; directories are created automatically.

    Returns:
        The stored name under `name`.

    Raises:
        HTTPException: 413 for too large a payload, 422 for one that is not a profile, 409 for a taken name without `overwrite`, 500 if it cannot be written.

    """
    from pydantic import ValidationError

    cl = request.headers.get("content-length")
    if cl and int(cl) > _PROFILE_MAX_BYTES:
        raise HTTPException(status_code=413, detail="Profile payload too large")
    try:
        profile = _parse_profile(body, name)
    except ValidationError as exc:
        raise HTTPException(
            status_code=422,
            detail=validation_summary(exc),
        ) from exc
    try:
        path = _resolve_profile_path(name)
        stored_name = path.relative_to(_get_profiles_dir()).with_suffix("").as_posix()
        if path.exists() and not overwrite:
            raise HTTPException(status_code=409, detail={"name": stored_name})
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(profile.model_dump_json(), encoding="utf-8")
    except OSError as exc:
        logger.exception(f"Could not save the profile '{name}'")
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return {"name": stored_name}


@router.delete("/api/profiles/{name:path}")
async def delete_profile(name: str) -> dict[str, str]:
    """Delete a saved profile."""
    path = _resolve_profile_path(name)
    if not path.exists():
        raise HTTPException(status_code=404, detail="Profile not found")
    path.unlink()
    d = _get_profiles_dir()
    # Remove empty parent directories up to (but not including) the profiles root.
    parent = path.parent
    while parent != d and parent.is_dir() and not any(parent.iterdir()):
        parent.rmdir()
        parent = parent.parent
    return {"deleted": path.relative_to(d).with_suffix("").as_posix()}


# ---------------------------------------------------------------------------
# Lab  ·  filter graph configs stored in LAB_DIR
# ---------------------------------------------------------------------------

_LAB_PREFIX = SignalCategory.LAB  # Virtual column category shown in the Y-axis selector
_LAB_MAX_BYTES = 1024 * 1024  # 1 MB


def _get_lab_dir() -> Path:
    # resolved for the same reason as the profiles folder
    d: Path = LAB_DIR.resolve()
    d.mkdir(parents=True, exist_ok=True)
    return d


def _sanitize_lab_name(name: str) -> str:
    """`_sanitize_lab_path`, naming a lab `lab` when nothing of its name is left."""
    return _sanitize_lab_path(name) or "lab"


def _sanitize_lab_path(name: str) -> str:
    """Return a filesystem-safe relative path from the user-supplied name of a lab or folder.

    Supports folder separators, e.g. 'robotics/arm_reach/baseline'.
    Each segment is sanitized independently; empty segments are dropped.
    """
    name = name.strip()[:256]
    segments = [s.strip() for s in name.split("/") if s.strip()]
    safe: list[str] = []
    for seg in segments:
        seg = re.sub(r"[^\w\s\-]", "", seg)
        seg = re.sub(r"\s+", "_", seg)
        seg = re.sub(r"_+", "_", seg).strip("_")
        if seg:
            safe.append(seg[:64])
    return "/".join(safe)


def _resolve_lab_path(name: str) -> Path:
    d = _get_lab_dir()
    path = (d / f"{_sanitize_lab_name(name)}.json").resolve()
    if not path.is_relative_to(d):
        raise HTTPException(status_code=400, detail="Invalid lab name")
    return path


@router.get("/api/lab")
async def list_labs() -> list[dict[str, Any]]:
    """List all saved lab graphs with their input column requirements and output labels."""
    labs = await asyncio.to_thread(lab_index.read_labs, _get_lab_dir())
    return [lab.model_dump() for lab in labs]


@router.get("/api/lab/{name:path}")
async def get_lab(name: str, response: Response) -> Any:
    """Return the raw JSON of a saved lab, with its revision in the `X-Lab-Revision` header."""
    path = _resolve_lab_path(name)
    if not path.exists():
        raise HTTPException(status_code=404, detail="Lab not found")
    content = path.read_bytes()
    response.headers["X-Lab-Revision"] = lab_index.revision_of(content)
    return json.loads(content)


@router.post("/api/lab/{name:path}")
async def save_lab(
    name: str, request: Request, create: bool = False, expect: str | None = None
) -> dict[str, str]:
    """Save a graph's JSON as a named lab. With `create` it has to be a new one, and with `expect` it has to still be at that revision."""
    cl = request.headers.get("content-length")
    if cl and int(cl) > _LAB_MAX_BYTES:
        raise HTTPException(status_code=413, detail="Lab payload too large")
    body = await request.json()
    try:
        LabGraph.model_validate(body)
    except ValidationError as e:
        raise HTTPException(
            status_code=422, detail=f"Not a lab graph: {validation_summary(e)}"
        ) from e
    path = _resolve_lab_path(name)
    if create:
        # cleaning the name would otherwise call it `lab`, or take a folder for it
        if not _sanitize_lab_path(name.rpartition("/")[2]):
            raise HTTPException(status_code=400, detail="Give it a name.")
        if path.exists():
            raise HTTPException(
                status_code=409,
                detail=f'A lab named "{_sanitize_lab_name(name)}" is already there.',
            )
    if expect is not None:
        if not path.exists():
            raise HTTPException(status_code=409, detail="The lab is no longer there.")
        if lab_index.revision_of(path.read_bytes()) != expect:
            raise HTTPException(status_code=409, detail="The lab has changed.")
    path.parent.mkdir(parents=True, exist_ok=True)
    content = json.dumps(body).encode()
    path.write_bytes(content)
    lab_index.forget(path)
    d = _get_lab_dir()
    return {
        "name": path.relative_to(d).with_suffix("").as_posix(),
        "revision": lab_index.revision_of(content),
    }


@router.delete("/api/lab/{name:path}")
async def delete_lab(name: str) -> dict[str, str]:
    """Move a saved lab to the trash, from which it can be restored for a while."""
    path = _resolve_lab_path(name)
    if not path.exists():
        raise HTTPException(status_code=404, detail="Lab not found")
    d = _get_lab_dir()
    entry = lab_trash.trash_lab(d, LAB_TRASH_DIR.resolve(), path, time.time_ns())
    return {"deleted": path.relative_to(d).with_suffix("").as_posix(), "id": entry}


@router.get("/api/lab-trash")
async def list_deleted_labs() -> list[lab_trash.TrashedLab]:
    """List the deleted labs that can still be restored, the last deleted first."""
    return lab_trash.list_trash(LAB_TRASH_DIR.resolve(), time.time_ns())


@router.post("/api/lab-trash/{entry_id}")
async def restore_deleted_lab(entry_id: str) -> dict[str, str]:
    """Put a deleted lab back where it was."""
    try:
        name = lab_trash.restore_lab(
            _get_lab_dir(), LAB_TRASH_DIR.resolve(), entry_id, time.time_ns()
        )
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    except FileExistsError as e:
        raise HTTPException(status_code=409, detail=str(e)) from e
    return {"name": name}


def _lab_trial(trial_id: str | None) -> tuple[Path | None, dict[str, ColumnMetadata]]:
    """The telemetry a lab on the canvas runs on, when there is one, and the metadata of every signal it may read."""
    from mujoco_mojo.runtime.signal_manager import SignalManager

    telemetry = None
    if shared.current_job() and trial_id:
        path = _resolve_trial_dir(trial_id) / SignalManager.default_output_name()
        telemetry = path if path.exists() else None
    metadata = lab_index.column_metadata(lab_index.read_labs(_get_lab_dir()))
    if telemetry is not None:
        metadata.update(_get_column_metadata(telemetry, telemetry.stat().st_mtime))
        metadata.update(lab_variables.variable_metadata(telemetry.parent))
    return telemetry, metadata


def _find_lab_problems(
    graph: LabGraph, trial_id: str | None
) -> list[lab_problems.LabProblem]:
    telemetry, metadata = _lab_trial(trial_id)
    return lab_problems.find_problems(graph, telemetry, _resolve_lab_path, metadata)


def _inspect_lab(
    graph: LabGraph, trial_id: str | None, max_points: int
) -> list[lab_inspect.InspectorData]:
    telemetry, metadata = _lab_trial(trial_id)
    if telemetry is None:
        return [
            lab_inspect.InspectorData(node=node.id, message="No trial is open.")
            for node in graph.nodes
            if node.kind == "inspector"
        ]
    return lab_inspect.inspect(
        graph, telemetry, _resolve_lab_path, metadata, max_points
    )


@router.post("/api/lab-inspect")
async def inspect_lab(
    graph: LabGraph,
    trial_id: str | None = None,
    max_points: int = Query(default=2000, ge=10, le=100_000),
) -> list[lab_inspect.InspectorData]:
    """What reaches each Inspector node of a lab as it is on the canvas, on a trial."""
    return await asyncio.to_thread(_inspect_lab, graph, trial_id, max_points)


@router.post("/api/lab-problems")
async def find_lab_problems(
    graph: LabGraph, trial_id: str | None = None
) -> list[lab_problems.LabProblem]:
    """What is wrong with a lab as it is on the canvas, saved or not, when run on a trial."""
    return await asyncio.to_thread(_find_lab_problems, graph, trial_id)


def _lab_script(graph: LabGraph, name: str) -> str:
    lab = _sanitize_lab_name(name)
    graphs = lab_script.read_graphs(
        [lab], _resolve_lab_path, {lab: graph.model_dump(mode="json")}
    )
    return lab_script.render_lab_functions([lab], graphs)


@router.post("/api/lab-script")
async def write_lab_script(graph: LabGraph, name: str) -> dict[str, str]:
    """The Python that does what a lab does, as it is on the canvas, for the lab named `name`.

    The labs it reads are saved ones, written as functions of their own. A lab that cannot be written is refused with the reason as the detail.

    Returns:
        The source under `script`.

    Raises:
        HTTPException: 422 if the lab cannot be written.

    """
    try:
        script = await asyncio.to_thread(_lab_script, graph, name)
    except lab_script.LabScriptError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {"script": script}


@router.get("/api/lab-folders")
async def list_lab_folders() -> list[str]:
    """List every folder of saved labs, the empty ones included."""
    d = _get_lab_dir()
    return sorted(p.relative_to(d).as_posix() for p in d.rglob("*") if p.is_dir())


class _LabFolder(BaseModel):
    """A folder of saved labs, e.g. `arm/reach`."""

    path: str


@router.post("/api/lab-folder")
async def make_lab_folder(folder: _LabFolder) -> _LabFolder:
    """Make a folder, and any above it that are not there yet."""
    name = _sanitize_lab_path(folder.path)
    if not name:
        raise HTTPException(status_code=400, detail="Give the folder a name.")
    d = _get_lab_dir()
    path = d / name
    if path.exists():
        raise HTTPException(status_code=409, detail=f'"{name}" is already there.')
    path.mkdir(parents=True)
    return _LabFolder(path=name)


@router.delete("/api/lab-folder/{path:path}")
async def delete_lab_folder(path: str) -> _LabFolder:
    """Delete a folder that holds no labs, with the empty folders in it."""
    d = _get_lab_dir()
    folder = (d / path).resolve()
    if folder == d or not folder.is_relative_to(d):
        raise HTTPException(status_code=400, detail="Invalid folder name")
    if not folder.is_dir():
        raise HTTPException(status_code=404, detail="Folder not found")
    inside = list(folder.rglob("*"))
    if any(p.is_symlink() or not p.is_dir() for p in inside):
        raise HTTPException(status_code=409, detail="The folder is not empty.")
    # deepest first
    for sub in sorted(inside, reverse=True):
        sub.rmdir()
    folder.rmdir()
    return _LabFolder(path=folder.relative_to(d).as_posix())


class _LabMove(BaseModel):
    """A saved lab, or with `is_folder` a folder of them, to move into the folder `into` (empty for the top), and to rename when `name` is given."""

    source: str
    into: str = ""
    is_folder: bool = False
    name: str | None = None


class _LabMoved(BaseModel):
    """Where the lab or folder is now, what that renamed, by old name, and the saved labs and profiles rewritten to follow."""

    path: str
    moved: dict[str, str]
    labs: list[str]
    profiles: list[str]
    revisions: dict[str, tuple[str, str]] = Field(default_factory=dict)
    """The revision of each rewritten lab before and after, so a tab that was in step with one stays so."""


@router.post("/api/lab-move")
async def move_lab(move: _LabMove) -> _LabMoved:
    """Move a saved lab or folder, renaming what refers to it in the saved labs and profiles."""
    d = _get_lab_dir()
    name = ""
    if move.name is not None:
        name = _sanitize_lab_path(move.name)
        if not name:
            raise HTTPException(status_code=400, detail="Give it a name.")
    try:
        renames = lab_move.move_labs(d, move.source, move.into, move.is_folder, name)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except FileExistsError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    path = lab_move.moved_path(move.source, move.into, name)
    if not renames:
        return _LabMoved(path=path, moved={}, labs=[], profiles=[])

    before = {
        p.relative_to(d).with_suffix("").as_posix(): lab_index.revision_of(
            p.read_bytes()
        )
        for p in d.rglob("*.json")
    }
    labs = lab_move.rename_in_files(d, renames)
    for name in labs:
        lab_index.forget(d / f"{name}.json")
    profiles = lab_move.rename_in_files(_get_profiles_dir(), renames)
    return _LabMoved(
        path=path,
        moved=renames,
        labs=[n for n in labs if n not in renames.values()],
        profiles=profiles,
        revisions={
            n: (before[n], lab_index.revision_of((d / f"{n}.json").read_bytes()))
            for n in labs
        },
    )


@lru_cache(maxsize=128)
def _get_mojo_df(path: Path, mtime: float) -> MojoDataFrame:
    """Zero-row MojoDataFrame for schema queries, cached by path and mtime."""
    return MojoDataFrame.read_parquet(path, n_rows=0)


@lru_cache(maxsize=128)
def _get_column_metadata(path: Path, mtime: float) -> dict[str, ColumnMetadata]:
    """Reads per-column signal metadata from the parquet footer, cached by path and mtime."""
    return MojoDataFrame.read_column_metadata(path)


@lru_cache(maxsize=128)
def _get_column_manifest(path: Path, mtime: float) -> ColumnManifest:
    """Retrieves all column names and their metadata from the table schema."""
    raw = _get_mojo_df(path, mtime).mojo.get_manifest(
        column_metadata=_get_column_metadata(path, mtime)
    )
    augmented = {
        col: _augment_col_meta(meta) for col, meta in raw["column_metadata"].items()
    }
    return {
        "all": raw["all"],
        "rotatable_vectors": raw["rotatable_vectors"],
        "available_quats": raw["available_quats"],
        "column_metadata": augmented,
    }


@lru_cache(maxsize=2048)
def _get_atomic_column(path: Path, col_name: str, mtime: float) -> list[Any]:
    """Fetches a single column. 'mtime' is the cache-breaker. If the file changes, the mtime changes, triggering a fresh read even if the path and column name are the same."""
    return pl.scan_parquet(path).select(col_name).collect().to_series().to_list()


@router.get("/{trial_id}/data", response_model=None)
async def get_trial_data(
    trial_id: str,
    cols: str = Query(None),
    filters: str = Query(None),
    display_unit_system: str | None = Query(None),
    max_points: int | None = Query(None, gt=0),
) -> dict[str, Any]:
    """Loops over the columns in the trial_id provided and returns their data.

    Args:
        trial_id (str): Trial to search (e.g. `"trial_001"`).
        cols (str, optional): Comma separated list of column names to return data for (e.g. `"/Bodies/body1/xpos:x,/Bodies/body2/xpos:m"`). Defaults to Query(None).
        filters (str, optional): String representation of filters to be applied sequentially. Defaults to Query(None).
        display_unit_system (str, optional): Named unit system to convert data into before returning (e.g. `"si"`, `"ips"`). Only columns whose metadata carries a resolvable unit or dimension are converted. Defaults to Query(None).
        max_points (int, optional): Maximum number of data points per trace. When the raw data exceeds this limit the response is downsampled using uniform time-domain buckets. Defaults to Query(None).

    Returns:
        dict: Dictionary containing split columns and their associated data.

    Raises:
        HTTPException: Raised if no shared.CURRENT_JOB was set.
        HTTPException: Raised if the database path for the trial was found.
        HTTPException: Raised if an error occured while extracting data from the database.

    """
    from mujoco_mojo.runtime.signal_manager import SignalManager

    job = shared.current_job()
    if not job:
        raise HTTPException(status_code=404, detail="No job active")

    db_path = (
        job.workdir / "trials" / trial_id / SignalManager.default_output_name()
    ).resolve()

    if not db_path.exists():
        # a trial that saved no telemetry still has a page, with nothing to plot
        if (_resolve_trial_dir(trial_id) / TRIAL_STATUS_FNAME).exists():
            nothing = ColumnManifest(
                all=[], rotatable_vectors=[], available_quats=[], column_metadata={}
            )
            return {"columns": nothing, "data": {}}
        raise HTTPException(
            status_code=404, detail=f"Database not found for {trial_id}"
        )

    # use the files last modified time as a cache breaker
    mtime = db_path.stat().st_mtime

    # Parquet-only manifest (cached), then augment with valid lab virtual columns.
    parquet_manifest = _get_column_manifest(db_path, mtime)
    labs = lab_index.read_labs(_get_lab_dir())
    lab_extra = lab_index.lab_columns(labs, parquet_manifest["all"])
    if lab_extra:
        raw_manifest = _get_mojo_df(db_path, mtime).mojo.get_manifest(
            extra_columns=list(lab_extra),
            column_metadata={
                **_get_column_metadata(db_path, mtime),
                **lab_index.column_metadata(labs),
            },
        )
        column_manifest: ColumnManifest = {
            **raw_manifest,
            "column_metadata": {
                col: _augment_col_meta(meta)
                for col, meta in raw_manifest["column_metadata"].items()
            },
        }
    else:
        column_manifest = parquet_manifest

    try:
        requested = cols.split(",") if cols else []
        # available_cols covers only parquet columns for actual fetch logic
        available_cols = set(parquet_manifest["all"])

        # determine columns to request
        fetch_targets = [c for c in requested if c in available_cols]

        # ── The other signals the filters read ────────────────────────────────
        filter_reads: set[str] = set()
        if filters:
            try:
                for col, stack in _filter_adapter.validate_python(
                    json.loads(filters)
                ).items():
                    for f in stack:
                        filter_reads.update(f.columns_read(col))
            except ValueError:
                pass  # bad JSON or a bad filter, which the full parse below reports
        filter_reads -= set(requested)
        fetch_targets.extend(sorted(filter_reads & set(available_cols)))

        # ── Collect lab SI columns before building the df ─────────────────────
        # Lab virtual columns are computed from the graph, not read from parquet.
        # We load executors now so we can add their parquet SI deps to fetch_targets.
        lab_cols = [
            c
            for c in [*requested, *sorted(filter_reads)]
            if c.startswith(f"{_LAB_PREFIX}/")
        ]
        lab_executors: dict[str, Any] = {}

        if lab_cols:
            lab_executors = lab_run.load_executors(
                (read[0] for c in lab_cols if (read := lab_run.split_lab_column(c))),
                _resolve_lab_path,
            )
            existing_targets = set(fetch_targets)
            fetch_targets.extend(
                c
                for c in lab_run.lab_inputs(lab_executors.values(), available_cols)
                if c not in existing_targets
            )

        # early exit for no found columns
        if not fetch_targets:
            return {"columns": column_manifest, "data": {}}

        # assemble dataframe
        raw_data = {
            col: _get_atomic_column(db_path, col, mtime) for col in fetch_targets
        }
        df = MojoDataFrame.from_dict(raw_data)
        # the trial's own values that the labs read, converted with the signals below
        df = lab_variables.add_variables(
            df, db_path.parent, lab_run.variable_names(lab_executors.values())
        )

        # apply display unit system conversion before filters so filter params operate in display units
        if display_unit_system and display_unit_system in _UNIT_SYSTEMS:
            target_us = _UNIT_SYSTEMS[display_unit_system]
            df = df.mojo.with_unit_system(
                target_us,
                column_metadata={
                    **_get_column_metadata(db_path, mtime),
                    **(
                        lab_variables.variable_metadata(db_path.parent)
                        if lab_executors
                        else {}
                    ),
                },
            )
            # update manifest column_metadata with resolved units and group_unit for the UI
            display_col_meta = {
                col: _augment_col_meta(_display_meta(meta, target_us))
                for col, meta in column_manifest["column_metadata"].items()
            }
            column_manifest = {
                "all": column_manifest["all"],
                "rotatable_vectors": column_manifest["rotatable_vectors"],
                "available_quats": column_manifest["available_quats"],
                "column_metadata": display_col_meta,
            }

        # parse validated filter stacks (col_name -> list[AnyFilter])
        col_filters: dict[str, Any] = {}
        filter_errors: list[str] = []
        if filters:
            try:
                col_filters = _filter_adapter.validate_python(json.loads(filters))
            except Exception as e:
                logger.warning(f"Could not parse filters for {trial_id}: {e}")
                filter_errors.append(_format_filter_error(e))

        data: dict[str, Any] = {}

        # ── Execute lab virtual columns (multi-pass for chained labs) ──────────
        # exec_df accumulates lab outputs alongside the raw fetched columns, so
        # that stacked filters on Lab/... columns (e.g. RotationFilter) can find
        # sibling Lab/... vector components via apply_with_context.
        exec_df = df
        if lab_executors:
            exec_df = lab_run.run_labs(df, lab_executors)
            for col in lab_cols:
                if col in requested and col in exec_df.columns:
                    data[col] = _json_safe_list(exec_df[col])

        column_meta = column_manifest["column_metadata"]

        # a filter on a code stream is meaningless, so enum columns keep their raw values
        col_filters = {
            col: stack
            for col, stack in col_filters.items()
            if not _is_enum_column(column_meta.get(col))
        }

        def _transform_type_of(col: str) -> TransformType | None:
            meta = column_meta.get(col)
            return meta.transform_type if meta else None

        def _run_stack(col: str, series: pl.Series, stack: list[Any]) -> pl.Series:
            for f in stack:
                f = origin_for_positions_only(f, _transform_type_of(col))
                try:
                    series = f.filtered(series, exec_df)
                except ValueError as exc:
                    # a setting the signal cannot take, such as a cutoff above what its sampling allows
                    filter_errors.append(_format_filter_error(exc))
            return series

        # ── build response data, applying per-column filters where present ────
        for col in requested:
            if col.startswith(f"{_LAB_PREFIX}/"):
                # Lab output already in data; apply any stacked filters on top.
                filter_list = col_filters.get(col)
                if filter_list and col in data:
                    series = pl.Series(name=col, values=data[col], dtype=pl.Float64)
                    data[col] = _json_safe_list(_run_stack(col, series, filter_list))
                continue
            if col not in df.columns:
                continue
            series = df[col]
            filter_list = col_filters.get(col)
            if filter_list:
                if series.dtype != pl.Float64:
                    series = series.cast(pl.Float64)
                series = _run_stack(col, series, filter_list)
            data[col] = _json_safe_list(series)

        if max_points is not None:
            # what a stride could skip over: a spectrum's peaks, a short kept stretch and a pulse
            sharp = {
                lab_run.lab_column(name, output)
                for name, executor in lab_executors.items()
                for output in (
                    executor.spectral_outputs
                    | executor.trimmed_outputs
                    | executor.pulse_outputs
                )
            }
            sharp.update(
                col
                for col, stack in col_filters.items()
                if any(f.type == _FilterType.TRIM for f in stack)
            )
            data = _downsample(data, max_points, sharp)

        # codeql[py/stack-trace-exposure] the page shows a bad filter's own message, never a traceback
        return {
            "columns": column_manifest,
            "data": data,
            "filter_errors": filter_errors,
        }

    except Exception as e:
        logger.error(f"Data retrieval failed for {trial_id}: {e}")
        raise HTTPException(status_code=500, detail="Internal Server Error")


_MEDIA_EXTENSIONS: frozenset[str] = frozenset({".mp4", ".webm", ".webp", ".gif"})


def _is_media(path: Path) -> bool:
    """Whether the Animation panel lists `path`. A `.webp` holding one picture is a snapshot, not a recording."""
    suffix = path.suffix.lower()
    if suffix != ".webp":
        return suffix in _MEDIA_EXTENSIONS

    from PIL import Image

    try:
        with Image.open(path, formats=["WEBP"]) as image:
            return bool(getattr(image, "is_animated", False))
    except OSError:
        return False


def _webp_timing(path: Path) -> tuple[float, list[int]]:
    """The frame rate of an animated WebP, and how many frames at that rate each of its pictures lasts, since encoders store a repeated picture once and hold it longer."""
    from PIL import Image

    durations: list[float] = []
    with Image.open(path, formats=["WEBP"]) as image:
        for index in range(getattr(image, "n_frames", 1)):
            image.seek(index)
            image.load()
            durations.append(max(float(image.info.get("duration", 100)), 1.0))
    shortest = min(durations)
    repeats = [round(duration / shortest) for duration in durations]
    return 1000.0 * sum(repeats) / sum(durations), repeats


@lru_cache(maxsize=1024)
def _read_file_fps(path: Path, mtime_ns: int, size: int) -> float | None:
    """Reads fps from a media file synchronously. Returns None on failure. The modification time and size are only the cache's key, so a file that is written again is read again."""
    try:
        if path.suffix.lower() in {".mp4", ".webm"}:
            import mediapy as media

            with media.VideoReader(path) as reader:
                return float(reader.fps)
        if path.suffix.lower() == ".webp":
            return _webp_timing(path)[0]
        if path.suffix.lower() == ".gif":
            from PIL import Image as _Image

            with _Image.open(path) as img:
                duration_ms = float(img.info.get("duration", 100))
            return 1000.0 / max(duration_ms, 1.0)
    except Exception:
        logger.debug(f"Could not read the frame rate of {path}", exc_info=True)
    return None


@cache
def _webm_cache_dir() -> Path:
    """This process's own folder in the system temp directory for converted animations, removed as it exits. Only this user can open it, so nobody else can put a video, or a link to another file, where one is about to be written."""
    folder = Path(tempfile.mkdtemp(prefix="mujoco_mojo_webm_"))
    atexit.register(shutil.rmtree, folder, ignore_errors=True)
    return folder


def _webm_cache_path(image_path: Path) -> Path:
    """Returns where the WebM converted from a GIF or WebP is kept, which is the same for as long as this process runs.

    The cache key is the resolved path plus mtime so a changed file produces a new entry, and the temp directory keeps trial directories free of video blobs.
    """
    key = f"{image_path.resolve()}:{image_path.stat().st_mtime}"
    digest = hashlib.sha256(key.encode()).hexdigest()[:16]
    return _webm_cache_dir() / f"{digest}.webm"


_WEBM_OUTPUT_ARGS: tuple[str, ...] = (
    # ensure even dimensions (required by most codecs)
    "-vf",
    "scale=trunc(iw/2)*2:trunc(ih/2)*2",
    "-c:v",
    "libvpx-vp9",
    "-b:v",
    "0",
    "-crf",
    "33",
    "-an",  # no audio
    "-pix_fmt",
    "yuv420p",
)


def _convert_gif_to_webm_sync(gif_path: Path, webm_path: Path) -> None:
    """Converts a GIF to WebM (VP9) using ffmpeg directly. Blocking. Run in executor."""
    import subprocess

    subprocess.run(  # noqa: S603, ffmpeg with local files only
        [
            find_program("ffmpeg"),
            "-y",
            # read as a GIF whatever it holds, so a playlist under that name is refused
            "-f",
            "gif",
            "-protocol_whitelist",
            "file",
            "-i",
            ffmpeg_file(gif_path),
            *_WEBM_OUTPUT_ARGS,
            ffmpeg_file(webm_path),
        ],
        check=True,
        capture_output=True,
    )


def _convert_webp_to_webm_sync(webp_path: Path, webm_path: Path) -> None:
    """Converts an animated WebP to WebM (VP9). ffmpeg cannot read one, so Pillow decodes it and pipes the frames to ffmpeg. Blocking. Run in executor."""
    import subprocess

    from PIL import Image

    fps, repeats = _webp_timing(webp_path)
    try:
        with Image.open(webp_path, formats=["WEBP"]) as image:
            width, height = image.size
            with subprocess.Popen(  # noqa: S603, ffmpeg with local files only
                [
                    find_program("ffmpeg"),
                    "-y",
                    "-f",
                    "rawvideo",
                    "-pix_fmt",
                    "rgb24",
                    "-s",
                    f"{width}x{height}",
                    "-r",
                    str(fps),
                    "-i",
                    "pipe:0",
                    *_WEBM_OUTPUT_ARGS,
                    ffmpeg_file(webm_path),
                ],
                stdin=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
            ) as process:
                if process.stdin is None:
                    raise RuntimeError("ffmpeg was started without an input pipe")
                for index, count in enumerate(repeats):
                    image.seek(index)
                    frame = image.convert("RGB").tobytes()
                    for _ in range(count):
                        process.stdin.write(frame)
        if process.returncode != 0:
            raise RuntimeError(f"ffmpeg could not convert {webp_path}")
    except Exception:
        # part of a video left behind would be served as the whole one
        webm_path.unlink(missing_ok=True)
        raise


def _resolve_trial_dir(trial_id: str) -> Path:
    """Resolves and validates a trial directory path, guarding against path traversal."""
    job = shared.current_job()
    if not job:
        raise HTTPException(status_code=503, detail="No job active")
    trials_root = (job.workdir / "trials").resolve()
    trial_dir = (trials_root / trial_id).resolve()
    if not trial_dir.is_relative_to(trials_root) or trial_dir == trials_root:
        raise HTTPException(status_code=400, detail="Invalid trial ID")
    return trial_dir


@router.get("/{trial_id}/media")
async def list_trial_media(trial_id: str) -> dict[str, Any]:
    """Lists media files in the trial directory with their fps metadata."""
    trial_dir = _resolve_trial_dir(trial_id)
    if not trial_dir.is_dir():
        return {"files": []}
    loop = asyncio.get_running_loop()
    paths = sorted(
        p
        for p in trial_dir.iterdir()
        if _is_media(p) and not p.stem.endswith(".mojo_webm")
    )
    stats = [p.stat() for p in paths]
    # a video's fps is read by starting ffmpeg, so the files are read at once
    fps = await asyncio.gather(
        *(
            loop.run_in_executor(None, _read_file_fps, p, s.st_mtime_ns, s.st_size)
            for p, s in zip(paths, stats)
        )
    )
    return {
        "files": [
            {"name": p.name, "fps": rate, "mtime": s.st_mtime}
            for p, s, rate in zip(paths, stats, fps)
        ]
    }


@router.get("/{trial_id}/media/{filename}/as-webm")
async def get_image_as_webm(trial_id: str, filename: str) -> FileResponse:
    """Converts a GIF or animated WebP to WebM on-demand, cached in the system temp directory."""
    trial_dir = _resolve_trial_dir(trial_id)
    image_path = (trial_dir / filename).resolve()
    if not image_path.is_relative_to(trial_dir):
        raise HTTPException(status_code=400, detail="Invalid filename")
    converters = {
        ".gif": _convert_gif_to_webm_sync,
        ".webp": _convert_webp_to_webm_sync,
    }
    convert = converters.get(image_path.suffix.lower())
    if convert is None or not image_path.is_file():
        raise HTTPException(status_code=404, detail="File not found or not an image")
    webm_path = _webm_cache_path(image_path)
    if not webm_path.exists():
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(None, convert, image_path, webm_path)
    return FileResponse(webm_path, media_type="video/webm")


@router.get("/{trial_id}/media/{filename}")
async def get_trial_media_file(trial_id: str, filename: str) -> FileResponse:
    """Serves a single media file from the trial directory."""
    trial_dir = _resolve_trial_dir(trial_id)
    file_path = (trial_dir / filename).resolve()
    if not file_path.is_relative_to(trial_dir):
        raise HTTPException(status_code=400, detail="Invalid filename")
    if not file_path.is_file() or file_path.suffix.lower() not in _MEDIA_EXTENSIONS:
        raise HTTPException(status_code=404, detail="File not found")
    _mime: dict[str, str] = {
        ".mp4": "video/mp4",
        ".webm": "video/webm",
        ".webp": "image/webp",
        ".gif": "image/gif",
    }
    return FileResponse(
        file_path,
        media_type=_mime.get(file_path.suffix.lower(), "application/octet-stream"),
    )


@router.get("/{trial_id}/dists")
async def get_trial_dists(trial_id: str) -> dict[str, Any]:
    """Returns per-trial distribution configs merged with sampled values and PDF/PMF data."""
    trial_dir = _resolve_trial_dir(trial_id)
    job = shared.current_job()
    if not job:
        raise HTTPException(status_code=503, detail="No job active")

    try:
        dist_dict = read_distributions(job.workdir)
    except ValueError as exc:
        logger.error(f"Failed to read the distributions: {exc}")
        raise HTTPException(
            status_code=500, detail=f"Failed to parse distribution metadata: {exc}"
        ) from exc
    if dist_dict is None:
        return {"entries": []}

    named_raw = read_named_values(trial_dir)

    loop = asyncio.get_running_loop()
    entries = await loop.run_in_executor(
        None, lambda: [dist_entry(dist, named_raw) for dist in dist_dict.values()]
    )
    return {"entries": entries}


@router.get("/{trial_id}/variables")
async def get_trial_variables(trial_id: str) -> list[lab_variables.TrialVariable]:
    """The values the trial has one of, which a Signal Lab's Variable node picks from."""
    trial_dir = _resolve_trial_dir(trial_id)
    found = await asyncio.to_thread(lab_variables.read_variables, trial_dir)
    # a number JSON cannot hold, such as infinity, is left out of the list
    return [v for v in found.values() if math.isfinite(v.value)]


@router.get("/{trial_id}/logs")
async def get_trial_logs(trial_id: str) -> dict[str, Any]:
    """Parses and returns the per-trial log file.

    Looks for `mojo.log` first; if absent, falls back to the first `*.log`
    file (by name) found in the trial directory.

    Returns:
        The log's `filename` and parsed `entries`, which are `None` and empty when there is no log.

    """
    log_path = find_log_file(_resolve_trial_dir(trial_id))
    if log_path is None:
        return {"filename": None, "entries": []}

    loop = asyncio.get_running_loop()
    entries = await loop.run_in_executor(None, parse_log_file, log_path)
    return {"filename": log_path.name, "entries": entries}
