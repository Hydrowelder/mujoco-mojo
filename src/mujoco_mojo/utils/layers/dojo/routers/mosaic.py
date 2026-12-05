from __future__ import annotations

import asyncio
import hashlib
import json
import math
import re
import socket
import tempfile
from functools import lru_cache
from pathlib import Path
from typing import Any, TypedDict, get_args

import polars as pl
import stochas
from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import FileResponse, HTMLResponse

from mujoco_mojo.meta import LAB_DIR, PROFILES_DIR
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
from mujoco_mojo.utils.filters.filters import RotationFilter as _RotationFilter
from mujoco_mojo.utils.filters.filters import TranslationFilter as _TranslationFilter
from mujoco_mojo.utils.filters.filters import filter_adapter as _filter_adapter
from mujoco_mojo.utils.curve_fits import FitKind, FitPoint, FitReport
from mujoco_mojo.utils.input_groups import MAX_GROUP_SIZE
from mujoco_mojo.utils.log import get_logger

from .. import shared
from ..correlations import (
    AnyEffectReport,
    BoundsReport,
    CorrelationColumn,
    CorrelationReport,
    GroupRanking,
    MetricValues,
    PairPoints,
    RequirementsReport,
    RuleReport,
    TradeOff,
    any_effect_report,
    bounds_report,
    correlation_report,
    group_ranking,
    metric_values,
    pair_fits,
    pair_points,
    requirements_report,
    rule_report,
    trade_off,
    trial_columns,
    trial_values,
)
from ..plot_config import PlotConfig as _PlotConfig
from ..trial_dists import (
    read_distributions,
    read_named_values,
    safe_param,
    extract_sampled_labels,
    sampled_values_in_dist_unit,
    split_nominal,
    z_and_percentile,
)
from ..plot_config import PlotProfile as _PlotProfile
from ..plot_config import PlotProfileTab as _PlotProfileTab
from ..trial_log import find_log_file, parse_log_file
from ..unit_conversions import UnitConversions, unit_conversions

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
    """
    Converts a polars `Series` to a plain Python list, replacing any `NaN`/`Infinity`/`-Infinity` with `None`.

    Starlette's `JSONResponse.render()` calls `json.dumps(..., allow_nan=False)`, which raises `ValueError: Out of range float values are not JSON compliant` for any of those three - unlike Python's own `json.dumps` default, which would otherwise silently emit the (strictly invalid) literal tokens `NaN`/`Infinity`/`-Infinity` rather than erroring. A non-float column (e.g. a string or bool signal) is returned via a plain `to_list()`, skipping the per-value scan entirely.
    """
    if not series.dtype.is_float():
        return series.to_list()
    values = series.fill_nan(None).to_list()
    return [None if v is not None and math.isinf(v) else v for v in values]


def _downsample(data: dict[str, list[Any]], max_points: int) -> dict[str, list[Any]]:
    """
    Downsample all columns in `data` to at most `max_points` rows.

    Uses uniform time-domain buckets when a time column is present: the full time range is divided into `max_points` equal-width intervals and one row is kept per interval. This gives equal temporal coverage regardless of variable timestep. Falls back to a uniform index stride when no time column exists.
    """
    lengths = {len(v) for v in data.values()}
    if not lengths:
        return data
    n = max(lengths)
    if n <= max_points:
        return data

    time_col = _TIME_COLUMN_NAME
    if time_col in data and len(data[time_col]) == n:
        t = data[time_col]
        t_min = float(t[0])
        t_max = float(t[-1])
        if t_max > t_min:
            span = t_max - t_min
            # compute bucket index for each row, then keep first row per bucket
            seen: set[int] = set()
            indices: list[int] = []
            for i, tv in enumerate(t):
                bucket = int((float(tv) - t_min) / span * max_points)
                bucket = min(bucket, max_points - 1)
                if bucket not in seen:
                    seen.add(bucket)
                    indices.append(i)
            return {
                col: [vals[i] for i in indices]
                for col, vals in data.items()
                if len(vals) == n
            }

    # fallback: uniform index stride
    stride = max(1, n // max_points)
    indices = list(range(0, n, stride))
    return {
        col: [vals[i] for i in indices] for col, vals in data.items() if len(vals) == n
    }


def _unit_group_dimension(units: list[str]) -> str | None:
    """Returns the Pint dimensionality string for a unit group, derived from its first parseable unit."""
    for u in units:
        try:
            return str(_ureg.parse_units(u).dimensionality)
        except Exception:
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
                except Exception:
                    continue
    except Exception:
        pass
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
    """
    `meta` with the unit the display unit system shows its column in.

    A column with a `dimension` is labeled with it, written in the system's units; for a built-in signal that is the unit `with_unit_system` converted its values to. A column with only a `unit` has nothing else to label it by, so it is labeled with the unit `unit_conversion` says its values became, and keeps its own unit when they were not converted (an angle). Its `group_unit` is dropped, since it came from the unit it was recorded in.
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
    m = re.match(r"Value error, Incompatible units: (.+?) and (.+?) \(", msg)
    if m:
        return f"Incompatible units: {m.group(1)} → {m.group(2)}"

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
    clean = re.sub(r"\s*\[type=\w+.*?\]\s*$", "", msg).strip()
    clean = clean.removeprefix("Value error,").strip()
    return (
        f"{prefix}{clean}"
        if clean
        else "Filter validation failed - check filter settings"
    )


def get_network_ip() -> str:
    """Detects the primary local network IP of the host machine."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        # Doesn't actually have to be reachable; just triggers IP selection
        s.connect(("8.8.8.8", 1))
        ip: str = s.getsockname()[0]
    except Exception:
        ip = "localhost"
    finally:
        s.close()
    return ip


@router.get("/", response_class=HTMLResponse)
async def get_mosaic(request: Request) -> HTMLResponse:
    """Serves the initial mosiac frame."""
    return shared.templates.TemplateResponse(
        request=request, name="mosaic.html", context={"request": request}
    )


@router.get("/api/trials")
async def get_valid_trials() -> dict[str, list[str]]:
    """Scans the workdir for folders containing telemetry data."""
    job = shared.CURRENT_JOB
    from mujoco_mojo.runtime.signal_manager import SignalManager

    if job is None:
        logger.warning("Mosaic accessed but CURRENT_JOB is None.")
        return {"trials": []}

    valid_trials = []

    for tn in job.trial_nums:
        trial_dir = job.trial_num_to_path(tn)

        # if there is a db and the trial is actually done
        if (
            trial_dir / SignalManager.default_output_name()
        ).exists() and tn in job._cache:
            valid_trials.append(trial_dir.name)

    valid_trials.sort()

    return {"trials": valid_trials}


@router.get("/api/trials/columns")
async def get_trial_columns() -> list[CorrelationColumn]:
    """The inputs, metrics, and requirements the Mosaic's tiles can be sorted and filtered by."""
    job = shared.CURRENT_JOB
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
    job = shared.CURRENT_JOB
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


@router.get("/api/correlations")
async def get_correlations() -> CorrelationReport:
    """The rank correlation of each input of the job with each metric and requirement."""
    job = shared.CURRENT_JOB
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
    job = shared.CURRENT_JOB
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
    job = shared.CURRENT_JOB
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
    job = shared.CURRENT_JOB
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
    job = shared.CURRENT_JOB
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
    job = shared.CURRENT_JOB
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
    job = shared.CURRENT_JOB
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
    job = shared.CURRENT_JOB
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
    job = shared.CURRENT_JOB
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
    job = shared.CURRENT_JOB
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
    job = shared.CURRENT_JOB

    if not job:
        raise HTTPException(status_code=404, detail="No active job found.")

    server_ip = get_network_ip()
    port = request.url.port or 8000

    # 1. Get the sorted list of all trials that actually have data
    from mujoco_mojo.runtime.signal_manager import SignalManager

    valid_ids = []
    for tn in job.trial_nums:
        path = job.trial_num_to_path(tn)
        if (path / SignalManager.default_output_name()).exists():
            valid_ids.append(path.name)

    if trial_id not in valid_ids:
        raise HTTPException(
            status_code=404,
            detail=f"Trial '{trial_id}' does not exist or has no telemetry data.",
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
            "external_url": f"http://{server_ip}:{port}",
            "show_quick_filters": MujocoMojoSettings().dojo.show_quick_filters,
            "column_metadata_fields": _column_metadata_fields(),
        },
    )


@router.get("/api/filter-schema")
async def get_filter_schema() -> list[dict[str, Any]]:
    """
    Returns metadata for all available filter types, derived from Pydantic models.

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
    """
    Returns PlotConfig's raw JSON schema, descriptions included - single
    source of truth for the Plot Editor's and JSON editor's hover tooltips
    (trial-viewer.ts), so a Field(description=...) change in plot_config.py
    shows up in both without any manual sync. Properties are keyed by their
    camelCase alias (e.g. "lineMode"), matching `config.*` in the frontend
    and the JSON editor's own document, since PlotConfig's model_config
    serializes by alias.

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
    """
    Returns the Python function that draws the plot as Trendify records, for the Export menu to copy and the JSON panel's Python tab to show.

    The body is the plot config as the page holds it. `PlotConfig.to_trendify_script` writes the function, so a plot SensAI is asked about gets the same one. A failure is logged with its traceback and sent back as the detail, which the page shows.
    """
    try:
        return {"script": config.to_trendify_script()}
    except Exception as exc:
        logger.exception("Could not write the Trendify script")
        raise HTTPException(
            status_code=500, detail=f"{type(exc).__name__}: {exc}"
        ) from exc


# ---------------------------------------------------------------------------
# Profiles  ·  named saved views stored in PROFILES_DIR
# ---------------------------------------------------------------------------


def _get_profiles_dir() -> Path:
    d: Path = PROFILES_DIR
    d.mkdir(parents=True, exist_ok=True)
    return d


def _sanitize_profile_name(name: str) -> str:
    """
    Return a filesystem-safe relative path from the user-supplied profile name.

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
    if not path.is_relative_to(d.resolve()):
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
    """
    Parse a profile's JSON payload, transparently upgrading the legacy
    single-`PlotConfig`-per-file format to a one-tab `PlotProfile`.

    The `"tabs" in data` check is an explicit, cheap discriminator rather
    than relying on `ValidationError` control flow - it's also required for
    correctness, not just style: a bare `PlotConfig` payload would otherwise
    validate as a (new-format) `_PlotProfile` too, silently filling in
    defaults and dropping every field it doesn't recognize (`camel_case_dict`
    doesn't set `extra="forbid"`), which for an old single-config file means
    silently discarding the entire saved plot.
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
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        profile = _parse_profile(data, name)
    except (json.JSONDecodeError, ValidationError) as exc:
        raise HTTPException(
            status_code=422,
            detail=f"Profile '{name}' failed validation and cannot be loaded: {exc}",
        ) from exc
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
    """
    Save the current set of plot tabs as a named profile.

    With `overwrite=false` a profile that is already stored under the name this one sanitizes to is left alone and the request fails with 409, whose detail carries the stored name, so the caller can ask before replacing it. The names are compared the way the files are, so this agrees with what a save would write.

    `body` is a plain dict (not `_PlotProfile` directly) so the legacy-format
    discriminator in `_parse_profile` can run before Pydantic's own request
    validation would otherwise reject an old-shaped payload with a 422 - in
    practice the frontend only ever POSTs the current (tabs-based) format,
    but accepting a legacy body here too keeps this endpoint's behavior
    symmetric with `get_profile`. The Content-Length header is checked first
    as a lightweight size guard. Sub-folder paths (e.g. 'project/baseline')
    are supported; directories are created automatically.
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
            detail=f"Invalid profile payload: {exc}",
        ) from exc
    path = _resolve_profile_path(name)
    d = _get_profiles_dir()
    stored_name = path.relative_to(d).with_suffix("").as_posix()
    if path.exists() and not overwrite:
        raise HTTPException(status_code=409, detail={"name": stored_name})
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(profile.model_dump_json(), encoding="utf-8")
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
    d: Path = LAB_DIR
    d.mkdir(parents=True, exist_ok=True)
    return d


def _sanitize_lab_name(name: str) -> str:
    """
    Return a filesystem-safe relative path from the user-supplied lab name.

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
    return "/".join(safe) or "lab"


def _resolve_lab_path(name: str) -> Path:
    d = _get_lab_dir()
    path = (d / f"{_sanitize_lab_name(name)}.json").resolve()
    if not path.is_relative_to(d.resolve()):
        raise HTTPException(status_code=400, detail="Invalid lab name")
    return path


def _lab_meta(path: Path, d: Path) -> dict[str, Any]:
    """Parse a saved lab file and return metadata for the API."""
    from mujoco_mojo.utils.layers.dojo.lab_executor import LabExecutor

    try:
        graph = json.loads(path.read_text(encoding="utf-8"))
        exc = LabExecutor(graph)
        ti = exc._template_in_labels
        to = exc._template_out_labels
        return {
            "name": path.relative_to(d).with_suffix("").as_posix(),
            "modified": int(path.stat().st_mtime * 1000),
            "signal_in_columns": exc.signal_in_columns,
            "outputs": exc.output_labels,
            "is_template": bool(ti or to),
            "template_inputs": ti,
            "template_outputs": to,
        }
    except Exception:
        return {
            "name": path.relative_to(d).with_suffix("").as_posix(),
            "modified": int(path.stat().st_mtime * 1000),
            "signal_in_columns": [],
            "outputs": [],
            "is_template": False,
            "template_inputs": [],
            "template_outputs": [],
        }


@router.get("/api/lab")
async def list_labs() -> list[dict[str, Any]]:
    """List all saved lab graphs with their input column requirements and output labels."""
    d = _get_lab_dir()
    return [
        _lab_meta(f, d)
        for f in sorted(
            d.rglob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True
        )
    ]


@router.get("/api/lab/{name:path}")
async def get_lab(name: str) -> Any:
    """Return the raw LiteGraph JSON for a saved lab."""
    path = _resolve_lab_path(name)
    if not path.exists():
        raise HTTPException(status_code=404, detail="Lab not found")
    return json.loads(path.read_text(encoding="utf-8"))


@router.post("/api/lab/{name:path}")
async def save_lab(name: str, request: Request) -> dict[str, str]:
    """Save a LiteGraph graph JSON as a named lab."""
    cl = request.headers.get("content-length")
    if cl and int(cl) > _LAB_MAX_BYTES:
        raise HTTPException(status_code=413, detail="Lab payload too large")
    body = await request.json()
    path = _resolve_lab_path(name)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(body), encoding="utf-8")
    d = _get_lab_dir()
    return {"name": path.relative_to(d).with_suffix("").as_posix()}


@router.delete("/api/lab/{name:path}")
async def delete_lab(name: str) -> dict[str, str]:
    """Delete a saved lab."""
    path = _resolve_lab_path(name)
    if not path.exists():
        raise HTTPException(status_code=404, detail="Lab not found")
    path.unlink()
    d = _get_lab_dir()
    # Remove empty parent directories up to (but not including) the lab root.
    parent = path.parent
    while parent != d and parent.is_dir() and not any(parent.iterdir()):
        parent.rmdir()
        parent = parent.parent
    return {"deleted": path.relative_to(d).with_suffix("").as_posix()}


def _lab_dir_mtime() -> float:
    """Max mtime of any file in the lab directory; used as a cache key."""
    d = _get_lab_dir()
    try:
        mtimes = [f.stat().st_mtime for f in d.rglob("*.json")]
        return max(mtimes) if mtimes else 0.0
    except Exception:
        return 0.0


class _LabEntry(TypedDict):
    name: str
    si_cols: set[str]
    outputs: list[str]


@lru_cache(maxsize=32)
def _valid_lab_columns_cached(
    parquet_cols: frozenset[str], lab_mtime: float
) -> list[str]:
    """
    BFS to find all valid lab virtual column names for a given parquet column set.

    Mirrors the frontend loadLabSchemas logic. Cached by column frozenset + lab dir mtime.
    Returns a list of 'Lab/{name}/{output}' strings.
    """
    from mujoco_mojo.utils.layers.dojo.lab_executor import LabExecutor

    d = _get_lab_dir()
    labs: list[_LabEntry] = []
    for f in sorted(d.rglob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True):
        try:
            graph = json.loads(f.read_text(encoding="utf-8"))
            exc = LabExecutor(graph)
            labs.append(
                {
                    "name": f.relative_to(d).with_suffix("").as_posix(),
                    "si_cols": set(exc.signal_in_columns),
                    "outputs": exc.output_labels,
                }
            )
        except Exception:
            pass

    available: set[str] = set(parquet_cols)
    valid_cols: list[str] = []
    processed: set[str] = set()
    changed = True
    while changed:
        changed = False
        for lab in labs:
            name = lab["name"]
            if name in processed:
                continue
            if lab["si_cols"].issubset(available):
                processed.add(name)
                changed = True
                for out in lab["outputs"]:
                    col = f"{_LAB_PREFIX}/{name}/{out}"
                    valid_cols.append(col)
                    available.add(col)
    return valid_cols


@lru_cache(maxsize=32)
def _lab_column_metadata_cached(lab_mtime: float) -> dict[str, ColumnMetadata]:
    """Metadata declared on each lab's Signal Out nodes, keyed by 'Lab/{name}/{output}'. Cached by lab dir mtime."""
    from mujoco_mojo.utils.layers.dojo.lab_executor import LabExecutor

    d = _get_lab_dir()
    result: dict[str, ColumnMetadata] = {}
    for f in d.rglob("*.json"):
        try:
            exc = LabExecutor(json.loads(f.read_text(encoding="utf-8")))
            name = f.relative_to(d).with_suffix("").as_posix()
            for out, meta in exc.output_metadata.items():
                result[f"{_LAB_PREFIX}/{name}/{out}"] = meta
        except Exception:
            pass
    return result


def _column_metadata_fields() -> list[dict[str, Any]]:
    """
    Describes the fields `ColumnMetadata` declares, for the Lab's Signal Out node.

    Generated from the model's own JSON schema on every page render, so the node's fields cannot drift from the model. A field with a fixed set of values carries `options` (a combo in the UI); anything else is free text.
    """
    schema = ColumnMetadata.model_json_schema()
    defs = schema.get("$defs", {})
    fields: list[dict[str, Any]] = []
    for name, prop in schema["properties"].items():
        variants = [v for v in prop.get("anyOf", [prop]) if v.get("type") != "null"]
        variant = variants[0] if variants else {}
        if "$ref" in variant:
            variant = defs[variant["$ref"].rsplit("/", 1)[-1]]
        fields.append(
            {
                "name": name,
                "description": prop.get("description", ""),
                "options": variant.get("enum"),
            }
        )
    return fields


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
    """
    Fetches a single column. 'mtime' is the cache-breaker. If the file changes, the mtime changes, triggering a fresh read even if the path and column name are the same.
    """
    return pl.scan_parquet(path).select(col_name).collect().to_series().to_list()


@router.get("/{trial_id}/data", response_model=None)
async def get_trial_data(
    trial_id: str,
    cols: str = Query(None),
    filters: str = Query(None),
    display_unit_system: str | None = Query(None),
    max_points: int | None = Query(None, gt=0),
) -> dict[str, Any]:
    """
    Loops over the columns in the trial_id provided and returns their data.

    Args:
        trial_id (str): Trial to search (e.g. `"trial_001"`).
        cols (str, optional): Comma separated list of column names to return data for (e.g. `"/Bodies/body1/xpos:x,/Bodies/body2/xpos:m"`). Defaults to Query(None).
        filters (str, optional): String representation of filters to be applied sequentially. Defaults to Query(None).
        display_unit_system (str, optional): Named unit system to convert data into before returning (e.g. `"si"`, `"ips"`). Only columns whose metadata carries a resolvable unit or dimension are converted. Defaults to Query(None).
        max_points (int, optional): Maximum number of data points per trace. When the raw data exceeds this limit the response is downsampled using uniform time-domain buckets. Defaults to Query(None).

    Raises:
        HTTPException: Raised if no shared.CURRENT_JOB was set.
        HTTPException: Raised if the database path for the trial was found.
        HTTPException: Raised if an error occured while extracting data from the database.

    Returns:
        dict: Dictionary containing split columns and their associated data.

    """
    from mujoco_mojo.runtime.signal_manager import SignalManager

    job = shared.CURRENT_JOB
    if not job:
        raise HTTPException(status_code=404, detail="No job active")

    db_path = (
        job.workdir / "trials" / trial_id / SignalManager.default_output_name()
    ).resolve()

    if not db_path.exists():
        raise HTTPException(
            status_code=404, detail=f"Database not found for {trial_id}"
        )

    # use the files last modified time as a cache breaker
    mtime = db_path.stat().st_mtime

    # Parquet-only manifest (cached), then augment with valid lab virtual columns.
    parquet_manifest = _get_column_manifest(db_path, mtime)
    lab_mtime = _lab_dir_mtime()
    lab_extra = _valid_lab_columns_cached(frozenset(parquet_manifest["all"]), lab_mtime)
    if lab_extra:
        raw_manifest = _get_mojo_df(db_path, mtime).mojo.get_manifest(
            extra_columns=list(lab_extra),
            column_metadata={
                **_get_column_metadata(db_path, mtime),
                **_lab_column_metadata_cached(lab_mtime),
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

        # ── Collect lab SI columns before building the df ─────────────────────
        # Lab virtual columns are computed from the graph, not read from parquet.
        # We load executors now so we can add their parquet SI deps to fetch_targets.
        lab_cols = [c for c in requested if c.startswith(f"{_LAB_PREFIX}/")]
        from collections import defaultdict as _dd

        by_lab: dict[str, list[tuple[str, str]]] = _dd(list)
        lab_executors: dict[str, Any] = {}

        if lab_cols:
            from mujoco_mojo.utils.layers.dojo.lab_executor import LabExecutor

            for col in lab_cols:
                # Lab names may themselves contain '/' (nested folders), so split
                # from the right - the output label is always the final segment.
                rest = col[len(_LAB_PREFIX) + 1 :]
                if "/" in rest:
                    lab_name, output_label = rest.rsplit("/", 1)
                    by_lab[lab_name].append((col, output_label))

            # Load executors transitively so chained labs have their deps available.
            to_load = list(by_lab.keys())
            while to_load:
                name = to_load.pop()
                if name in lab_executors:
                    continue
                lab_path = _resolve_lab_path(name)
                if not lab_path.exists():
                    continue
                try:
                    g = json.loads(lab_path.read_text(encoding="utf-8"))
                    lab_executors[name] = LabExecutor(g)
                    for si_col in lab_executors[name].signal_in_columns:
                        if si_col.startswith(f"{_LAB_PREFIX}/"):
                            dep_rest = si_col[len(_LAB_PREFIX) + 1 :]
                            if "/" in dep_rest:
                                dep_lab_name = dep_rest.rsplit("/", 1)[0]
                                if dep_lab_name not in lab_executors:
                                    to_load.append(dep_lab_name)
                except Exception:
                    pass

            # Add parquet SI columns and the time column to fetch_targets.
            extra_si: set[str] = set()
            for executor in lab_executors.values():
                for si_col in executor.signal_in_columns:
                    if si_col in available_cols:
                        extra_si.add(si_col)
                # Sibling vector components and quaternion/origin columns needed by
                # any in-graph Rotation or Translation node - without these,
                # apply_with_context() can't find the columns it needs and the
                # transform is a no-op.
                for dep_col in executor.frame_dependencies:
                    if dep_col in available_cols:
                        extra_si.add(dep_col)
            if _TIME_COLUMN_NAME in available_cols:
                extra_si.add(_TIME_COLUMN_NAME)
            existing_targets = set(fetch_targets)
            fetch_targets.extend(c for c in extra_si if c not in existing_targets)

        # ── Pre-flight: ensure Rotation/Translation filter dependencies are fetched ──
        # Parse filters early (errors are tolerated; full parse happens again below).
        if filters:
            try:
                _preflight = _filter_adapter.validate_python(json.loads(filters))
                _existing = set(fetch_targets)
                for _col, _flist in _preflight.items():
                    for _f in _flist:
                        if not isinstance(_f, (_RotationFilter, _TranslationFilter)):
                            continue
                        # Sibling vector components for the column being transformed -
                        # fetched unconditionally (cheap if unused) since either
                        # quat_col or origin_col alone is enough to need them, and a
                        # RotationFilter with neither set is just a no-op.
                        if (
                            _col.endswith(":x")
                            or _col.endswith(":y")
                            or _col.endswith(":z")
                        ):
                            _base = _col.rsplit(":", 1)[0]
                            for _comp in ("x", "y", "z"):
                                _sib = f"{_base}:{_comp}"
                                if _sib in available_cols and _sib not in _existing:
                                    fetch_targets.append(_sib)
                                    _existing.add(_sib)
                        # Quaternion components (RotationFilter only, when set)
                        if isinstance(_f, _RotationFilter) and _f.quat_col:
                            for _comp in ("w", "x", "y", "z"):
                                _qc = f"{_f.quat_col}:{_comp}"
                                if _qc in available_cols and _qc not in _existing:
                                    fetch_targets.append(_qc)
                                    _existing.add(_qc)
                        # Origin (frame position) components, when set
                        if _f.origin_col:
                            for _comp in ("x", "y", "z"):
                                _oc = f"{_f.origin_col}:{_comp}"
                                if _oc in available_cols and _oc not in _existing:
                                    fetch_targets.append(_oc)
                                    _existing.add(_oc)
            except Exception:
                pass

        # early exit for no found columns
        if not fetch_targets:
            return {"columns": column_manifest, "data": {}}

        # assemble dataframe
        raw_data = {
            col: _get_atomic_column(db_path, col, mtime) for col in fetch_targets
        }
        df = MojoDataFrame.from_dict(raw_data)

        # apply display unit system conversion before filters so filter params operate in display units
        if display_unit_system and display_unit_system in _UNIT_SYSTEMS:
            target_us = _UNIT_SYSTEMS[display_unit_system]
            df = df.mojo.with_unit_system(
                target_us, column_metadata=_get_column_metadata(db_path, mtime)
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
        if lab_cols and lab_executors:
            lab_cols_set = set(lab_cols)

            # For transitive deps not directly requested, expose all their outputs
            # so downstream labs can use them as inputs via exec_df.
            all_by_lab: dict[str, list[tuple[str, str]]] = dict(by_lab)
            for lab_name, executor in lab_executors.items():
                if lab_name not in all_by_lab:
                    all_by_lab[lab_name] = [
                        (f"{_LAB_PREFIX}/{lab_name}/{out}", out)
                        for out in executor.output_labels
                    ]

            remaining = dict(all_by_lab)
            for _ in range(len(remaining) + 1):
                if not remaining:
                    break
                progress = False
                for lab_name in list(remaining.keys()):
                    if lab_name not in lab_executors:
                        del remaining[lab_name]
                        progress = True
                        continue
                    executor = lab_executors[lab_name]
                    # Wait until all lab-virtual SI deps are present in exec_df.
                    if any(
                        c not in exec_df.columns
                        for c in executor.signal_in_columns
                        if c.startswith(f"{_LAB_PREFIX}/")
                    ):
                        continue
                    try:
                        outputs = executor.execute(exec_df)
                        new_series: list[pl.Series] = []
                        for full_col, output_label in remaining[lab_name]:
                            if output_label in outputs:
                                s = outputs[output_label].rename(full_col)
                                new_series.append(s)
                                if full_col in lab_cols_set:
                                    data[full_col] = _json_safe_list(s)
                        if new_series:
                            exec_df = MojoDataFrame.from_pl(exec_df.hstack(new_series))
                        del remaining[lab_name]
                        progress = True
                    except Exception as exc:
                        logger.warning(f"Lab '{lab_name}' execution failed: {exc}")
                        del remaining[lab_name]
                        progress = True
                if not progress:
                    break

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

        # ── build response data, applying per-column filters where present ────
        for col in requested:
            if col.startswith(f"{_LAB_PREFIX}/"):
                # Lab output already in data; apply any stacked filters on top.
                filter_list = col_filters.get(col)
                if filter_list and col in data:
                    series = pl.Series(name=col, values=data[col], dtype=pl.Float64)
                    for f in filter_list:
                        f = origin_for_positions_only(f, _transform_type_of(col))
                        ctx = f.apply_with_context(series, exec_df)
                        if ctx is not None:
                            series = ctx
                        else:
                            tmp = pl.DataFrame({col: series})
                            tmp = tmp.with_columns(f.apply(pl.col(col)).alias(col))
                            series = tmp[col]
                    data[col] = _json_safe_list(series)
                continue
            if col not in df.columns:
                continue
            series = df[col]
            filter_list = col_filters.get(col)
            if filter_list:
                if series.dtype != pl.Float64:
                    series = series.cast(pl.Float64)
                for f in filter_list:
                    f = origin_for_positions_only(f, _transform_type_of(col))
                    # context-aware filters (e.g. derivative/integral wrt another col)
                    ctx = f.apply_with_context(series, df)
                    if ctx is not None:
                        series = ctx
                    else:
                        tmp = pl.DataFrame({col: series})
                        tmp = tmp.with_columns(f.apply(pl.col(col)).alias(col))
                        series = tmp[col]
            data[col] = _json_safe_list(series)

        if max_points is not None:
            data = _downsample(data, max_points)

        return {
            "columns": column_manifest,
            "data": data,
            "filter_errors": filter_errors,
        }

    except Exception as e:
        logger.error(f"Data retrieval failed for {trial_id}: {e}")
        raise HTTPException(status_code=500, detail="Internal Server Error")


_MEDIA_EXTENSIONS: frozenset[str] = frozenset({".mp4", ".webm", ".gif"})


def _read_file_fps(path: Path) -> float | None:
    """Reads fps from a media file synchronously. Returns None on failure."""
    try:
        if path.suffix.lower() in {".mp4", ".webm"}:
            import mediapy as media

            with media.VideoReader(path) as reader:
                return float(reader.fps)
        if path.suffix.lower() == ".gif":
            from PIL import Image as _Image

            img = _Image.open(path)
            duration_ms = float(img.info.get("duration", 100))
            return 1000.0 / max(duration_ms, 1.0)
    except Exception:
        pass
    return None


def _gif_webm_cache_path(gif_path: Path) -> Path:
    """
    Returns a stable path in the system temp directory for a GIF→WebM conversion.

    The cache key is the resolved path plus mtime so a changed GIF produces a new entry. The OS temp directory is cleaned up on reboot, keeping trial directories free of video blobs.
    """
    key = f"{gif_path.resolve()}:{gif_path.stat().st_mtime}"
    digest = hashlib.sha256(key.encode()).hexdigest()[:16]
    cache_dir = Path(tempfile.gettempdir()) / "mujoco_mojo_webm"
    cache_dir.mkdir(exist_ok=True)
    return cache_dir / f"{digest}.webm"


def _convert_gif_to_webm_sync(gif_path: Path, webm_path: Path) -> None:
    """Converts a GIF to WebM (VP9) using ffmpeg directly. Blocking. Run in executor."""
    import subprocess

    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-i",
            gif_path,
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
            webm_path,
        ],
        check=True,
        capture_output=True,
    )


def _resolve_trial_dir(trial_id: str) -> Path:
    """Resolves and validates a trial directory path, guarding against path traversal."""
    job = shared.CURRENT_JOB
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
        if p.suffix.lower() in _MEDIA_EXTENSIONS and not p.stem.endswith(".mojo_webm")
    )
    files = []
    for p in paths:
        fps = await loop.run_in_executor(None, _read_file_fps, p)
        files.append({"name": p.name, "fps": fps, "mtime": p.stat().st_mtime})
    return {"files": files}


@router.get("/{trial_id}/media/{filename}/as-webm")
async def get_gif_as_webm(trial_id: str, filename: str) -> FileResponse:
    """Converts a GIF to WebM on-demand, cached in the system temp directory."""
    trial_dir = _resolve_trial_dir(trial_id)
    gif_path = (trial_dir / filename).resolve()
    if not gif_path.is_relative_to(trial_dir):
        raise HTTPException(status_code=400, detail="Invalid filename")
    if not gif_path.is_file() or gif_path.suffix.lower() != ".gif":
        raise HTTPException(status_code=404, detail="File not found or not a gif")
    webm_path = _gif_webm_cache_path(gif_path)
    if not webm_path.exists():
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(None, _convert_gif_to_webm_sync, gif_path, webm_path)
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
        ".gif": "image/gif",
    }
    return FileResponse(
        file_path,
        media_type=_mime.get(file_path.suffix.lower(), "application/octet-stream"),
    )


def _chart_data(dist: stochas.AnyDist) -> dict[str, Any]:
    """
    Return chart data for the distribution tooltip.

    Categorical distributions are detected by duck-typing `choices` and rendered
    as a bar chart. Permutations expose `items` but have no meaningful density to
    plot, so only params are shown. All other distributions get a PDF/PMF trace
    plus a CDF trace on a secondary y-axis.
    """
    import numpy as np

    choices = getattr(dist, "choices", None)
    if isinstance(choices, dict):
        labels = [str(k) for k in choices]
        probs = [float(v) for v in choices.values()]
        return {
            "chart_type": "categorical",
            "pdf_x": [],
            "pdf_y": [],
            "cdf_x": [],
            "cdf_y": [],
            "cat_labels": labels,
            "cat_probs": probs,
            "is_discrete": True,
        }

    if getattr(dist, "items", None) is not None:
        return {
            "chart_type": "permutation",
            "pdf_x": [],
            "pdf_y": [],
            "cdf_x": [],
            "cdf_y": [],
            "cat_labels": [],
            "cat_probs": [],
            "is_discrete": True,
        }

    n = 200
    try:
        if isinstance(dist, stochas.DiscreteDistribution):
            k_low = int(dist.ppf(0.001))
            k_high = max(int(dist.ppf(0.999)), k_low + 1)
            k = np.arange(k_low, k_high + 1)
            pdf_y = np.asarray(dist.pmf(k), dtype=float)
            cdf_y = np.asarray(dist.cdf(k), dtype=float)
            xs = [float(v) for v in k]
            return {
                "chart_type": "discrete",
                "pdf_x": xs,
                "pdf_y": pdf_y.tolist(),
                "cdf_x": xs,
                "cdf_y": cdf_y.tolist(),
                "cat_labels": [],
                "cat_probs": [],
                "is_discrete": True,
            }
        if isinstance(dist, stochas.CauchyDistribution):
            x_low = dist.theta - 5 * dist.sigma
            x_high = dist.theta + 5 * dist.sigma
        else:
            x_low = float(dist.ppf(0.001))
            x_high = float(dist.ppf(0.999))
        x = np.linspace(x_low, x_high, n)
        pdf_y = np.asarray(dist.pdf(x), dtype=float)
        cdf_y = np.asarray(dist.cdf(x), dtype=float)
        return {
            "chart_type": "continuous",
            "pdf_x": x.tolist(),
            "pdf_y": pdf_y.tolist(),
            "cdf_x": x.tolist(),
            "cdf_y": cdf_y.tolist(),
            "cat_labels": [],
            "cat_probs": [],
            "is_discrete": False,
        }
    except Exception:
        return {
            "chart_type": "none",
            "pdf_x": [],
            "pdf_y": [],
            "cdf_x": [],
            "cdf_y": [],
            "cat_labels": [],
            "cat_probs": [],
            "is_discrete": dist.is_discrete,
        }


def _extract_sampled_permutations(
    named_raw: dict[str, Any], name: str
) -> list[list[Any]] | None:
    """Pull every drawn permutation out of a NamedValue's stored_value, where each draw is itself a list of items."""
    entry = named_raw.get(name) or named_raw.get("root", {}).get(name)
    if entry is None:
        return None
    sv = entry.get("stored_value")
    if isinstance(sv, list) and sv and all(isinstance(row, list) for row in sv):
        return sv
    return None


@router.get("/{trial_id}/dists")
async def get_trial_dists(trial_id: str) -> dict[str, Any]:
    """Returns per-trial distribution configs merged with sampled values and PDF/PMF data."""
    trial_dir = _resolve_trial_dir(trial_id)
    job = shared.CURRENT_JOB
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

    def _build_entries() -> list[dict[str, Any]]:
        entries = []
        for dist in dist_dict.values():
            chart = _chart_data(dist)
            is_permutation = chart["chart_type"] == "permutation"
            # permutations store each draw as a list of items (a 2D array overall), so
            # the flat-scalar/flat-label extractors below don't apply to them
            sampled_values = (
                None if is_permutation else sampled_values_in_dist_unit(named_raw, dist)
            )
            sampled = sampled_values[0] if sampled_values else None
            sampled_labels = (
                None if is_permutation else extract_sampled_labels(named_raw, dist.name)
            )
            sampled_permutations = (
                _extract_sampled_permutations(named_raw, dist.name)
                if is_permutation
                else None
            )
            z_score, percentile = z_and_percentile(dist, sampled)
            # nominal may be any type T (float, str, list...); expose as a
            # scalar float when possible, or as a string label (e.g. for
            # categorical nominals like "class_A"), mirroring sampled_value /
            # sampled_labels
            nominal, nominal_label = split_nominal(
                dist.nominal if dist.has_nominal else None
            )
            entries.append(
                {
                    "name": dist.name,
                    "dist_type": dist.dist_type,
                    "category": dist.category,
                    "units": str(dist.unit) if dist.unit is not None else "unset",
                    "nominal": nominal,
                    "nominal_label": nominal_label,
                    "sampled_value": sampled,
                    "sampled_values": sampled_values,
                    "sampled_labels": sampled_labels,
                    "sampled_permutations": sampled_permutations,
                    "z_score": z_score,
                    "percentile": percentile,
                    "is_discrete": chart["is_discrete"],
                    "chart_type": chart["chart_type"],
                    "pdf_x": chart["pdf_x"],
                    "pdf_y": chart["pdf_y"],
                    "cdf_x": chart["cdf_x"],
                    "cdf_y": chart["cdf_y"],
                    "cat_labels": chart["cat_labels"],
                    "cat_probs": chart["cat_probs"],
                    "params": {k: safe_param(v) for k, v in dist.table_params.items()},
                }
            )
        return entries

    entries = await loop.run_in_executor(None, _build_entries)
    return {"entries": entries}


@router.get("/{trial_id}/logs")
async def get_trial_logs(trial_id: str) -> dict[str, Any]:
    """
    Parses and returns the per-trial log file.

    Looks for `mojo.log` first; if absent, falls back to the first `*.log`
    file (by name) found in the trial directory.
    """
    log_path = find_log_file(_resolve_trial_dir(trial_id))
    if log_path is None:
        return {"filename": None, "entries": []}

    loop = asyncio.get_running_loop()
    entries = await loop.run_in_executor(None, parse_log_file, log_path)
    return {"filename": log_path.name, "entries": entries}
