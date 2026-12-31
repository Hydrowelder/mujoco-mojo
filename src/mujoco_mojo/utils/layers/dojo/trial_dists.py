# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""A trial's sampled inputs set against the distributions they were drawn from.

The Dojo's distributions panel (`routers/mosaic.py`), the Mosaic's input distributions (`correlations.py`) and SensAI's job agent (`utils/sensai/tools/dist_report.py`) all read a job's saved distributions and a trial's saved draws. What a draw is in the unit its distribution was declared in, its z-score, the nominal, and the data a distribution is charted from are worked out here, once, so they cannot disagree.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from itertools import islice
from pathlib import Path
from typing import Any, SupportsFloat

import stochas
from pint.errors import PintError
from pydantic_core import from_json

from mujoco_mojo.utils.defaults import (
    NAMED_VALUES_FNAME,
    STOCHAS_DIR_NAME,
    STOCHAS_DISTS_FNAME,
)
from mujoco_mojo.utils.filters.filters import ureg
from mujoco_mojo.utils.log import get_logger

logger = get_logger(__name__)

__all__ = [
    "WITH_MU_AND_SIGMA",
    "dist_entry",
    "extract_sampled_labels",
    "extract_sampled_values",
    "in_unit",
    "read_distributions",
    "read_named_values",
    "safe_param",
    "sampled_values_in_dist_unit",
    "sampled_values_of_trials",
    "split_nominal",
    "stored_unit",
    "z_and_percentile",
]


def read_distributions(workdir: Path) -> stochas.DistributionDict | None:
    """The distributions a job's trials were drawn from, or None when it saved none. Raises `ValueError` when the file is there but cannot be read as distributions."""
    path = workdir / STOCHAS_DIR_NAME / STOCHAS_DISTS_FNAME
    if not path.exists():
        return None
    try:
        return stochas.DistributionDict.model_validate_json(
            path.read_text(encoding="utf-8")
        )
    except Exception as exc:
        raise ValueError(f"{path}: {exc}") from exc


def read_named_values(trial_dir: Path) -> dict[str, Any]:
    """What a trial drew, as the JSON it was saved as. Empty when it saved none or the file cannot be read (it can hold non-standard JSON, such as Infinity from numpydantic), so a trial's draws are left out rather than failing the whole request."""
    path = trial_dir / NAMED_VALUES_FNAME
    if not path.exists():
        return {}
    try:
        # several times faster than `json`, which a job's worth of these files shows
        return from_json(path.read_bytes(), allow_inf_nan=True)
    except Exception as exc:
        logger.warning(f"Failed to parse {path}: {exc}")
        return {}


def split_nominal(nominal_raw: object) -> tuple[float | None, str | None]:
    """Return (nominal, nominal_label) for a distribution's nominal value.

    A nominal may be any type (float, str, list...). Numbers and numeric strings are exposed as a float, other strings and sequences as a label (e.g. for categorical nominals like "class_A").
    """
    if isinstance(nominal_raw, str):
        try:
            return float(nominal_raw), None
        except ValueError:
            return None, nominal_raw
    if isinstance(nominal_raw, (list, tuple)):
        return None, ", ".join(str(v) for v in nominal_raw)
    if isinstance(nominal_raw, SupportsFloat):
        try:
            return float(nominal_raw), None
        except (TypeError, ValueError):
            pass
    return None, None


# the distributions that have both a `mu` and a `sigma`, which a z-score is measured with. a test fails when a distribution gains both, so this list cannot fall behind
WITH_MU_AND_SIGMA = (
    stochas.NormalDistribution,
    stochas.TruncatedNormalDistribution,
    stochas.LaplaceDistribution,
)


def has_z_score(dist: stochas.AnyDist) -> bool:
    """Whether `dist` is one a z-score is given for, which is one with a `mu` and a `sigma`."""
    return isinstance(dist, WITH_MU_AND_SIGMA)


def z_and_percentile(
    dist: stochas.AnyDist, sampled: float | None
) -> tuple[float | None, float | None]:
    """Return (z_score, percentile) for a sampled value against a distribution.

    The z-score is given only for a distribution with a `mu` and a `sigma` (`WITH_MU_AND_SIGMA`); every other one has a percentile alone.
    """
    if sampled is None:
        return None, None
    try:
        pct = round(float(dist.cdf(sampled)) * 100, 1)
        if isinstance(dist, WITH_MU_AND_SIGMA) and float(dist.sigma) > 0:
            return round((sampled - float(dist.mu)) / float(dist.sigma), 3), pct
        return None, pct
    except Exception:
        return None, None


def safe_param(v: object) -> object:
    """Convert values that can't be serialized to standard JSON to a display string."""
    import math

    if isinstance(v, float) and math.isinf(v):
        return "-∞" if v < 0 else "∞"
    return v


def extract_sampled_values(named_raw: dict[str, Any], name: str) -> list[float] | None:
    """Pull every drawn scalar out of a NamedValue's stored_value, flattening any nesting."""
    import numpy as np

    entry = named_raw.get(name) or named_raw.get("root", {}).get(name)
    if entry is None:
        return None
    sv = entry.get("stored_value")
    if sv is None:
        return None
    try:
        flat = np.array(sv, dtype=float).flatten()
        return [float(v) for v in flat] if len(flat) > 0 else None
    except Exception:
        return None


def stored_unit(named_raw: dict[str, Any], name: str) -> str | None:
    """The unit a NamedValue's `stored_value` is expressed in, or `None` if none was recorded. Sampling converts a drawn value into the model's base unit and records that unit on the NamedValue, while the distribution keeps the unit it was declared in."""
    entry = named_raw.get(name) or named_raw.get("root", {}).get(name)
    unit = entry.get("unit") if entry else None
    if isinstance(unit, dict):
        unit = unit.get("name")
    return unit if isinstance(unit, str) and unit else None


def in_unit(
    values: list[float], from_unit: str | None, to_unit: str | None
) -> list[float]:
    """Re-expresses `values` from `from_unit` in `to_unit`. They come back as they were when either unit is unknown, when the units are the same, or when pint cannot convert between them, so an unrecognized unit leaves the number visible instead of hiding the row."""
    if not from_unit or not to_unit or from_unit == to_unit:
        return values
    import numpy as np

    try:
        converted = ureg.Quantity(np.asarray(values, dtype=float), from_unit).to(
            to_unit
        )
    except (PintError, ValueError, TypeError):
        return values
    return [float(v) for v in np.ravel(converted.magnitude)]


def sampled_values_in_dist_unit(
    named_raw: dict[str, Any], dist: stochas.AnyDist
) -> list[float] | None:
    """The drawn scalars for `dist`, in the unit `dist` was declared in. A distribution's parameters, nominal, and chart are all in its declared unit, so the drawn value has to be too, or the z-score and percentile compare a base-unit number against declared-unit parameters."""
    return sampled_values_of_trials([named_raw], dist)[0]


def sampled_values_of_trials(
    named_values: Sequence[dict[str, Any]], dist: stochas.AnyDist
) -> list[list[float] | None]:
    """`sampled_values_in_dist_unit` of each trial's named values. Pint is slow to call, so it converts once for each unit the draws were stored in, not once a trial."""
    found = [extract_sampled_values(named, dist.name) for named in named_values]
    if dist.unit is None:
        return found

    by_unit: defaultdict[str | None, list[int]] = defaultdict(list)
    for index, (named, values) in enumerate(zip(named_values, found, strict=True)):
        if values is not None:
            by_unit[stored_unit(named, dist.name)].append(index)

    unit = str(dist.unit)
    for stored, indexes in by_unit.items():
        joined = [value for index in indexes for value in found[index] or []]
        converted = iter(
            from_dimensionless_base(joined, unit)
            if stored is None
            else in_unit(joined, stored, unit)
        )
        for index in indexes:
            found[index] = list(islice(converted, len(found[index] or [])))
    return found


def from_dimensionless_base(values: list[float], unit: str) -> list[float]:
    """Undoes the scale sampling applied to a draw in a dimensionless unit such as degrees or percent. Those draws are converted to radians or a fraction but saved with no unit, since the unit system has no base unit to name for a dimensionless one, so without this a draw from 12 degrees reads as 0.2. A unit that has dimensions, or one pint cannot read, leaves the values as they were."""
    try:
        parsed = ureg.parse_units(unit)
        if ureg.get_dimensionality(parsed):
            return values
        scale = float(ureg.Quantity(1, parsed).to(ureg.dimensionless).magnitude)
    except (PintError, ValueError, TypeError):
        return values
    if scale in (0.0, 1.0):
        return values
    return [value / scale for value in values]


def extract_sampled_labels(named_raw: dict[str, Any], name: str) -> list[str] | None:
    """Pull every drawn label out of a NamedValue's stored_value for non-numeric distributions (e.g. categorical)."""
    entry = named_raw.get(name) or named_raw.get("root", {}).get(name)
    if entry is None:
        return None
    sv = entry.get("stored_value")
    if isinstance(sv, str):
        return [sv]
    if isinstance(sv, list) and sv and all(isinstance(v, str) for v in sv):
        return [v for v in sv if isinstance(v, str)]
    return None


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


def _chart_data(dist: stochas.AnyDist) -> dict[str, Any]:
    """Return chart data for a distribution.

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


def dist_entry(dist: stochas.AnyDist, named_raw: dict[str, Any]) -> dict[str, Any]:
    """A distribution as the Dojo shows it: its parameters, nominal and chart data, with what `named_raw` drew of it.

    Args:
        dist: The distribution.
        named_raw: What one trial drew, from `read_named_values`. When empty, nothing is sampled.

    Returns:
        The entry, in the shape of the page's `DistEntry`.

    """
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
        _extract_sampled_permutations(named_raw, dist.name) if is_permutation else None
    )
    z_score, percentile = z_and_percentile(dist, sampled)
    # nominal may be any type T (float, str, list...); expose as a
    # scalar float when possible, or as a string label (e.g. for
    # categorical nominals like "class_A"), mirroring sampled_value /
    # sampled_labels
    nominal, nominal_label = split_nominal(dist.nominal if dist.has_nominal else None)
    return {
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
