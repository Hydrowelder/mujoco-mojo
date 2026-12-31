# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""The signal filters the Dojo and DataFrames apply."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from enum import StrEnum, auto
from typing import (
    TYPE_CHECKING,
    Annotated,
    ClassVar,
    Literal,
    Self,
    TypeGuard,
    get_args,
)

import numpy as np
import pint
import polars as pl
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, model_validator
from pydantic.alias_generators import to_camel

from mujoco_mojo.utils.defaults import TIME_COLUMN_NAME
from mujoco_mojo.utils.filters.calculus import derivative, integral, values_of
from mujoco_mojo.utils.filters.cleanup import detrend, hampel
from mujoco_mojo.utils.filters.frequency import frequency_filter, gaussian
from mujoco_mojo.utils.filters.logic import stretches, trim
from mujoco_mojo.utils.log import get_logger

logger = get_logger(__name__)

__all__ = [
    "UNIT_GROUPS",
    "AbsoluteValueFilter",
    "AnyFilter",
    "ClipFilter",
    "ComparisonFilter",
    "DeadbandFilter",
    "DerivativeFilter",
    "DetrendFilter",
    "ExpFilter",
    "FilterType",
    "FirstFilter",
    "FrequencyFilter",
    "GaussianFilter",
    "HampelFilter",
    "HighPassFilter",
    "IntegralFilter",
    "LastFilter",
    "LogFilter",
    "LowPassFilter",
    "MaxFilter",
    "MeanFilter",
    "MedianFilter",
    "MinFilter",
    "ModeFilter",
    "NormalizeFilter",
    "PowerFilter",
    "ReverseFilter",
    "RollingMeanFilter",
    "RollingMedianFilter",
    "RollingStatFilter",
    "RotationFilter",
    "RoundFilter",
    "SavitzkyGolayFilter",
    "ScaleFilter",
    "SignFilter",
    "SortFilter",
    "StandardDeviationFilter",
    "TaringFilter",
    "TranslationFilter",
    "TrigFilter",
    "TrimFilter",
    "UnitFilter",
    "WrapFilter",
    "filter_adapter",
    "is_trig_func",
]


class FilterType(StrEnum):
    """The kind of a filter."""

    # each value, which is what gets saved, is the member's name in lowercase
    SCALE = auto()
    """Multiply and offset."""
    ABSOLUTE_VALUE = auto()
    """Absolute value."""
    DERIVATIVE = auto()
    """Rate of change."""
    INTEGRAL = auto()
    """Running integral."""
    LOW_PASS = auto()
    """Exponential low pass."""
    HIGH_PASS = auto()
    """Exponential high pass."""
    CLIP = auto()
    """Limit to a range."""
    ROLLING_MEAN = auto()
    """Moving average."""
    TARING = auto()
    """Subtract the first value."""
    DEADBAND = auto()
    """Zero out small values."""
    WRAP = auto()
    """Wrap into a range."""
    MEDIAN = auto()
    """Moving median."""
    NORMALIZE = auto()
    """Scale to the range 0 to 1."""
    SAVITZKY_GOLAY = auto()
    """Savitzky-Golay smoothing."""
    FREQUENCY_FILTER = auto()
    """Filter by cutoff frequency."""
    GAUSSIAN = auto()
    """Gaussian smoothing over time."""
    HAMPEL = auto()
    """Replace outliers."""
    DETREND = auto()
    """Remove a trend."""
    ROLLING_STAT = auto()
    """Moving statistic."""
    UNIT = auto()
    """Convert units."""
    ROTATION = auto()
    """Rotate vectors into a frame."""
    TRANSLATION = auto()
    """Move positions to an origin."""
    LOG = auto()
    """Logarithm."""
    EXP = auto()
    """Exponential."""
    POWER = auto()
    """Raise to a power."""
    ROUND = auto()
    """Round."""
    TRIG = auto()
    """Trigonometric function."""
    SIGN = auto()
    """Sign of each value."""
    COMPARISON = auto()
    """Compare with a threshold."""
    STAT_MAX = auto()
    """Maximum."""
    STAT_MIN = auto()
    """Minimum."""
    STAT_MEAN = auto()
    """Mean."""
    STAT_MEDIAN = auto()
    """Median."""
    STAT_MODE = auto()
    """Mode."""
    STAT_STANDARD_DEVIATION = auto()
    """Standard deviation."""
    STAT_FIRST = auto()
    """First value."""
    STAT_LAST = auto()
    """Last value."""
    SORT = auto()
    """Sort the values."""
    REVERSE = auto()
    """Reverse the values."""
    TRIM = auto()
    """Remove samples."""


# which suffixes make up each kind of column a filter's field can name
_COLUMN_KINDS: dict[str, tuple[str, ...]] = {
    "col": ("",),
    "vec_col": (":x", ":y", ":z"),
    "quat_col": (":x", ":y", ":z", ":w"),
}


def _siblings(column: str) -> list[str]:
    """The three components of the vector `column` is one of, or nothing."""
    base, _, suffix = column.rpartition(":")
    return [f"{base}:{axis}" for axis in "xyz"] if suffix in ("x", "y", "z") else []


class BaseFilter(ABC, BaseModel):
    """Base class for all data transformations."""

    model_config = ConfigDict(
        extra="forbid",
        alias_generator=to_camel,
        populate_by_name=True,
        serialize_by_alias=True,
        use_attribute_docstrings=True,
    )
    category: ClassVar[str] = "Misc"
    """The heading the filter is listed under."""

    enabled: bool = True
    """Whether this filter step is active."""

    @abstractmethod
    def apply(self, expr: pl.Expr) -> pl.Expr:
        """Applies the transformation to a Polars expression."""

    def columns_read(self, column: str) -> list[str]:
        """The other signals this filter needs to work on `column`, going by the kind of column each of its fields names."""
        needed: list[str] = []
        for name, field in type(self).model_fields.items():
            extra = field.json_schema_extra
            kind = extra.get("ui_type") if isinstance(extra, dict) else None
            value = getattr(self, name)
            if value and isinstance(kind, str) and kind in _COLUMN_KINDS:
                needed.extend(f"{value}{suffix}" for suffix in _COLUMN_KINDS[kind])
        return needed

    def apply_with_context(
        self, series: pl.Series, df: pl.DataFrame
    ) -> pl.Series | None:
        """Override for filters that need access to other columns.

        Receives the current (already-transformed) series and the original dataframe.

        Returns:
            The filtered series, or None to fall back to apply(expr).

        """
        return None

    def filtered(self, series: pl.Series, df: pl.DataFrame) -> pl.Series:
        """`series` with this filter applied, reading whatever other columns it needs from `df`."""
        contextual = self.apply_with_context(series, df)
        if contextual is not None:
            return contextual
        # a statistic of the whole signal comes back as one value, which fills the column
        stepped = series.to_frame("_s").with_columns(
            self.apply(pl.col("_s")).alias("_s")
        )
        return stepped.to_series().alias(series.name)


class ScaleFilter(BaseFilter):
    """Applies a linear transformation: (value * factor) + offset."""

    category: ClassVar[str] = "Arithmetic"
    """The heading the filter is listed under."""

    type: Literal[FilterType.SCALE] = FilterType.SCALE
    """The discriminator type for Pydantic."""

    factor: float = 1.0
    """Multiplicative gain applied to the signal."""

    offset: float = 0.0
    """Additive constant applied after scaling."""

    def apply(self, expr: pl.Expr) -> pl.Expr:
        """Multiplies by the factor and adds the offset."""
        return (expr * self.factor) + self.offset


class AbsoluteValueFilter(BaseFilter):
    """Rectifies the signal by taking the magnitude of every sample."""

    category: ClassVar[str] = "Arithmetic"
    """The heading the filter is listed under."""

    type: Literal[FilterType.ABSOLUTE_VALUE] = FilterType.ABSOLUTE_VALUE
    """The discriminator type for Pydantic."""

    def apply(self, expr: pl.Expr) -> pl.Expr:
        """Takes the absolute value."""
        return expr.abs()


class DerivativeFilter(BaseFilter):
    """Computes the numerical rate of change using central differences.

    Useful for deriving velocity from position or acceleration from velocity.
    """

    category: ClassVar[str] = "Calculus"
    """The heading the filter is listed under."""

    type: Literal[FilterType.DERIVATIVE] = FilterType.DERIVATIVE
    """The discriminator type for Pydantic."""

    dt: float = Field(default=0.001, gt=0)
    """The time step between samples in seconds. Ignored when wrt_col is set."""

    wrt_col: str | None = Field(default=None, json_schema_extra={"ui_type": "col"})
    """Optional column to differentiate with respect to instead of a fixed dt. The result is missing where it is not moving."""

    def columns_read(self, column: str) -> list[str]:
        """The columns the filter needs, including time."""
        read = super().columns_read(column)
        # the two rates are taken over time
        return [*read, TIME_COLUMN_NAME] if read else read

    def apply(self, expr: pl.Expr) -> pl.Expr:
        """Differentiates with the fixed time step."""
        return expr.map_batches(
            lambda signal: derivative(signal, dt=self.dt), return_dtype=pl.Float64
        )

    def apply_with_context(
        self, series: pl.Series, df: pl.DataFrame
    ) -> pl.Series | None:
        """Differentiates with respect to another column."""
        if not self.wrt_col or self.wrt_col not in df.columns:
            return None
        time = df.get_column(TIME_COLUMN_NAME, default=None)
        return derivative(series, wrt=df[self.wrt_col], time=time, dt=self.dt)


class IntegralFilter(BaseFilter):
    """Computes the area under the signal using the trapezoidal rule.

    Useful for deriving position from velocity or calculating energy.
    """

    category: ClassVar[str] = "Calculus"
    """The heading the filter is listed under."""

    type: Literal[FilterType.INTEGRAL] = FilterType.INTEGRAL
    """The discriminator type for Pydantic."""

    dt: float = Field(default=0.001, gt=0)
    """The time step between samples in seconds. Ignored when wrt_col is set."""

    wrt_col: str | None = Field(default=None, json_schema_extra={"ui_type": "col"})
    """Optional column to integrate with respect to instead of a fixed dt."""

    def apply(self, expr: pl.Expr) -> pl.Expr:
        """Integrates with the fixed time step."""
        return expr.map_batches(
            lambda signal: integral(signal, dt=self.dt), return_dtype=pl.Float64
        )

    def apply_with_context(
        self, series: pl.Series, df: pl.DataFrame
    ) -> pl.Series | None:
        """Integrates with respect to another column."""
        if not self.wrt_col or self.wrt_col not in df.columns:
            return None
        return integral(series, wrt=df[self.wrt_col])


class LowPassFilter(BaseFilter):
    """Applies a 1st-order Exponential Moving Average (EMA) to smooth the signal.

    Effective for removing high-frequency noise while introducing slight phase lag.
    """

    category: ClassVar[str] = "Smoothing"
    """The heading the filter is listed under."""

    type: Literal[FilterType.LOW_PASS] = FilterType.LOW_PASS
    """The discriminator type for Pydantic."""

    alpha: float = Field(default=0.1, gt=0, le=1)
    """Smoothing factor (0 < alpha <= 1). Lower values result in heavier smoothing."""

    def apply(self, expr: pl.Expr) -> pl.Expr:
        """Takes the exponentially weighted mean."""
        return expr.ewm_mean(alpha=self.alpha)


class HighPassFilter(BaseFilter):
    """Removes low-frequency drift or steady-state offsets.

    Implemented as the complement of the Exponential Moving Average.
    """

    category: ClassVar[str] = "Smoothing"
    """The heading the filter is listed under."""

    type: Literal[FilterType.HIGH_PASS] = FilterType.HIGH_PASS
    """The discriminator type for Pydantic."""

    alpha: float = Field(default=0.1, gt=0, le=1)
    """Smoothing factor used for the underlying low-pass component."""

    def apply(self, expr: pl.Expr) -> pl.Expr:
        """Subtracts the exponentially weighted mean."""
        # HighPass = Original - LowPass
        return expr - expr.ewm_mean(alpha=self.alpha)


class ClipFilter(BaseFilter):
    """Clamps the signal values within a specified range."""

    category: ClassVar[str] = "Bounding"
    """The heading the filter is listed under."""

    type: Literal[FilterType.CLIP] = FilterType.CLIP
    """The discriminator type for Pydantic."""

    min: float | None = None
    """Optional lower bound; values below this will be set to min."""

    max: float | None = None
    """Optional upper bound; values above this will be set to max."""

    @model_validator(mode="after")
    def validate_range(self) -> ClipFilter:
        """Requires the minimum to be below the maximum."""
        if self.min is not None and self.max is not None:
            if self.min >= self.max:
                raise ValueError(
                    f"Clip min ({self.min}) must be less than max ({self.max})"
                )
        return self

    def apply(self, expr: pl.Expr) -> pl.Expr:
        """Limits the values to the range."""
        return expr.clip(lower_bound=self.min, upper_bound=self.max)


class RollingMeanFilter(BaseFilter):
    """Applies a sliding window average to the signal."""

    category: ClassVar[str] = "Smoothing"
    """The heading the filter is listed under."""

    type: Literal[FilterType.ROLLING_MEAN] = FilterType.ROLLING_MEAN
    """The discriminator type for Pydantic."""

    window: int = Field(default=10, gt=0)
    """Size of the sliding window in samples."""

    center: bool = True
    """If True, centers the window on the current sample to minimize phase lag."""

    def apply(self, expr: pl.Expr) -> pl.Expr:
        """Takes the mean over a moving window."""
        return expr.rolling_mean(window_size=self.window, center=self.center)


class TaringFilter(BaseFilter):
    """Offsets the entire signal so that the first sample is zero."""

    category: ClassVar[str] = "Bounding"
    """The heading the filter is listed under."""

    type: Literal[FilterType.TARING] = FilterType.TARING
    """The discriminator type for Pydantic."""

    def apply(self, expr: pl.Expr) -> pl.Expr:
        """Subtracts the first value."""
        return expr - expr.drop_nulls().first()


class DeadbandFilter(BaseFilter):
    """Suppresses noise around zero by forcing values below a threshold to zero."""

    category: ClassVar[str] = "Bounding"
    """The heading the filter is listed under."""

    type: Literal[FilterType.DEADBAND] = FilterType.DEADBAND
    """The discriminator type for Pydantic."""

    threshold: float = Field(default=0.01, ge=0)
    """Magnitude threshold; values where abs(x) <= threshold are set to 0."""

    def apply(self, expr: pl.Expr) -> pl.Expr:
        """Zeroes values within the threshold."""
        return pl.when(expr.abs() > self.threshold).then(expr).otherwise(0.0)


class WrapFilter(BaseFilter):
    """Keeps circular data (like Euler angles or radians) within a specific range.

    Ensures continuity when a signal crosses the upper or lower boundary.
    """

    category: ClassVar[str] = "Bounding"
    """The heading the filter is listed under."""

    type: Literal[FilterType.WRAP] = FilterType.WRAP
    """The discriminator type for Pydantic."""

    lb: float = -np.pi
    """Lower boundary for the wrap operation."""

    ub: float = np.pi
    """Upper boundary for the wrap operation."""

    @model_validator(mode="after")
    def validate_bound(self) -> Self:
        """Requires the lower bound to be below the upper."""
        if self.lb > self.ub:
            raise ValueError("Wrap filter lower bound must be less than upper bound")
        return self

    def apply(self, expr: pl.Expr) -> pl.Expr:
        """Wraps the values into the range."""
        range_val = self.ub - self.lb
        return ((expr - self.lb) % range_val) + self.lb


class RollingMedianFilter(BaseFilter):
    """Applies a sliding window median filter.

    Highly effective for removing impulse noise (spikes) without blurring edges.
    """

    category: ClassVar[str] = "Smoothing"
    """The heading the filter is listed under."""

    type: Literal[FilterType.MEDIAN] = FilterType.MEDIAN
    """The discriminator type for Pydantic."""

    window: int = Field(default=10, gt=0)
    """Size of the sliding window in samples."""

    def apply(self, expr: pl.Expr) -> pl.Expr:
        """Takes the median over a moving window."""
        return expr.rolling_median(window_size=self.window, center=True)


class NormalizeFilter(BaseFilter):
    """Rescales the signal to the range [0, 1]."""

    category: ClassVar[str] = "Bounding"
    """The heading the filter is listed under."""

    type: Literal[FilterType.NORMALIZE] = FilterType.NORMALIZE
    """The discriminator type for Pydantic."""

    def apply(self, expr: pl.Expr) -> pl.Expr:
        """Scales the values to the range 0 to 1."""
        return (expr - expr.min()) / (expr.max() - expr.min() + 1e-9)


class SavitzkyGolayFilter(BaseFilter):
    """Applies a Savitzky-Golay smoothing filter by fitting a polynomial to the data.

    Preserves signal features (like peaks and transients) better than a simple moving average.
    """

    category: ClassVar[str] = "Smoothing"
    """The heading the filter is listed under."""

    type: Literal[FilterType.SAVITZKY_GOLAY] = FilterType.SAVITZKY_GOLAY
    """The discriminator type for Pydantic."""

    window: int = Field(default=11, gt=1)
    """Number of samples in the sliding window; must be an odd integer."""

    order: int = Field(default=2, ge=0)
    """The order of the polynomial used to fit the samples."""

    @model_validator(mode="after")
    def validate_params(self) -> Self:
        """Requires an odd window larger than the order."""
        if self.window % 2 == 0:
            raise ValueError("Savitzky-Golay window size must be odd.")
        if self.window <= self.order:
            raise ValueError("Window size must be greater than polynomial order.")
        return self

    def _smooth(self, signal: pl.Series) -> pl.Series:
        from scipy.signal import savgol_filter

        values = values_of(signal)
        result = values.copy()
        # each stretch between gaps is fitted on its own, and one too short to fit stays as it is
        for first, past in stretches(np.isfinite(values)):
            if past - first >= self.window:
                result[first:past] = savgol_filter(
                    values[first:past], self.window, self.order
                )
        return pl.Series(signal.name, result, dtype=pl.Float64).fill_nan(None)

    def apply(self, expr: pl.Expr) -> pl.Expr:
        """Fits a polynomial over a moving window."""
        return expr.map_batches(self._smooth, return_dtype=pl.Float64)


def _time_of(df: pl.DataFrame) -> pl.Series:
    """The trial's time, which a filter set in seconds or Hz is worked out from."""
    if TIME_COLUMN_NAME not in df.columns:
        raise ValueError("It needs the time signal.")
    return df[TIME_COLUMN_NAME]


_FREQUENCY_MODES = Literal["low_pass", "high_pass", "band_pass", "band_stop"]


class FrequencyFilter(BaseFilter):
    """Keeps or removes the frequencies of a signal above, below or between cutoffs given in Hz.

    A zero phase filter adds no lag, and one that is not runs once, as a controller's filter does.
    """

    category: ClassVar[str] = "Frequency"
    """The heading the filter is listed under."""

    type: Literal[FilterType.FREQUENCY_FILTER] = FilterType.FREQUENCY_FILTER
    """The discriminator type for Pydantic."""

    mode: _FREQUENCY_MODES = Field(
        default="low_pass",
        json_schema_extra={"ui_type": "select"},
    )
    """What it does: low_pass keeps the frequencies below the cutoff, high_pass those above it, band_pass those between the cutoff and the upper edge, and band_stop removes them."""

    cutoff: float = Field(default=5.0, gt=0)
    """The cutoff in Hz, or the lower edge of a band."""

    upper: float = Field(default=20.0, gt=0)
    """The upper edge of a band in Hz. A low or high pass does not use it."""

    order: int = Field(default=4, ge=1, le=10)
    """How steeply it cuts off, where a higher order is steeper and rings more."""

    zero_phase: bool = True
    """If True, filters forwards and backwards so the result is not delayed, which doubles the steepness. If False, filters once, which delays the signal as a filter running in the simulation does."""

    def columns_read(self, column: str) -> list[str]:
        """The columns the filter needs, which is time."""
        return [TIME_COLUMN_NAME]

    def apply(self, expr: pl.Expr) -> pl.Expr:
        """Refuses, since the filter needs the time signal."""
        raise ValueError("It needs the time signal, so it works on a frame.")

    def apply_with_context(
        self, series: pl.Series, df: pl.DataFrame
    ) -> pl.Series | None:
        """Filters by the cutoff frequency."""
        return frequency_filter(
            series,
            _time_of(df),
            self.mode,
            self.cutoff,
            self.upper,
            self.order,
            self.zero_phase,
        )


class GaussianFilter(BaseFilter):
    """Smooths the signal with a Gaussian of a width in seconds, which adds no lag or ringing."""

    category: ClassVar[str] = "Smoothing"
    """The heading the filter is listed under."""

    type: Literal[FilterType.GAUSSIAN] = FilterType.GAUSSIAN
    """The discriminator type for Pydantic."""

    width: float = Field(default=0.05, gt=0)
    """The standard deviation of the Gaussian in seconds. A sample is mostly the average of those within about twice this far."""

    def columns_read(self, column: str) -> list[str]:
        """The columns the filter needs, which is time."""
        return [TIME_COLUMN_NAME]

    def apply(self, expr: pl.Expr) -> pl.Expr:
        """Refuses, since the filter needs the time signal."""
        raise ValueError("It needs the time signal, so it works on a frame.")

    def apply_with_context(
        self, series: pl.Series, df: pl.DataFrame
    ) -> pl.Series | None:
        """Smooths with a Gaussian window in time."""
        return gaussian(series, _time_of(df), self.width)


class HampelFilter(BaseFilter):
    """Replaces each outlier, such as a one-sample spike, with the median of the samples around it."""

    category: ClassVar[str] = "Smoothing"
    """The heading the filter is listed under."""

    type: Literal[FilterType.HAMPEL] = FilterType.HAMPEL
    """The discriminator type for Pydantic."""

    window: int = Field(default=7, ge=3)
    """Number of samples around each one that its median and spread are taken over."""

    sigmas: float = Field(default=3.0, gt=0)
    """How many scaled median absolute deviations from the median a sample has to be to count as an outlier."""

    def apply(self, expr: pl.Expr) -> pl.Expr:
        """Replaces outliers with the window's median."""
        return expr.map_batches(
            lambda signal: hampel(signal, self.window, self.sigmas),
            return_dtype=pl.Float64,
        )


class DetrendFilter(BaseFilter):
    """Removes a straight line, or a polynomial, fitted to the signal over time, such as a slow drift."""

    category: ClassVar[str] = "Smoothing"
    """The heading the filter is listed under."""

    type: Literal[FilterType.DETREND] = FilterType.DETREND
    """The discriminator type for Pydantic."""

    order: int = Field(default=1, ge=0, le=10)
    """The degree of the polynomial: 0 removes the mean, 1 a line, 2 a parabola."""

    def columns_read(self, column: str) -> list[str]:
        """The columns the filter needs, which is time."""
        return [TIME_COLUMN_NAME]

    def apply(self, expr: pl.Expr) -> pl.Expr:
        """Removes the trend over the sample number."""
        return expr.map_batches(
            lambda signal: detrend(signal, None, self.order), return_dtype=pl.Float64
        )

    def apply_with_context(
        self, series: pl.Series, df: pl.DataFrame
    ) -> pl.Series | None:
        """Removes the trend over time."""
        return detrend(
            series, df.get_column(TIME_COLUMN_NAME, default=None), self.order
        )


class RollingStatFilter(BaseFilter):
    """Measures how much a signal is moving over a sliding window: its root mean square or its standard deviation."""

    category: ClassVar[str] = "Statistics"
    """The heading the filter is listed under."""

    type: Literal[FilterType.ROLLING_STAT] = FilterType.ROLLING_STAT
    """The discriminator type for Pydantic."""

    statistic: Literal["rms", "std"] = Field(
        default="rms",
        json_schema_extra={"ui_type": "select"},
    )
    """rms is the root mean square of the window, std its standard deviation."""

    window: int = Field(default=10, gt=1)
    """Size of the sliding window in samples."""

    center: bool = True
    """If True, centers the window on the current sample."""

    def apply(self, expr: pl.Expr) -> pl.Expr:
        """Takes a statistic over a moving window."""
        if self.statistic == "std":
            return expr.rolling_std(window_size=self.window, center=self.center)
        squares = expr.pow(2).rolling_mean(window_size=self.window, center=self.center)
        return squares.sqrt()


from mujoco_mojo.stochas import ureg

# ---------------------------------------------------------------------------
# Unit groups - single source of truth for both the frontend smart dropdown
# and the SignalUnit type annotation on UnitFilter.  To add a new unit,
# add it here; SignalUnit is derived automatically.  Verify that pint can
# parse any new string via `ureg.parse_units(...)` before committing.
# ---------------------------------------------------------------------------
UNIT_GROUPS: list[tuple[str, list[str]]] = [
    # --- Kinematics ---
    ("Angle", ["rad", "deg", "mrad", "rev", "rpm"]),
    ("Angular Velocity", ["rad/s", "deg/s"]),
    ("Angular Accel.", ["rad/s^2", "deg/s^2"]),
    ("Length", ["m", "mm", "cm", "um", "km", "in", "ft", "thou"]),
    ("Velocity", ["m/s", "mm/s", "cm/s", "ft/s", "in/s", "km/h", "mph"]),
    ("Acceleration", ["m/s^2", "mm/s^2", "ft/s^2", "in/s^2"]),
    # --- Dynamics & Statics ---
    ("Mass", ["kg", "g", "mg", "pound", "slug"]),
    ("Force", ["N", "mN", "uN", "kN", "pound_force", "ounce_force"]),
    (
        "Torque",
        [
            "N*m",
            "N*mm",
            "mN*m",
            "kN*m",
            "pound_force*ft",
            "pound_force*in",
            "ounce_force*in",
        ],
    ),
    ("Inertia", ["kg*m^2", "kg*mm^2", "pound*in^2", "pound*ft^2", "slug*ft^2"]),
    # --- Work & Thermodynamics ---
    ("Energy", ["J", "mJ", "kJ", "W*s", "W*h", "kW*h", "ft*pound_force", "BTU"]),
    ("Power", ["W", "mW", "kW", "MW", "hp", "ft*pound_force/s"]),
    ("Pressure", ["Pa", "kPa", "MPa", "psi", "bar", "atm", "torr"]),
    # --- Temporal & Electronics ---
    ("Time", ["s", "ms", "us", "ns", "min", "hr"]),
    ("Frequency", ["Hz", "kHz", "MHz"]),
    ("Voltage", ["V", "mV", "kV"]),
    ("Current", ["A", "mA"]),
    # --- Dimensionless & Ratios ---
    ("Misc.", ["dimensionless", "pct", "count", "bit"]),
]

# Derived automatically - Literal[tuple_of_strings] is equivalent to Literal["a", "b", ...]
# in Python 3.9+ because x[a, b] and x[(a, b)] make the same __getitem__ call.
_ALL_UNITS: tuple[str, ...] = tuple(u for _, us in UNIT_GROUPS for u in us)
if TYPE_CHECKING:
    # a Literal built from a tuple at runtime (so the JSON schema lists every unit) cannot be
    # written as a static type, and next to `str` it adds nothing to one
    SignalUnit = str
else:
    SignalUnit = Literal[_ALL_UNITS] | str


class UnitFilter(BaseFilter):
    """Unit conversion using Pint.

    Ensures dimensional consistency and applies necessary scaling/offsets.
    """

    type: Literal[FilterType.UNIT] = FilterType.UNIT
    """The discriminator type for Pydantic."""

    from_unit: SignalUnit
    """The original unit of the telemetry data (e.g., 'rad')."""

    to_unit: SignalUnit
    """The target unit for analysis/display (e.g., 'deg')."""

    @model_validator(mode="after")
    def validate_units(self) -> Self:
        """Requires units of the same dimension."""
        try:
            # check if units are dimensionally compatible
            source = ureg.parse_units(self.from_unit)
            target = ureg.parse_units(self.to_unit)

            # ensure valid dimensionality (not converting meters to degrees)
            if source.dimensionality != target.dimensionality:
                raise ValueError(
                    f"Incompatible units: {self.from_unit} and {self.to_unit} ({source.dimensionality} != {target.dimensionality})"
                )
        except pint.UndefinedUnitError as e:
            raise ValueError(f"Unknown unit definition: {e}")
        return self

    def apply(self, expr: pl.Expr) -> pl.Expr:
        """Converts from one unit to the other."""
        # applies y = mx + b
        # m (factor) is the difference between converting 1.0 and 0.0
        # b (offset) is the value of 0.0 in the target unit

        # zero-point offset (e.g., 273.15 for C -> K)
        b = float(ureg.Quantity(0.0, self.from_unit).to(self.to_unit).magnitude)

        # the scaling factor (the slope)
        # for meters -> mm, this is (1000 - 0) = 1000
        # for Celsius -> Kelvin, this is (274.15 - 273.15) = 1.0
        val_at_one = float(
            ureg.Quantity(1.0, self.from_unit).to(self.to_unit).magnitude
        )
        m = val_at_one - b

        return (expr * m) + b


def _translate_vector(vs: np.ndarray, origin: np.ndarray, subtract: bool) -> np.ndarray:
    """Adds or subtracts a per-row (N, 3) origin from (N, 3) vectors `vs` - the one piece of math shared by `TranslationFilter` (standalone) and `RotationFilter` (composing it internally for the combined rotate+translate case, where the add/subtract choice isn't independent - see `RotationFilter._rotate`)."""
    return vs - origin if subtract else vs + origin


def _normalize_quaternions(qs: np.ndarray) -> np.ndarray:
    """Normalizes (N, 4) quaternion rows, raising if any row is zero, NaN, or infinite - shared by `RotationFilter._rotate` and `RotationFilter.compose_to_frame`, which both need a unit quaternion before rotating/composing."""
    norms = np.linalg.norm(qs, axis=1, keepdims=True)
    if not np.all(np.isfinite(norms)) or np.any(norms == 0):
        msg = (
            "Rotation failed: quaternion column contains a zero, NaN, or infinite row."
        )
        logger.error(msg)
        raise ValueError(msg)
    return qs / norms


def _hamilton_product(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """q1 (x) q2 for (N, 4) quaternion arrays ordered [x, y, z, w] (scalar last, matching this module's telemetry-column convention - the opposite of MJCF/pydantic's scalar-first [w, x, y, z])."""
    x1, y1, z1, w1 = q1[:, 0], q1[:, 1], q1[:, 2], q1[:, 3]
    x2, y2, z2, w2 = q2[:, 0], q2[:, 1], q2[:, 2], q2[:, 3]
    w = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2
    x = w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2
    y = w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2
    z = w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2
    return np.stack([x, y, z, w], axis=1)


class TranslationFilter(BaseFilter):
    """Translates a 3D vector by adding or subtracting another position column group - a reference-frame origin, a second point for a displacement, etc."""

    category: ClassVar[str] = "Vector"
    """The heading the filter is listed under."""

    type: Literal[FilterType.TRANSLATION] = FilterType.TRANSLATION
    """The discriminator type for Pydantic."""

    origin_col: str | None = Field(
        default=None, json_schema_extra={"ui_type": "vec_col"}
    )
    """Base name of the position column group to add or subtract (e.g. 'Bodies/hand/xpos')."""

    subtract: bool = True
    """If True, subtracts origin_col (v - origin); if False, adds it (v + origin)."""

    def columns_read(self, column: str) -> list[str]:
        """The columns the filter needs, with the other components of the vector."""
        return [*_siblings(column), *super().columns_read(column)]

    def apply(self, expr: pl.Expr) -> pl.Expr:
        """Leaves the values as they are without a frame."""
        return expr

    def apply_with_context(
        self, series: pl.Series, df: pl.DataFrame
    ) -> pl.Series | None:
        """Measures the position from the origin column."""
        name = series.name
        suffix = name.rsplit(":", 1)[-1] if ":" in name else ""
        if suffix not in ("x", "y", "z") or not self.origin_col:
            return None
        base = name.rsplit(":", 1)[0]
        v_cols = [f"{base}:x", f"{base}:y", f"{base}:z"]
        o_cols = [
            f"{self.origin_col}:x",
            f"{self.origin_col}:y",
            f"{self.origin_col}:z",
        ]
        if not all(c in df.columns for c in v_cols + o_cols):
            return None
        v_out = _translate_vector(
            df.select(v_cols).to_numpy(),
            df.select(o_cols).to_numpy(),
            self.subtract,
        )
        return pl.Series(name=name, values=v_out[:, {"x": 0, "y": 1, "z": 2}[suffix]])


class RotationFilter(BaseFilter):
    """Rotates a 3D vector component into a reference frame using a quaternion column."""

    category: ClassVar[str] = "Vector"
    """The heading the filter is listed under."""

    type: Literal[FilterType.ROTATION] = FilterType.ROTATION
    """The discriminator type for Pydantic."""

    quat_col: str | None = Field(
        default=None, json_schema_extra={"ui_type": "quat_col"}
    )
    """Base name of the quaternion column group (e.g. 'Bodies/hand/xquat'). Leave unset together with an `origin_col` for a pure translation with no rotation."""

    invert: bool = True
    """If True, transforms world-to-local (invert the quaternion rotation; with no `quat_col`, subtracts `origin_col` instead of adding it)."""

    origin_col: str | None = Field(
        default=None, json_schema_extra={"ui_type": "vec_col"}
    )
    """Base name of a position column group giving this frame's origin in world coordinates (e.g. 'Bodies/hand/xpos'). Only needed for position-type vectors, which need translating as well as rotating; leave unset for free vectors (velocity, angular velocity, force, etc.) that have no origin to translate against."""

    def columns_read(self, column: str) -> list[str]:
        """The columns the filter needs, with the other components of the vector."""
        return [*_siblings(column), *super().columns_read(column)]

    def _rotate(
        self, vs: np.ndarray, qs: np.ndarray | None, origin: np.ndarray | None = None
    ) -> np.ndarray:
        """Rotate (N, 3) vectors by (N, 4) quaternions [x, y, z, w] using the sandwich formula v' = v + 2w(u x v) + 2u x (u x v). Quaternions are normalized in place. `qs=None` skips rotation entirely (identity), for a pure translation.

        `origin` (N, 3), when given, is the rotation frame's position in world coordinates. A position vector needs both translation and rotation to change frames, and the two must be composed in the order matching the direction of the transform: world-to-local subtracts the origin (expressed in world coordinates) before rotating, while local-to-world rotates first and then adds the origin (now expressed in world coordinates) - reversing that order mixes vectors from two different frames. With `qs=None` there is no rotation to order against, so `invert` alone picks subtract (world-to-local direction) vs. add (local-to-world direction). Reuses `_translate_vector` rather than `TranslationFilter` itself - the add/subtract choice here is dictated by `invert`, not independently configurable the way `TranslationFilter.subtract` is, so composing the standalone filter directly would let its own `subtract` flag contradict this method's own logic.

        Returns:
            The rotated vectors.

        """
        if origin is not None and self.invert:
            vs = _translate_vector(vs, origin, subtract=True)
        if qs is None:
            rotated = vs
        else:
            qs = _normalize_quaternions(qs)
            u = -qs[:, :3] if self.invert else qs[:, :3]
            w = qs[:, 3]
            cross_1 = np.cross(u, vs)
            rotated = vs + 2 * w[:, None] * cross_1 + 2 * np.cross(u, cross_1)
        if origin is not None and not self.invert:
            rotated = _translate_vector(rotated, origin, subtract=False)
        return rotated

    def apply_to_frame(
        self,
        df: pl.DataFrame,
        vector_bases: set[str],
        point_bases: set[str] | None = None,
    ) -> pl.DataFrame:
        """Rotate all xyz vector families in `vector_bases` in one pass, and translate-then-rotate every family in `point_bases`. Used by `MojoDataFrame.change_frame`. Requires `quat_col`; `point_bases` additionally requires `origin_col`, since a position needs translating against a frame origin as well as rotating - unlike `vector_bases`, which is rotated only. A `point_bases` base's `:m` magnitude sibling, if present, is recomputed from the transformed x/y/z rather than left stale, since translation changes distance-from-origin."""
        point_bases = point_bases or set()
        if not self.quat_col:
            return df
        q_cols = [f"{self.quat_col}:{k}" for k in "xyzw"]
        missing = [c for c in q_cols if c not in df.columns]
        if missing:
            raise ValueError(
                f"Rotation failed: quaternion column(s) {missing} not found for quat_col '{self.quat_col}'."
            )
        if point_bases and not self.origin_col:
            raise ValueError(
                "Rotation failed: point_bases given but origin_col is not set."
            )
        qs = df.select(q_cols).to_numpy()
        origin = None
        if point_bases:
            o_cols = [f"{self.origin_col}:{k}" for k in "xyz"]
            missing_o = [c for c in o_cols if c not in df.columns]
            if missing_o:
                raise ValueError(
                    f"Rotation failed: origin column(s) {missing_o} not found for origin_col '{self.origin_col}'."
                )
            origin = df.select(o_cols).to_numpy()

        new_columns: list[pl.Series] = []
        for base in vector_bases:
            v_cols = [f"{base}:x", f"{base}:y", f"{base}:z"]
            if not all(c in df.columns for c in v_cols):
                continue
            v_rot = self._rotate(df.select(v_cols).to_numpy(), qs.copy())
            new_columns.extend(
                [
                    pl.Series(name=f"{base}:x", values=v_rot[:, 0]),
                    pl.Series(name=f"{base}:y", values=v_rot[:, 1]),
                    pl.Series(name=f"{base}:z", values=v_rot[:, 2]),
                ]
            )
        for base in point_bases:
            if origin is None:  # read above whenever point_bases is non-empty
                raise RuntimeError("Points cannot be moved without an origin")
            v_cols = [f"{base}:x", f"{base}:y", f"{base}:z"]
            if not all(c in df.columns for c in v_cols):
                continue
            v_rot = self._rotate(df.select(v_cols).to_numpy(), qs.copy(), origin.copy())
            new_columns.extend(
                [
                    pl.Series(name=f"{base}:x", values=v_rot[:, 0]),
                    pl.Series(name=f"{base}:y", values=v_rot[:, 1]),
                    pl.Series(name=f"{base}:z", values=v_rot[:, 2]),
                ]
            )
            mag_col = f"{base}:m"
            if mag_col in df.columns:
                new_columns.append(
                    pl.Series(name=mag_col, values=np.linalg.norm(v_rot, axis=1))
                )
        return df.with_columns(new_columns) if new_columns else df

    def compose_to_frame(
        self, df: pl.DataFrame, quaternion_bases: set[str]
    ) -> pl.DataFrame:
        """Composes every quaternion family in `quaternion_bases` with this filter's `quat_col` quaternion: q' = quat_col^-1 (x) q when `invert` (world-to-local), or q' = quat_col (x) q otherwise (local-to-world). Used by `MojoDataFrame.change_frame` for orientation columns, which need composition rather than the sandwich rotation `apply_to_frame` uses for vectors/points. `origin_col` is irrelevant here - quaternions don't translate."""
        if not self.quat_col:
            return df
        q_cols = [f"{self.quat_col}:{k}" for k in "xyzw"]
        missing = [c for c in q_cols if c not in df.columns]
        if missing:
            raise ValueError(
                f"Rotation failed: quaternion column(s) {missing} not found for quat_col '{self.quat_col}'."
            )
        qb = _normalize_quaternions(df.select(q_cols).to_numpy())
        if self.invert:
            qb = qb * np.array([-1.0, -1.0, -1.0, 1.0])

        new_columns: list[pl.Series] = []
        for base in quaternion_bases:
            a_cols = [f"{base}:{k}" for k in "xyzw"]
            if not all(c in df.columns for c in a_cols):
                continue
            qa = _normalize_quaternions(df.select(a_cols).to_numpy())
            q_new = _hamilton_product(qb, qa)
            new_columns.extend(
                pl.Series(name=f"{base}:{k}", values=q_new[:, i])
                for i, k in enumerate("xyzw")
            )
        return df.with_columns(new_columns) if new_columns else df

    def apply(self, expr: pl.Expr) -> pl.Expr:
        """Leaves the values as they are without a frame."""
        return expr

    def apply_with_context(
        self, series: pl.Series, df: pl.DataFrame
    ) -> pl.Series | None:
        """Expresses the vector in the frame."""
        name = series.name
        suffix = name.rsplit(":", 1)[-1] if ":" in name else ""
        if suffix not in ("x", "y", "z") or not (self.quat_col or self.origin_col):
            return None
        base = name.rsplit(":", 1)[0]
        v_cols = [f"{base}:x", f"{base}:y", f"{base}:z"]
        q_cols = [f"{self.quat_col}:{k}" for k in "xyzw"] if self.quat_col else []
        o_cols = (
            [f"{self.origin_col}:x", f"{self.origin_col}:y", f"{self.origin_col}:z"]
            if self.origin_col
            else []
        )
        if not all(c in df.columns for c in v_cols + q_cols + o_cols):
            return None
        qs = df.select(q_cols).to_numpy() if q_cols else None
        origin = df.select(o_cols).to_numpy() if o_cols else None
        v_rot = self._rotate(
            df.select(v_cols).to_numpy(),
            qs,
            origin,
        )
        return pl.Series(name=name, values=v_rot[:, {"x": 0, "y": 1, "z": 2}[suffix]])


class LogFilter(BaseFilter):
    """Applies a logarithm to the signal. Defaults to natural log (base e)."""

    category: ClassVar[str] = "Arithmetic"
    """The heading the filter is listed under."""

    type: Literal[FilterType.LOG] = FilterType.LOG
    """The discriminator type for Pydantic."""

    base: float = Field(default=math.e, gt=0)
    """Logarithm base. Use e (2.718...) for natural log, 2 for log2, 10 for log10."""

    def apply(self, expr: pl.Expr) -> pl.Expr:
        """Takes the logarithm."""
        return expr.log(base=self.base)


class ExpFilter(BaseFilter):
    """Raises a base to the power of each signal sample. Defaults to e^x."""

    category: ClassVar[str] = "Arithmetic"
    """The heading the filter is listed under."""

    type: Literal[FilterType.EXP] = FilterType.EXP
    """The discriminator type for Pydantic."""

    base: float = Field(default=math.e, gt=0)
    """The base to exponentiate. Use e (2.718...) for the natural exponential."""

    def apply(self, expr: pl.Expr) -> pl.Expr:
        """Raises the base to each value."""
        if abs(self.base - math.e) < 1e-12:
            return expr.exp()
        return pl.lit(self.base).pow(expr)


class PowerFilter(BaseFilter):
    """Raises each signal sample to a fixed exponent. Supports fractional exponents (e.g. 0.5 for sqrt)."""

    category: ClassVar[str] = "Arithmetic"
    """The heading the filter is listed under."""

    type: Literal[FilterType.POWER] = FilterType.POWER
    """The discriminator type for Pydantic."""

    exponent: float = Field(default=2.0)
    """The power to raise each sample to. Use 0.5 for square root, 1/3 for cube root."""

    def apply(self, expr: pl.Expr) -> pl.Expr:
        """Raises each value to the exponent."""
        return expr.pow(self.exponent)


class TrimFilter(BaseFilter):
    """Keeps a signal only over a time range or where another signal meets a condition, and makes the rest missing."""

    category: ClassVar[str] = "Bounding"
    """The heading the filter is listed under."""

    type: Literal[FilterType.TRIM] = FilterType.TRIM
    """The discriminator type for Pydantic."""

    start: float | None = None
    """The first time kept, in seconds. Leave blank to keep from the beginning."""

    end: float | None = None
    """The last time kept, in seconds. Leave blank to keep to the end."""

    where_col: str | None = Field(default=None, json_schema_extra={"ui_type": "col"})
    """A signal that says which samples to keep, such as a requirement's result."""

    equals: float | None = Field(
        default=None, json_schema_extra={"ui_type": "col_value"}
    )
    """The value of where_col that keeps a sample. Leave blank to keep those where it is not zero."""

    def columns_read(self, column: str) -> list[str]:
        """The columns the filter needs."""
        read = super().columns_read(column)
        if self.start is not None or self.end is not None:
            read.append(TIME_COLUMN_NAME)
        return read

    def apply(self, expr: pl.Expr) -> pl.Expr:
        """Leaves the values as they are without a frame."""
        return expr

    def apply_with_context(
        self, series: pl.Series, df: pl.DataFrame
    ) -> pl.Series | None:
        """Removes the samples outside the time range or condition."""
        where = None
        if self.where_col:
            # a condition that is not there removes everything, as a missing sample of it would
            where = df.get_column(
                self.where_col,
                default=pl.Series([None] * len(series), dtype=pl.Float64),
            )
        time = df.get_column(TIME_COLUMN_NAME, default=None)
        return trim(series, time, self.start, self.end, where, self.equals)


class RoundFilter(BaseFilter):
    """Quantizes the signal to a fixed number of decimal places."""

    category: ClassVar[str] = "Bounding"
    """The heading the filter is listed under."""

    type: Literal[FilterType.ROUND] = FilterType.ROUND
    """The discriminator type for Pydantic."""

    method: Literal["round", "floor", "ceil"] = Field(
        default="round",
        json_schema_extra={"ui_type": "select"},
    )
    """Rounding method: round (nearest), floor (toward -inf), or ceil (toward +inf)."""

    decimals: int = Field(default=0, ge=0)
    """Number of decimal places to round to (only used when method is 'round')."""

    def apply(self, expr: pl.Expr) -> pl.Expr:
        """Rounds by the chosen method."""
        if self.method == "floor":
            return expr.floor()
        if self.method == "ceil":
            return expr.ceil()
        return expr.round(self.decimals)


_TRIG_FUNCS = Literal[
    "sin",
    "cos",
    "tan",
    "asin",
    "acos",
    "atan",
    "sinh",
    "cosh",
    "tanh",
    "degrees",
    "radians",
]


def is_trig_func(name: str) -> TypeGuard[_TRIG_FUNCS]:
    """Whether `name` is one of the functions a `TrigFilter` can apply."""
    return name in get_args(_TRIG_FUNCS)


class TrigFilter(BaseFilter):
    """Applies a trigonometric or angle-conversion function to the signal."""

    category: ClassVar[str] = "Trigonometry"
    """The heading the filter is listed under."""

    type: Literal[FilterType.TRIG] = FilterType.TRIG
    """The discriminator type for Pydantic."""

    func: _TRIG_FUNCS = Field(
        default="sin",
        json_schema_extra={"ui_type": "select"},
    )
    """The trig function to apply."""

    def apply(self, expr: pl.Expr) -> pl.Expr:
        """Applies the trigonometric function."""
        match self.func:
            case "sin":
                return expr.sin()
            case "cos":
                return expr.cos()
            case "tan":
                return expr.tan()
            case "asin":
                return expr.arcsin()
            case "acos":
                return expr.arccos()
            case "atan":
                return expr.arctan()
            case "sinh":
                return expr.sinh()
            case "cosh":
                return expr.cosh()
            case "tanh":
                return expr.tanh()
            case "degrees":
                return expr * (180.0 / math.pi)
            case "radians":
                return expr * (math.pi / 180.0)
            case _:
                return expr


class SignFilter(BaseFilter):
    """Returns the sign of each sample: 1 for positive, -1 for negative, 0 for zero."""

    category: ClassVar[str] = "Comparison"
    """The heading the filter is listed under."""

    type: Literal[FilterType.SIGN] = FilterType.SIGN
    """The discriminator type for Pydantic."""

    def apply(self, expr: pl.Expr) -> pl.Expr:
        """Gives -1, 0 or 1 by the sign."""
        return (
            pl.when(expr > 0)
            .then(pl.lit(1.0))
            .when(expr < 0)
            .then(pl.lit(-1.0))
            .otherwise(pl.lit(0.0))
        )


_COMPARISON_OPS = Literal["gt", "gte", "lt", "lte", "eq", "neq"]


class ComparisonFilter(BaseFilter):
    """Compares each sample against a threshold, returning 1.0 (true) or 0.0 (false)."""

    category: ClassVar[str] = "Comparison"
    """The heading the filter is listed under."""

    type: Literal[FilterType.COMPARISON] = FilterType.COMPARISON
    """The discriminator type for Pydantic."""

    operator: _COMPARISON_OPS = Field(
        default="gt",
        json_schema_extra={"ui_type": "select"},
    )
    """Comparison operator: gt (>), gte (>=), lt (<), lte (<=), eq (==), neq (!=)."""

    threshold: float = 0.0
    """The value to compare each sample against."""

    def apply(self, expr: pl.Expr) -> pl.Expr:
        """Gives 1 where the comparison holds and 0 where it does not."""
        match self.operator:
            case "gt":
                cond = expr > self.threshold
            case "gte":
                cond = expr >= self.threshold
            case "lt":
                cond = expr < self.threshold
            case "lte":
                cond = expr <= self.threshold
            case "eq":
                cond = expr == self.threshold
            case "neq":
                cond = expr != self.threshold
            case _:
                return expr
        return pl.when(cond).then(pl.lit(1.0)).otherwise(pl.lit(0.0))


class MaxFilter(BaseFilter):
    """Reduces the signal to its maximum value, broadcast across every sample."""

    category: ClassVar[str] = "Statistics"
    """The heading the filter is listed under."""

    type: Literal[FilterType.STAT_MAX] = FilterType.STAT_MAX
    """The discriminator type for Pydantic."""

    def apply(self, expr: pl.Expr) -> pl.Expr:
        """Takes the maximum."""
        return expr.max()


class MinFilter(BaseFilter):
    """Reduces the signal to its minimum value, broadcast across every sample."""

    category: ClassVar[str] = "Statistics"
    """The heading the filter is listed under."""

    type: Literal[FilterType.STAT_MIN] = FilterType.STAT_MIN
    """The discriminator type for Pydantic."""

    def apply(self, expr: pl.Expr) -> pl.Expr:
        """Takes the minimum."""
        return expr.min()


class MeanFilter(BaseFilter):
    """Reduces the signal to its mean value, broadcast across every sample."""

    category: ClassVar[str] = "Statistics"
    """The heading the filter is listed under."""

    type: Literal[FilterType.STAT_MEAN] = FilterType.STAT_MEAN
    """The discriminator type for Pydantic."""

    def apply(self, expr: pl.Expr) -> pl.Expr:
        """Takes the mean."""
        return expr.mean()


class MedianFilter(BaseFilter):
    """Reduces the signal to its median value, broadcast across every sample."""

    category: ClassVar[str] = "Statistics"
    """The heading the filter is listed under."""

    type: Literal[FilterType.STAT_MEDIAN] = FilterType.STAT_MEDIAN
    """The discriminator type for Pydantic."""

    def apply(self, expr: pl.Expr) -> pl.Expr:
        """Takes the median."""
        return expr.median()


class ModeFilter(BaseFilter):
    """Reduces the signal to its most frequent value, broadcast across every sample."""

    category: ClassVar[str] = "Statistics"
    """The heading the filter is listed under."""

    type: Literal[FilterType.STAT_MODE] = FilterType.STAT_MODE
    """The discriminator type for Pydantic."""

    def apply(self, expr: pl.Expr) -> pl.Expr:
        """Takes the most common value."""
        # mode() can return multiple values when several samples are tied for
        # the highest frequency; first() collapses it to a single broadcastable value.
        return expr.drop_nulls().mode().first()


class StandardDeviationFilter(BaseFilter):
    """Reduces the signal to its standard deviation, broadcast across every sample."""

    category: ClassVar[str] = "Statistics"
    """The heading the filter is listed under."""

    type: Literal[FilterType.STAT_STANDARD_DEVIATION] = (
        FilterType.STAT_STANDARD_DEVIATION
    )
    """The discriminator type for Pydantic."""

    def apply(self, expr: pl.Expr) -> pl.Expr:
        """Takes the standard deviation."""
        return expr.std()


class FirstFilter(BaseFilter):
    """Reduces the signal to its first value, broadcast across every sample."""

    category: ClassVar[str] = "Statistics"
    """The heading the filter is listed under."""

    type: Literal[FilterType.STAT_FIRST] = FilterType.STAT_FIRST
    """The discriminator type for Pydantic."""

    def apply(self, expr: pl.Expr) -> pl.Expr:
        """Takes the first value."""
        return expr.drop_nulls().first()


class LastFilter(BaseFilter):
    """Reduces the signal to its last value, broadcast across every sample."""

    category: ClassVar[str] = "Statistics"
    """The heading the filter is listed under."""

    type: Literal[FilterType.STAT_LAST] = FilterType.STAT_LAST
    """The discriminator type for Pydantic."""

    def apply(self, expr: pl.Expr) -> pl.Expr:
        """Takes the last value."""
        return expr.drop_nulls().last()


class SortFilter(BaseFilter):
    """Sorts the signal's values in ascending or descending order."""

    category: ClassVar[str] = "Ordering"
    """The heading the filter is listed under."""

    type: Literal[FilterType.SORT] = FilterType.SORT
    """The discriminator type for Pydantic."""

    descending: bool = False
    """Whether to sort in descending order."""

    def apply(self, expr: pl.Expr) -> pl.Expr:
        """Sorts the values."""
        return expr.sort(descending=self.descending)


class ReverseFilter(BaseFilter):
    """Reverses the order of the signal's values without changing their order of occurrence in time."""

    category: ClassVar[str] = "Ordering"
    """The heading the filter is listed under."""

    type: Literal[FilterType.REVERSE] = FilterType.REVERSE
    """The discriminator type for Pydantic."""

    def apply(self, expr: pl.Expr) -> pl.Expr:
        """Reverses the values."""
        return expr.reverse()


AnyFilter = Annotated[
    ScaleFilter
    | AbsoluteValueFilter
    | DerivativeFilter
    | IntegralFilter
    | LowPassFilter
    | HighPassFilter
    | RollingMeanFilter
    | SavitzkyGolayFilter
    | FrequencyFilter
    | GaussianFilter
    | HampelFilter
    | DetrendFilter
    | RollingStatFilter
    | ClipFilter
    | DeadbandFilter
    | TaringFilter
    | UnitFilter
    | RollingMedianFilter
    | NormalizeFilter
    | WrapFilter
    | RotationFilter
    | TranslationFilter
    | LogFilter
    | ExpFilter
    | PowerFilter
    | RoundFilter
    | TrigFilter
    | SignFilter
    | ComparisonFilter
    | MaxFilter
    | MinFilter
    | MeanFilter
    | MedianFilter
    | ModeFilter
    | StandardDeviationFilter
    | FirstFilter
    | LastFilter
    | SortFilter
    | ReverseFilter
    | TrimFilter,
    Field(discriminator="type"),
]

filter_adapter = TypeAdapter(dict[str, list[AnyFilter]])
