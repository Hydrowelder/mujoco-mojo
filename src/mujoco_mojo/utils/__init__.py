from importlib import import_module
from typing import TYPE_CHECKING, Any

from . import filters, statusing
from .color import Color
from .column import Column
from .dataframe import MojoDataFrame
from .log import get_logger, setup_logger
from .proximity import Proximity
from .runner import (
    MojoGenerator,
    MojoObjective,
    MojoRunner,
    MojoRuntime,
    MonteCarloConfig,
    OptimizerConfig,
    Trial,
)
from .signal_metadata import ColumnMetadata, TransformType
from .utils import is_empty_list, to_pretty_xml

if TYPE_CHECKING:
    from . import input_histograms as input_histograms
    from . import job_table as job_table
    from . import output_statistics as output_statistics

_LOADED_ON_USE = ("input_histograms", "job_table", "output_statistics")
"""Modules that import Trendify or SciPy's statistics, which are slow to import and no simulation needs."""


def __getattr__(name: str) -> Any:
    """Loads a module of `_LOADED_ON_USE` the first time it is asked for."""
    if name in _LOADED_ON_USE:
        return import_module(f"{__name__}.{name}")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "Color",
    "Column",
    "ColumnMetadata",
    "MojoDataFrame",
    "MojoGenerator",
    "MojoObjective",
    "MojoRunner",
    "MojoRuntime",
    "MonteCarloConfig",
    "OptimizerConfig",
    "Proximity",
    "TransformType",
    "Trial",
    "filters",
    "get_logger",
    "is_empty_list",
    "setup_logger",
    "statusing",
    "to_pretty_xml",
]
