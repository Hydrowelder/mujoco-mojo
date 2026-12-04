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


def __getattr__(name: str) -> Any:
    """Loads `input_histograms` the first time it is asked for, since it imports Trendify, which is slow to import and no simulation needs."""
    if name == "input_histograms":
        return import_module(f"{__name__}.input_histograms")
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
