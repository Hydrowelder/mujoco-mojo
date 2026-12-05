"""
The `trendify` record generators of a job's inputs and results, for a `post_process.py`.

Each module loads the first time it is asked for, so Trendify and matplotlib are only imported by a script that plots with them.
"""

from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from . import common as common
    from . import input_histograms as input_histograms
    from . import output_statistics as output_statistics

__all__ = ["common", "input_histograms", "output_statistics"]


def __getattr__(name: str) -> Any:
    """Loads a module of `__all__` the first time it is asked for."""
    if name in __all__:
        return import_module(f"{__name__}.{name}")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
