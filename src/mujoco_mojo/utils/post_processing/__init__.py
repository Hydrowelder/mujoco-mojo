"""
The `trendify` record generators of a job's inputs and results, for a `post_process.py`, and `TrialData`, which reads what a trial saved.

Each module loads the first time it is asked for, so Trendify and matplotlib are only imported by a script that plots with them.
"""

from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from . import common as common
    from . import input_histograms as input_histograms
    from . import output_statistics as output_statistics
    from . import trial_data as trial_data
    from .trial_data import TrialData as TrialData

__all__ = [
    "TrialData",
    "common",
    "input_histograms",
    "output_statistics",
    "trial_data",
]

_CLASSES = {"TrialData": "trial_data"}
"""The classes of `__all__` and the module each is in."""


def __getattr__(name: str) -> Any:
    """Loads a module of `__all__`, or the module of a class of `_CLASSES`, the first time it is asked for."""
    if name in _CLASSES:
        return getattr(import_module(f"{__name__}.{_CLASSES[name]}"), name)
    if name in __all__:
        return import_module(f"{__name__}.{name}")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
