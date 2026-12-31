# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""The `trendify` record generators of a job's inputs and results, for a `post_process.py`, and `TrialData`, which reads what a trial saved.

Trendify and matplotlib are imported inside the functions that plot, so only a script that plots with them loads them.
"""

from . import common, input_histograms, output_statistics, trial_data
from .trial_data import TrialData

__all__ = [
    "TrialData",
    "common",
    "input_histograms",
    "output_statistics",
    "trial_data",
]
