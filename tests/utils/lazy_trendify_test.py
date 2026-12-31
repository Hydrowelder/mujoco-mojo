# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""Trendify and matplotlib are slow to import and only post processing plots with them, so nothing else loads them."""

import subprocess
import sys

import pytest


@pytest.mark.parametrize(
    "module",
    [
        "mujoco_mojo",
        "mujoco_mojo.utils.job_table",
        "mujoco_mojo.utils.post_processing.trial_data",
        "mujoco_mojo.utils.post_processing",
        "mujoco_mojo.utils.layers.cli",
        "mujoco_mojo.utils.layers.dojo.main",
    ],
)
def test_importing_leaves_trendify_and_matplotlib_unloaded(module: str) -> None:
    code = f"""
import importlib, sys
importlib.import_module({module!r})
print(sorted(m for m in ("trendify", "matplotlib") if m in sys.modules))
"""

    run = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )

    assert run.stdout.strip().splitlines()[-1] == "[]"
