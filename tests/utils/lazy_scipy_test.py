# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""SciPy's subpackages are slow to import, so reading and showing a job's results loads them only once a statistic needs one."""

import subprocess
import sys

import pytest


@pytest.mark.parametrize(
    "module",
    [
        "mujoco_mojo",
        "mujoco_mojo.utils.job_table",
        "mujoco_mojo.utils.curve_fits",
        "mujoco_mojo.utils.dependence",
        "mujoco_mojo.utils.rules",
        "mujoco_mojo.utils.tex",
        "mujoco_mojo.utils.post_processing.output_statistics",
        "mujoco_mojo.utils.layers.dojo.main",
    ],
)
def test_importing_leaves_scipys_subpackages_unloaded(module: str) -> None:
    code = f"""
import importlib, sys
importlib.import_module({module!r})
print(sorted(m for m in ("scipy.stats", "scipy.optimize", "scipy.spatial") if m in sys.modules))
"""

    run = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )

    assert run.stdout.strip().splitlines()[-1] == "[]"
