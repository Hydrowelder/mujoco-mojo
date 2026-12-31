# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""The MJCF docstrings are MuJoCo's documentation, so every module of `mujoco_mojo.mjcf` credits Google DeepMind."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MJCF_DIR = ROOT / "src" / "mujoco_mojo" / "mjcf"

# REUSE-IgnoreStart
# keeps `reuse` from reading these as this file's own license
CREDIT = {
    "# SPDX-FileCopyrightText: 2021 DeepMind Technologies Limited",
    "# SPDX-License-Identifier: CC-BY-4.0",
}
# REUSE-IgnoreEnd


def test_every_mjcf_module_credits_google_deepmind() -> None:
    modules = sorted(MJCF_DIR.rglob("*.py"))
    assert modules

    missing = [
        path.relative_to(ROOT).as_posix()
        for path in modules
        if not CREDIT <= set(path.read_text(encoding="utf-8").splitlines())
    ]

    assert not missing, (
        "add the DeepMind copyright and CC-BY-4.0 header to:\n" + "\n".join(missing)
    )
